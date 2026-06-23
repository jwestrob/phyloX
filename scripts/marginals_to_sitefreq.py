#!/usr/bin/env python3
"""Convert ESM-2 masked marginals to IQ-TREE .sitefreq format.

For each alignment column:
  1. Collect the 20D log-probability vector from each non-gapped taxon
  2. Convert to probabilities, average across taxa
  3. Reorder to IQ-TREE's amino acid order (ARNDCQEGHILKMFPSTWYV)
  4. Add pseudocount and renormalize
  5. Write one line per column

Usage:
    python scripts/marginals_to_sitefreq.py <family_dir> [--use-true-marginals]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

T0 = time.time()
def log(msg): print(f"[{time.time()-T0:5.1f}s] {msg}", flush=True)

# Our marginals are stored in this order (from compute_compara_marginals.py):
AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
VALID_AA = set(AA_ORDER)

# IQ-TREE expects: ARNDCQEGHILKMFPSTWYV
IQTREE_ORDER = "ARNDCQEGHILKMFPSTWYV"

# Reorder indices: for each IQ-TREE position, which AA_ORDER index to take
REORDER = [AA_ORDER.index(aa) for aa in IQTREE_ORDER]
# Verified: [0, 14, 11, 2, 1, 13, 3, 5, 6, 7, 9, 8, 10, 4, 12, 15, 16, 18, 19, 17]


def parse_fasta(path):
    records = []
    name, seq = "", ""
    for line in open(path):
        if line.startswith(">"):
            if name: records.append((name, seq))
            name = line[1:].strip().split()[0]; seq = ""
        else: seq += line.strip()
    if name: records.append((name, seq))
    return records


def build_gap_map(raw_seq, aligned_seq):
    """Map aligned positions to cleaned (valid AA only) sequence positions.

    Returns list of length len(aligned_seq), where each element is either:
      - int index into the cleaned sequence (matching marginals), or
      - None if the aligned position is a gap
    """
    # Build raw_pos -> cleaned_pos mapping
    raw_to_clean = {}
    clean_idx = 0
    for i, c in enumerate(raw_seq):
        if c in VALID_AA:
            raw_to_clean[i] = clean_idx
            clean_idx += 1

    # Walk through aligned sequence
    aln_to_clean = []
    raw_idx = 0
    for c in aligned_seq:
        if c == '-' or c == '.':
            aln_to_clean.append(None)
        else:
            clean_pos = raw_to_clean.get(raw_idx)
            aln_to_clean.append(clean_pos)
            raw_idx += 1

    return aln_to_clean


def marginals_to_sitefreq(
    fam_dir,
    use_true_marginals=False,
    pseudocount=1e-6,
    method="mean",
):
    """Generate IQ-TREE .sitefreq file from ESM-2 marginals.

    Returns path to the generated .sitefreq file.
    """
    fam_dir = Path(fam_dir)
    fam_id = fam_dir.name

    # Load marginals
    if use_true_marginals:
        marg_path = fam_dir / "true_marginals.npz"
        if not marg_path.exists():
            marg_path = fam_dir / "marginals.npz"
    else:
        marg_path = fam_dir / "marginals.npz"

    if not marg_path.exists():
        raise FileNotFoundError(f"No marginals at {marg_path}")

    data = np.load(marg_path, allow_pickle=True)
    marginals_list = list(data["marginals"])  # list of (L_clean, 20) arrays

    # Load raw sequences (marginals are in this order)
    raw_records = parse_fasta(str(fam_dir / "seqs.faa"))
    raw_names = [r[0] for r in raw_records]
    raw_seqs = [r[1] for r in raw_records]

    # Load alignment
    aln_path = fam_dir / "mafft_aligned.faa"
    if not aln_path.exists():
        aln_path = fam_dir / "alignment.fasta"
    aln_records = parse_fasta(str(aln_path))
    aln_names = [r[0] for r in aln_records]
    aln_seqs = [r[1] for r in aln_records]
    aln_len = len(aln_seqs[0])

    # Build name -> index maps
    raw_name_to_idx = {nm: i for i, nm in enumerate(raw_names)}

    # Build gap maps per taxon (alignment pos -> marginals pos)
    gap_maps = {}
    for aln_name, aln_seq in aln_records:
        raw_idx = raw_name_to_idx[aln_name]
        gap_maps[aln_name] = build_gap_map(raw_seqs[raw_idx], aln_seq)

    # Generate site frequencies
    out_path = fam_dir / "esm2.sitefreq"
    n_uniform = 0

    with open(out_path, "w") as f:
        for col in range(aln_len):
            profiles = []
            for aln_name, _ in aln_records:
                raw_idx = raw_name_to_idx[aln_name]
                gmap = gap_maps[aln_name]
                clean_pos = gmap[col]
                if clean_pos is not None:
                    marg = marginals_list[raw_idx]
                    if clean_pos < marg.shape[0]:
                        # Convert log-probs to probs
                        logp = marg[clean_pos]  # (20,) in AA_ORDER
                        p = np.exp(logp)
                        profiles.append(p)

            if len(profiles) == 0:
                # All-gap column — uniform
                freqs = np.ones(20) / 20.0
                n_uniform += 1
            else:
                profiles = np.array(profiles)  # (n_present, 20)
                if method == "mean":
                    freqs = np.mean(profiles, axis=0)
                elif method == "median":
                    freqs = np.median(profiles, axis=0)
                else:
                    freqs = np.mean(profiles, axis=0)

            # Reorder from AA_ORDER to IQTREE_ORDER
            freqs_reordered = freqs[REORDER]

            # Add pseudocount and renormalize
            freqs_reordered = freqs_reordered + pseudocount
            freqs_reordered = freqs_reordered / freqs_reordered.sum()

            # Write: 1-indexed site_id, then 20 frequencies
            freq_str = " ".join(f"{x:.6f}" for x in freqs_reordered)
            f.write(f"{col + 1} {freq_str}\n")

    log(f"Wrote {aln_len} site profiles to {out_path} ({n_uniform} uniform/gap columns)")
    return str(out_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("family_dir", type=Path, help="Path to family directory")
    parser.add_argument("--use-true-marginals", action="store_true")
    parser.add_argument("--method", default="mean", choices=["mean", "median"])
    args = parser.parse_args()

    marginals_to_sitefreq(args.family_dir, args.use_true_marginals, method=args.method)


if __name__ == "__main__":
    main()
