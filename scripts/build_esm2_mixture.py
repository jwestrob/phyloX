#!/usr/bin/env python3
"""Build an ESM-2-derived amino acid frequency mixture model for IQ-TREE.

Step 1: Collect ESM-2 marginal vectors from all sites across all families
Step 2: K-means cluster into K classes (default 20, matching C20)
Step 3: Write as IQ-TREE NEXUS model definition (--mdef format)

The resulting model can be used as:
    iqtree -s aligned.faa -m "LG+ESM20+G4" --mdef esm20.nex -B 1000

This lets IQ-TREE's own ML machinery assign sites to ESM-2-derived
frequency classes using the alignment data. ESM-2 shapes the hypothesis
space; the data navigates it.

Usage:
    python scripts/build_esm2_mixture.py [--k 20] [--output esm20.nex]
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

T0 = time.time()
def log(msg): print(f"[{time.time()-T0:5.1f}s] {msg}", flush=True)

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
VALID_AA = set(AA_ORDER)
IQTREE_ORDER = "ARNDCQEGHILKMFPSTWYV"
REORDER = [AA_ORDER.index(aa) for aa in IQTREE_ORDER]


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
    raw_to_clean = {}
    clean_idx = 0
    for i, c in enumerate(raw_seq):
        if c in VALID_AA:
            raw_to_clean[i] = clean_idx
            clean_idx += 1
    aln_to_clean = []
    raw_idx = 0
    for c in aligned_seq:
        if c == '-' or c == '.':
            aln_to_clean.append(None)
        else:
            aln_to_clean.append(raw_to_clean.get(raw_idx))
            raw_idx += 1
    return aln_to_clean


def collect_all_site_profiles(families_dir, family_ids):
    """Collect averaged ESM-2 profiles from all alignment columns across families.

    Returns (N_total_sites, 20) array in AA_ORDER.
    """
    all_profiles = []

    for fam_id in family_ids:
        fam_dir = families_dir / fam_id
        marg_path = fam_dir / "marginals.npz"
        aln_path = fam_dir / "mafft_aligned.faa"

        if not marg_path.exists() or not aln_path.exists():
            continue

        data = np.load(marg_path, allow_pickle=True)
        marginals_list = list(data["marginals"])
        raw_records = parse_fasta(str(fam_dir / "seqs.faa"))
        aln_records = parse_fasta(str(aln_path))
        raw_name_to_idx = {r[0]: i for i, r in enumerate(raw_records)}
        aln_len = len(aln_records[0][1])

        # Build gap maps
        gap_maps = {}
        for aln_name, aln_seq in aln_records:
            raw_idx = raw_name_to_idx[aln_name]
            gap_maps[aln_name] = build_gap_map(raw_records[raw_idx][1], aln_seq)

        # Average ESM-2 profile per column
        for col in range(aln_len):
            profiles = []
            for aln_name, _ in aln_records:
                raw_idx = raw_name_to_idx[aln_name]
                gmap = gap_maps[aln_name]
                clean_pos = gmap[col]
                if clean_pos is not None:
                    marg = marginals_list[raw_idx]
                    if clean_pos < marg.shape[0]:
                        profiles.append(np.exp(marg[clean_pos]))
            if len(profiles) >= 3:  # need enough taxa for meaningful average
                avg = np.mean(profiles, axis=0)
                avg = avg / avg.sum()  # renormalize
                all_profiles.append(avg)

    return np.array(all_profiles)


def write_iqtree_mixture_nexus(centroids, model_name, output_path):
    """Write K frequency profiles as IQ-TREE NEXUS model definition.

    Format from IQ-TREE docs:
    https://github.com/Cibiv/IQ-TREE/wiki/Complex-Models#user-defined-models

    Each frequency class is defined as a separate frequency model,
    then combined in a FMIX.
    """
    k = centroids.shape[0]

    with open(output_path, "w") as f:
        f.write("#NEXUS\n\n")
        f.write("begin models;\n\n")

        # Define each frequency class
        for i in range(k):
            freq = centroids[i]
            # Reorder to IQ-TREE order
            freq_iq = freq[REORDER]
            # Add pseudocount and renormalize
            freq_iq = freq_iq + 1e-6
            freq_iq = freq_iq / freq_iq.sum()

            freq_str = " ".join(f"{x:.8f}" for x in freq_iq)
            f.write(f"  frequency {model_name}{i+1} = {freq_str};\n")

        f.write("\n")

        # Define the mixture model
        components = ",".join(f"{model_name}{i+1}" for i in range(k))
        f.write(f"  model {model_name} = FMIX{{{components}}};\n")

        f.write("\nend;\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k", type=int, default=20, help="Number of mixture classes (default: 20)")
    parser.add_argument("--output", type=str, default="data/ensembl_compara/esm_mixture.nex")
    parser.add_argument("--model-name", type=str, default=None,
                        help="Model name in NEXUS (default: ESMK, e.g. ESM20)")
    parser.add_argument("--families-csv", type=str,
                        default="data/ensembl_compara/ou_20d_results.csv",
                        help="CSV with family IDs")
    args = parser.parse_args()

    if args.model_name is None:
        args.model_name = f"ESM{args.k}"

    families_dir = Path("data/ensembl_compara/families")

    # Get all families with marginals
    family_ids = []
    if Path(args.families_csv).exists():
        with open(args.families_csv) as f:
            family_ids = [r["family"] for r in csv.DictReader(f)]
    else:
        for d in sorted(families_dir.iterdir()):
            if (d / "marginals.npz").exists():
                family_ids.append(d.name)

    log(f"Collecting ESM-2 profiles from {len(family_ids)} families...")
    profiles = collect_all_site_profiles(families_dir, family_ids)
    log(f"Collected {profiles.shape[0]} site profiles (20D each)")

    # K-means clustering
    log(f"K-means clustering into {args.k} classes...")
    km = KMeans(n_clusters=args.k, n_init=10, max_iter=300, random_state=42)
    km.fit(profiles)
    centroids = km.cluster_centers_
    log(f"Clustering done. Inertia: {km.inertia_:.1f}")

    # Report cluster sizes
    labels = km.labels_
    for i in range(args.k):
        n = (labels == i).sum()
        top_aa = IQTREE_ORDER[np.argmax(centroids[i][REORDER])]
        log(f"  Class {i+1:2d}: {n:5d} sites, dominant AA: {top_aa}")

    # Write NEXUS model definition
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_iqtree_mixture_nexus(centroids, args.model_name, out_path)
    log(f"Model written to {out_path}")
    log(f"Usage: iqtree -s aligned.faa -m 'LG+{args.model_name}+G4' --mdef {out_path} -B 1000")

    return 0


if __name__ == "__main__":
    sys.exit(main())
