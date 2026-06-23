#!/usr/bin/env python3
"""Build per-family ESM-2 frequency mixture models using GMM + BIC selection.

For each family:
  1. Collect ESM-2 marginal profiles at each alignment column
  2. Fit Gaussian Mixture Models for k = 2..max_k
  3. Select k with lowest BIC
  4. Write per-family IQ-TREE NEXUS model definition

Usage:
    PYTHONPATH=src python scripts/build_perfamily_gmm.py [--max-k 30] [--min-k 2]
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.mixture import GaussianMixture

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


def collect_family_profiles(fam_dir):
    """Collect per-column averaged ESM-2 profiles for one family.

    Returns (n_cols, 20) array in AA_ORDER (probabilities, not log-probs).
    Only returns columns with >= 3 non-gap taxa.
    """
    marg_data = np.load(fam_dir / "marginals.npz", allow_pickle=True)
    marginals_list = list(marg_data["marginals"])

    raw_records = parse_fasta(str(fam_dir / "seqs.faa"))
    aln_path = fam_dir / "mafft_aligned.faa"
    aln_records = parse_fasta(str(aln_path))
    raw_name_to_idx = {r[0]: i for i, r in enumerate(raw_records)}
    aln_len = len(aln_records[0][1])

    gap_maps = {}
    for aln_name, aln_seq in aln_records:
        raw_idx = raw_name_to_idx[aln_name]
        gap_maps[aln_name] = build_gap_map(raw_records[raw_idx][1], aln_seq)

    profiles = []
    for col in range(aln_len):
        col_profiles = []
        for aln_name, _ in aln_records:
            raw_idx = raw_name_to_idx[aln_name]
            gmap = gap_maps[aln_name]
            clean_pos = gmap[col]
            if clean_pos is not None:
                marg = marginals_list[raw_idx]
                if clean_pos < marg.shape[0]:
                    col_profiles.append(np.exp(marg[clean_pos]))
        if len(col_profiles) >= 3:
            avg = np.mean(col_profiles, axis=0)
            avg = avg / avg.sum()
            profiles.append(avg)

    return np.array(profiles) if profiles else np.zeros((0, 20))


def fit_gmm_bic(profiles, min_k=2, max_k=30):
    """Fit GMMs for k=min_k..max_k, return best model by BIC.

    Returns (best_gmm, best_k, bic_scores).
    """
    n_samples = profiles.shape[0]
    # Cap max_k at n_samples / 3 to avoid degenerate fits
    max_k = min(max_k, max(min_k, n_samples // 3))

    best_bic = np.inf
    best_gmm = None
    best_k = min_k
    bic_scores = {}

    for k in range(min_k, max_k + 1):
        try:
            gmm = GaussianMixture(
                n_components=k,
                covariance_type="diag",  # diagonal covariance — fast, avoids overfitting
                n_init=3,
                max_iter=200,
                random_state=42,
            )
            gmm.fit(profiles)
            bic = gmm.bic(profiles)
            bic_scores[k] = bic

            if bic < best_bic:
                best_bic = bic
                best_gmm = gmm
                best_k = k
        except Exception:
            # Can happen with too few samples for k components
            continue

    return best_gmm, best_k, bic_scores


def write_family_mixture_nexus(means, model_name, output_path, pseudocount=1e-6):
    """Write GMM means as IQ-TREE NEXUS model definition."""
    k = means.shape[0]

    with open(output_path, "w") as f:
        f.write("#NEXUS\n\n")
        f.write("begin models;\n\n")

        for i in range(k):
            freq = means[i].copy()
            # Ensure non-negative (GMM means can drift slightly negative)
            freq = np.maximum(freq, 0.0)
            # Reorder to IQ-TREE order
            freq_iq = freq[REORDER]
            freq_iq = freq_iq + pseudocount
            freq_iq = freq_iq / freq_iq.sum()

            freq_str = " ".join(f"{x:.8f}" for x in freq_iq)
            f.write(f"  frequency {model_name}{i+1} = {freq_str};\n")

        f.write("\n")
        components = ",".join(f"{model_name}{i+1}" for i in range(k))
        f.write(f"  model {model_name} = FMIX{{{components}}};\n")
        f.write("\nend;\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--min-k", type=int, default=2)
    parser.add_argument("--max-k", type=int, default=30)
    parser.add_argument("--families", nargs="*", help="Specific families (default: all with marginals)")
    args = parser.parse_args()

    families_dir = Path("data/ensembl_compara/families")

    # Find families with marginals + alignment
    if args.families:
        fam_dirs = [families_dir / f for f in args.families]
    else:
        fam_dirs = []
        for d in sorted(families_dir.iterdir()):
            if not d.is_dir():
                continue
            if (d / "marginals.npz").exists() and (d / "mafft_aligned.faa").exists():
                fam_dirs.append(d)

    log(f"Building per-family GMM mixtures for {len(fam_dirs)} families (k={args.min_k}..{args.max_k})")

    summary = []

    for fi, fam_dir in enumerate(fam_dirs):
        fam_id = fam_dir.name

        # Output path
        out_dir = fam_dir / "revbayes"  # reuse dir, or put alongside
        out_path = fam_dir / f"esm_gmm.nex"

        if out_path.exists():
            log(f"[{fi+1}/{len(fam_dirs)}] {fam_id} — cached")
            # Read k from existing file
            text = out_path.read_text()
            k = text.count("frequency ")
            summary.append({"family": fam_id, "k": k, "status": "cached"})
            continue

        # Collect profiles
        profiles = collect_family_profiles(fam_dir)
        n_sites = profiles.shape[0]

        if n_sites < 10:
            log(f"[{fi+1}/{len(fam_dirs)}] {fam_id} — too few sites ({n_sites}), skip")
            continue

        # Fit GMM with BIC selection
        gmm, best_k, bics = fit_gmm_bic(profiles, args.min_k, args.max_k)

        if gmm is None:
            log(f"[{fi+1}/{len(fam_dirs)}] {fam_id} — GMM fitting failed")
            continue

        # Write model
        model_name = f"ESMG"
        write_family_mixture_nexus(gmm.means_, model_name, out_path)

        # Report BIC curve
        bic_str = " ".join(f"k={k}:{b:.0f}" for k, b in sorted(bics.items())[:5])
        log(f"[{fi+1}/{len(fam_dirs)}] {fam_id} sites={n_sites} best_k={best_k} "
            f"BIC={bics[best_k]:.0f} ({bic_str}...)")

        summary.append({
            "family": fam_id,
            "n_sites": n_sites,
            "k": best_k,
            "bic": bics[best_k],
        })

    # Write summary
    if summary:
        out_csv = Path("data/ensembl_compara/gmm_k_selection.csv")
        with open(out_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=summary[0].keys())
            writer.writeheader()
            writer.writerows(summary)
        log(f"\nK selection summary: {out_csv}")

        ks = [s["k"] for s in summary if "k" in s]
        log(f"K distribution: min={min(ks)}, max={max(ks)}, median={np.median(ks):.0f}, "
            f"mean={np.mean(ks):.1f}")

    log(f"\nDone. Total time: {time.time()-T0:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
