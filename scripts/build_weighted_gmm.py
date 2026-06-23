#!/usr/bin/env python3
"""Per-family GMM on marginals, weighted by info geometry column quality.

For each family:
  1. Load per-column OU alpha matrix (n_cols, 1280) from info geometry
  2. Compute per-column "phylogenetic quality" score = mean alpha across dims
  3. Weight columns by quality when fitting GMM on 20D marginals
  4. BIC-select k in weighted space
  5. Write IQ-TREE NEXUS model definition

Columns where the 1280D embedding is conserved (high mean α) get more
weight in the clustering. Columns where it drifts (noisy) get downweighted.

Usage:
    PYTHONPATH=src python scripts/build_weighted_gmm.py
"""
import csv
import json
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


def collect_family_profiles_with_columns(fam_dir):
    """Collect per-column averaged ESM-2 marginal profiles.

    Returns (profiles, kept_col_indices) where:
      profiles: (n_kept_cols, 20) array of AA probabilities
      kept_col_indices: which alignment columns these correspond to
    """
    marg_data = np.load(fam_dir / "marginals.npz", allow_pickle=True)
    marginals_list = list(marg_data["marginals"])

    raw_records = parse_fasta(str(fam_dir / "seqs.faa"))
    aln_records = parse_fasta(str(fam_dir / "mafft_aligned.faa"))
    raw_name_to_idx = {r[0]: i for i, r in enumerate(raw_records)}
    aln_len = len(aln_records[0][1])

    gap_maps = {}
    for aln_name, aln_seq in aln_records:
        raw_idx = raw_name_to_idx[aln_name]
        gap_maps[aln_name] = build_gap_map(raw_records[raw_idx][1], aln_seq)

    profiles = []
    kept_cols = []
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
            kept_cols.append(col)

    return np.array(profiles) if profiles else np.zeros((0, 20)), np.array(kept_cols)


def get_column_weights(fam_id, kept_cols, geom_dir):
    """Get per-column phylogenetic quality weights from info geometry.

    Returns (n_kept_cols,) array of weights. Higher = more phylogenetically
    informative column (higher mean OU alpha across 1280D).
    """
    alpha_path = geom_dir / f"{fam_id}_alphas.npz"
    if not alpha_path.exists():
        # No info geometry data — uniform weights
        return np.ones(len(kept_cols))

    data = np.load(alpha_path)
    alpha_matrix = data["alphas"]  # (n_geom_cols, 1280)
    geom_cols = data["columns"]   # which alignment columns these are

    # Map kept_cols to geom_cols
    geom_col_set = {int(c): i for i, c in enumerate(geom_cols)}
    weights = np.ones(len(kept_cols))

    for i, col in enumerate(kept_cols):
        if int(col) in geom_col_set:
            gi = geom_col_set[int(col)]
            # Mean alpha across 1280 dimensions at this column
            row = alpha_matrix[gi]
            valid = row > 0
            if valid.sum() > 0:
                weights[i] = np.median(row[valid])

    # Normalize so weights sum to n (preserves effective sample size)
    weights = weights / weights.mean()
    return weights


def fit_weighted_gmm_bic(profiles, weights, min_k=2, max_k=25):
    """Fit GMMs with importance resampling, select k by BIC.

    sklearn GMM doesn't support sample_weight, so we resample the data
    proportional to weights. High-weight columns (phylogenetically informative)
    get duplicated; low-weight columns get dropped.
    """
    n_samples = profiles.shape[0]
    max_k = min(max_k, max(min_k, n_samples // 3))

    # Importance resample: draw n_samples with replacement, weighted
    rng = np.random.default_rng(42)
    probs = weights / weights.sum()
    resample_idx = rng.choice(n_samples, size=n_samples, replace=True, p=probs)
    resampled = profiles[resample_idx]

    best_bic = np.inf
    best_gmm = None
    best_k = min_k

    for k in range(min_k, max_k + 1):
        try:
            gmm = GaussianMixture(
                n_components=k,
                covariance_type="diag",
                n_init=3,
                max_iter=200,
                random_state=42,
            )
            gmm.fit(resampled)
            bic = gmm.bic(resampled)
            if bic < best_bic:
                best_bic = bic
                best_gmm = gmm
                best_k = k
        except Exception:
            continue

    return best_gmm, best_k, best_bic


def write_mixture_nexus(means, model_name, output_path, pseudocount=1e-6):
    k = means.shape[0]
    with open(output_path, "w") as f:
        f.write("#NEXUS\n\nbegin models;\n\n")
        for i in range(k):
            freq = np.maximum(means[i], 0.0)
            freq_iq = freq[REORDER]
            freq_iq = freq_iq + pseudocount
            freq_iq = freq_iq / freq_iq.sum()
            freq_str = " ".join(f"{x:.8f}" for x in freq_iq)
            f.write(f"  frequency {model_name}{i+1} = {freq_str};\n")
        f.write(f"\n  model {model_name} = FMIX{{{','.join(f'{model_name}{i+1}' for i in range(k))}}};\n")
        f.write("\nend;\n")


def main():
    families_dir = Path("data/ensembl_compara/families")
    geom_dir = Path("data/ensembl_compara/info_geometry_1280d")

    ready = []
    for d in sorted(families_dir.iterdir()):
        if not d.is_dir():
            continue
        if not all((d / f).exists() for f in ["marginals.npz", "mafft_aligned.faa"]):
            continue
        ready.append(d)

    log(f"Building weighted GMM for {len(ready)} families")

    summary = []

    for fi, fam_dir in enumerate(ready):
        fam_id = fam_dir.name
        out_path = fam_dir / "esm_wgmm.nex"

        # Collect profiles and column indices
        profiles, kept_cols = collect_family_profiles_with_columns(fam_dir)
        if profiles.shape[0] < 10:
            log(f"[{fi+1}/{len(ready)}] {fam_id} — too few columns, skip")
            continue

        # Get info-geometry column weights
        weights = get_column_weights(fam_id, kept_cols, geom_dir)

        # Fit weighted GMM
        gmm, best_k, bic = fit_weighted_gmm_bic(profiles, weights)
        if gmm is None:
            log(f"[{fi+1}/{len(ready)}] {fam_id} — GMM failed")
            continue

        # Write model
        write_mixture_nexus(gmm.means_, "ESMW", out_path)

        summary.append({"family": fam_id, "n_sites": profiles.shape[0], "k": best_k, "bic": bic})

        if (fi + 1) % 20 == 0 or fi == len(ready) - 1:
            ks = [s["k"] for s in summary]
            log(f"[{fi+1}/{len(ready)}] {fam_id} k={best_k} (running median k={np.median(ks):.0f})")

    # Summary
    if summary:
        ks = [s["k"] for s in summary]
        log(f"\nWeighted GMM k distribution: min={min(ks)}, max={max(ks)}, "
            f"median={np.median(ks):.0f}, mean={np.mean(ks):.1f}")

        out_csv = Path("data/ensembl_compara/wgmm_k_selection.csv")
        with open(out_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=summary[0].keys())
            writer.writeheader()
            writer.writerows(summary)
        log(f"K selection: {out_csv}")

    log(f"\nDone. Total time: {time.time()-T0:.0f}s")


if __name__ == "__main__":
    main()
