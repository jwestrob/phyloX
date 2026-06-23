#!/usr/bin/env python3
"""Diagnose NW embedding distance saturation at high divergence.

Checks whether NW distances compress (saturate) for highly divergent pairs,
which would explain why NJ produces bad trees despite high Mantel correlation.

Also computes four-point condition violation rate for sampled quartets.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import stats

# ── project imports ──────────────────────────────────────────────────────
from khopesh.tools.embed_goldtrees import parse_fasta, extract_residue_embeddings
from khopesh.goldtree_registry import get_goldtree_dataset
from khopesh.cli import _parse_newick_simple
from khopesh.embedding_align import pairwise_nw_distances
from khopesh.tree import pairwise_leaf_distances

PROCESSED_ROOT = "data/goldtrees/processed"
DATASET_ID = "treefam:TF101068"
OUT_DIR = Path("data/diagnostics")
OUT_DIR.mkdir(parents=True, exist_ok=True)

GAP_OPEN = -50.0
GAP_EXTEND = -25.0


# ── helpers ──────────────────────────────────────────────────────────────

def upper_tri(mat: np.ndarray) -> np.ndarray:
    """Return the strict upper-triangle values of a square matrix."""
    idx = np.triu_indices_from(mat, k=1)
    return mat[idx]


def four_point_violation_rate(
    D: np.ndarray, n_samples: int = 50_000, seed: int = 42
) -> tuple[float, int, int]:
    """Estimate the fraction of quartets violating the four-point condition.

    For a tree-additive metric, for any four leaves i,j,k,l the largest
    two of {d(i,j)+d(k,l), d(i,k)+d(j,l), d(i,l)+d(j,k)} must be equal.
    Equivalently, the largest sum must be >= the second-largest (with equality
    for a perfect tree metric).

    A violation occurs when the ordering is ambiguous — specifically when
    the two largest sums are NOT equal, meaning the distance matrix is
    not tree-additive. We use a relative tolerance for floating-point.

    Returns (violation_rate, n_violations, n_tested).
    """
    n = D.shape[0]
    rng = np.random.default_rng(seed)

    all_quartets = list(itertools.combinations(range(n), 4))
    if len(all_quartets) <= n_samples:
        quartets = all_quartets
    else:
        quartets = [all_quartets[i] for i in rng.choice(len(all_quartets), n_samples, replace=False)]

    violations = 0
    for i, j, k, l in quartets:
        s1 = D[i, j] + D[k, l]
        s2 = D[i, k] + D[j, l]
        s3 = D[i, l] + D[j, k]
        sums = sorted([s1, s2, s3])
        # Four-point condition: the two largest sums must be equal
        # Use relative tolerance
        largest = sums[2]
        second = sums[1]
        if largest > 0:
            rel_diff = (largest - second) / largest
            if rel_diff > 0.01:  # >1% relative difference → violation
                violations += 1

    return violations / len(quartets), violations, len(quartets)


# ══════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════

def main() -> None:
    # ── 1. Load dataset ──────────────────────────────────────────────────
    print("1. Loading dataset...", flush=True)
    ds = get_goldtree_dataset(PROCESSED_ROOT, DATASET_ID)
    records = parse_fasta(ds.fasta_path)
    newick = ds.reference_newick_path.read_text().strip()
    print(f"   {len(records)} sequences loaded from {ds.fasta_path}", flush=True)

    # ── 2. Parse reference tree and get leaf ordering ────────────────────
    print("2. Parsing reference tree...", flush=True)
    tree = _parse_newick_simple(newick)
    print(f"   {tree.num_nodes} nodes, {tree.leaf_count} leaves", flush=True)

    # The Newick parser assigns leaf indices 0..N-1 in traversal order.
    # We need to figure out that order to match embeddings to tree leaves.
    # Re-parse to extract leaf names in order.
    from khopesh.cli import _Tokenizer
    nwk_stripped = newick.strip().rstrip(";")

    tok = _Tokenizer(nwk_stripped)
    _nodes_tmp: list[dict] = []
    _leaf_names_ordered: list[str] = []

    def _new_node(name="", is_leaf=False):
        nid = len(_nodes_tmp)
        _nodes_tmp.append({"id": nid, "name": name, "is_leaf": is_leaf})
        if is_leaf:
            _leaf_names_ordered.append(name)
        return nid

    def _parse_subtree():
        if tok.peek() == "(":
            tok.consume("(")
            children = [_parse_subtree()]
            while tok.peek() == ",":
                tok.consume(",")
                children.append(_parse_subtree())
            tok.consume(")")
            label = ""
            if tok.peek() not in (None, ":", ",", ")", ";", "("):
                label = tok.read_label()
            blen = 1e-6
            if tok.peek() == ":":
                tok.consume(":")
                blen = max(tok.read_branch_length(), 0.0)
            nid = _new_node(name=label, is_leaf=False)
            return nid, blen
        else:
            name = tok.read_label()
            blen = 1e-6
            if tok.peek() == ":":
                tok.consume(":")
                blen = max(tok.read_branch_length(), 0.0)
            return _new_node(name=name, is_leaf=True), blen

    _parse_subtree()
    tree_leaf_names = _leaf_names_ordered
    print(f"   Tree leaf order: {tree_leaf_names}", flush=True)

    # Build FASTA label → index map
    fasta_label_to_idx = {label: i for i, (label, _) in enumerate(records)}
    fasta_labels = [label for label, _ in records]
    print(f"   FASTA label order: {fasta_labels}", flush=True)

    # Check all tree leaves have a matching FASTA record
    for tl in tree_leaf_names:
        if tl not in fasta_label_to_idx:
            print(f"   WARNING: tree leaf '{tl}' not found in FASTA!", flush=True)

    # Reorder records to match tree leaf order
    reorder_idx = [fasta_label_to_idx[name] for name in tree_leaf_names]
    records_ordered = [records[i] for i in reorder_idx]
    print(f"   Reordered {len(records_ordered)} records to match tree leaf indices", flush=True)

    # ── 3. Load ESM-2 and extract embeddings ─────────────────────────────
    print("3. Loading ESM-2 650M model...", flush=True)
    model, alphabet = torch.hub.load("facebookresearch/esm:main", "esm2_t33_650M_UR50D")
    batch_converter = alphabet.get_batch_converter()
    repr_layer = model.num_layers

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    model = model.eval().to(device)
    print(f"   Model loaded on {device}, embed_dim={model.embed_dim}", flush=True)

    print("4. Extracting per-residue embeddings...", flush=True)
    residue_clouds = extract_residue_embeddings(
        records_ordered, model, alphabet, batch_converter,
        repr_layer, device, batch_size=2,
    )
    for i, cloud in enumerate(residue_clouds):
        print(f"   {tree_leaf_names[i]}: {cloud.shape}", flush=True)

    # Free GPU memory
    del model
    if device.type in ("cuda", "mps"):
        torch.mps.empty_cache() if device.type == "mps" else torch.cuda.empty_cache()

    # ── 4. Compute NW pairwise distances ─────────────────────────────────
    print("5. Computing NW pairwise distances (gap_open={}, gap_extend={})...".format(
        GAP_OPEN, GAP_EXTEND), flush=True)
    nw_dist = pairwise_nw_distances(residue_clouds, gap_open=GAP_OPEN, gap_extend=GAP_EXTEND)
    print(f"   NW distance matrix shape: {nw_dist.shape}", flush=True)
    print(f"   NW distance range: [{nw_dist[nw_dist > 0].min():.4f}, {nw_dist.max():.4f}]", flush=True)

    # ── 5. Compute patristic distances ───────────────────────────────────
    print("6. Computing patristic distances from reference tree...", flush=True)
    pat_dist = pairwise_leaf_distances(tree)
    print(f"   Patristic distance matrix shape: {pat_dist.shape}", flush=True)
    print(f"   Patristic distance range: [{pat_dist[pat_dist > 0].min():.6f}, {pat_dist.max():.6f}]", flush=True)

    # ── 6. Correlation statistics ────────────────────────────────────────
    print("\n" + "=" * 70, flush=True)
    print("CORRELATION ANALYSIS: NW distance vs Patristic distance", flush=True)
    print("=" * 70, flush=True)

    nw_upper = upper_tri(nw_dist)
    pat_upper = upper_tri(pat_dist)

    pearson_r, pearson_p = stats.pearsonr(nw_upper, pat_upper)
    spearman_r, spearman_p = stats.spearmanr(nw_upper, pat_upper)

    print(f"   Pearson  r = {pearson_r:.4f}  (p = {pearson_p:.2e})", flush=True)
    print(f"   Spearman r = {spearman_r:.4f}  (p = {spearman_p:.2e})", flush=True)

    # ── 7. Saturation / compression analysis ─────────────────────────────
    print("\n" + "=" * 70, flush=True)
    print("SATURATION / COMPRESSION ANALYSIS", flush=True)
    print("=" * 70, flush=True)

    # Bin by patristic distance percentiles
    percentiles = [0, 25, 50, 75, 90, 100]
    pat_pcts = np.percentile(pat_upper, percentiles)
    print(f"\n   Patristic distance percentiles: {dict(zip(percentiles, [f'{v:.4f}' for v in pat_pcts]))}", flush=True)

    print("\n   NW distance statistics by patristic distance bin:", flush=True)
    print(f"   {'Patristic bin':>25s}  {'N':>5s}  {'NW mean':>10s}  {'NW std':>10s}  {'NW min':>10s}  {'NW max':>10s}  {'NW range':>10s}", flush=True)
    print("   " + "-" * 85, flush=True)

    bin_edges = pat_pcts
    for b in range(len(bin_edges) - 1):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == len(bin_edges) - 2:
            mask = (pat_upper >= lo) & (pat_upper <= hi)
        else:
            mask = (pat_upper >= lo) & (pat_upper < hi)
        nw_in_bin = nw_upper[mask]
        if len(nw_in_bin) == 0:
            continue
        label = f"[{lo:.3f}, {hi:.3f})"
        print(f"   {label:>25s}  {len(nw_in_bin):>5d}  {nw_in_bin.mean():>10.4f}  {nw_in_bin.std():>10.4f}  {nw_in_bin.min():>10.4f}  {nw_in_bin.max():>10.4f}  {nw_in_bin.max()-nw_in_bin.min():>10.4f}", flush=True)

    # Check ratio of NW range in top quartile vs bottom quartile
    q25 = np.percentile(pat_upper, 25)
    q75 = np.percentile(pat_upper, 75)

    low_mask = pat_upper <= q25
    high_mask = pat_upper >= q75

    nw_low = nw_upper[low_mask]
    nw_high = nw_upper[high_mask]

    low_range = nw_low.max() - nw_low.min() if len(nw_low) > 1 else 0
    high_range = nw_high.max() - nw_high.min() if len(nw_high) > 1 else 0

    print(f"\n   Bottom quartile (pat <= {q25:.4f}): NW range = {low_range:.4f}, mean = {nw_low.mean():.4f}", flush=True)
    print(f"   Top quartile    (pat >= {q75:.4f}): NW range = {high_range:.4f}, mean = {nw_high.mean():.4f}", flush=True)

    if low_range > 0:
        compression_ratio = high_range / low_range
        print(f"   Compression ratio (high_range / low_range): {compression_ratio:.4f}", flush=True)
        if compression_ratio < 0.5:
            print("   >>> SATURATION DETECTED: High-divergence pairs show compressed NW distances!", flush=True)
        elif compression_ratio < 1.0:
            print("   >>> MILD COMPRESSION: Some loss of resolution at high divergence.", flush=True)
        else:
            print("   >>> NO COMPRESSION: NW distances scale well across the full range.", flush=True)

    # Check if the slope flattens at high patristic distance
    # Fit linear model to bottom half and top half separately
    median_pat = np.median(pat_upper)
    low_half = pat_upper <= median_pat
    high_half = pat_upper > median_pat

    if low_half.sum() > 2 and high_half.sum() > 2:
        slope_low, _, _, _, _ = stats.linregress(pat_upper[low_half], nw_upper[low_half])
        slope_high, _, _, _, _ = stats.linregress(pat_upper[high_half], nw_upper[high_half])
        print(f"\n   Slope (low-divergence half):  {slope_low:.4f}", flush=True)
        print(f"   Slope (high-divergence half): {slope_high:.4f}", flush=True)
        print(f"   Slope ratio (high/low):       {slope_high/slope_low:.4f}" if slope_low != 0 else "   Slope ratio: N/A", flush=True)

    # ── 8. Four-point condition violation rate ────────────────────────────
    print("\n" + "=" * 70, flush=True)
    print("FOUR-POINT CONDITION VIOLATION ANALYSIS", flush=True)
    print("=" * 70, flush=True)

    # On the NW distance matrix
    viol_rate_nw, n_viol_nw, n_tested_nw = four_point_violation_rate(nw_dist)
    print(f"   NW distances:       {n_viol_nw}/{n_tested_nw} quartets violated ({viol_rate_nw*100:.1f}%)", flush=True)

    # On the patristic distance matrix (should be ~0 for a true tree metric)
    viol_rate_pat, n_viol_pat, n_tested_pat = four_point_violation_rate(pat_dist)
    print(f"   Patristic distances: {n_viol_pat}/{n_tested_pat} quartets violated ({viol_rate_pat*100:.1f}%)", flush=True)

    if viol_rate_nw > 0.3:
        print("   >>> HIGH VIOLATION RATE: NW distances are far from tree-additive.", flush=True)
        print("       NJ will produce poor topologies even if Mantel r is high.", flush=True)
    elif viol_rate_nw > 0.1:
        print("   >>> MODERATE VIOLATION RATE: NW distances have non-trivial non-additivity.", flush=True)
    else:
        print("   >>> LOW VIOLATION RATE: NW distances are approximately tree-additive.", flush=True)

    # ── 9. Scatter plot ──────────────────────────────────────────────────
    print("\n7. Generating scatter plot...", flush=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left panel: scatter with regression line
    ax = axes[0]
    ax.scatter(pat_upper, nw_upper, alpha=0.6, s=40, edgecolors="k", linewidths=0.3)

    # Fit and plot overall regression line
    slope, intercept, r_val, _, _ = stats.linregress(pat_upper, nw_upper)
    x_fit = np.linspace(pat_upper.min(), pat_upper.max(), 100)
    ax.plot(x_fit, slope * x_fit + intercept, "r--", linewidth=2,
            label=f"Linear fit: r={r_val:.3f}")

    # LOWESS for non-linear trend
    try:
        from statsmodels.nonparametric.smoothers_lowess import lowess
        smoothed = lowess(nw_upper, pat_upper, frac=0.5)
        ax.plot(smoothed[:, 0], smoothed[:, 1], "g-", linewidth=2.5, label="LOWESS")
    except ImportError:
        pass

    ax.set_xlabel("Patristic distance (reference tree)", fontsize=12)
    ax.set_ylabel("NW embedding distance", fontsize=12)
    ax.set_title(f"NW vs Patristic Distance — {DATASET_ID}\n"
                 f"Pearson r={pearson_r:.3f}, Spearman r={spearman_r:.3f}",
                 fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # Right panel: residuals from linear fit to visualize saturation
    ax2 = axes[1]
    predicted = slope * pat_upper + intercept
    residuals = nw_upper - predicted

    ax2.scatter(pat_upper, residuals, alpha=0.6, s=40, c="darkorange",
                edgecolors="k", linewidths=0.3)
    ax2.axhline(0, color="red", linestyle="--", linewidth=1)

    # Running mean of residuals
    sort_idx = np.argsort(pat_upper)
    pat_sorted = pat_upper[sort_idx]
    res_sorted = residuals[sort_idx]
    window = max(len(res_sorted) // 5, 3)
    running_mean = np.convolve(res_sorted, np.ones(window) / window, mode="valid")
    x_running = pat_sorted[window // 2: window // 2 + len(running_mean)]
    ax2.plot(x_running, running_mean, "b-", linewidth=2.5, label=f"Running mean (w={window})")

    ax2.set_xlabel("Patristic distance (reference tree)", fontsize=12)
    ax2.set_ylabel("Residual (NW - linear prediction)", fontsize=12)
    ax2.set_title("Residuals from linear fit\n"
                   "(negative at high patristic = saturation)", fontsize=11)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    scatter_path = OUT_DIR / "nw_vs_patristic.png"
    fig.savefig(scatter_path, dpi=150)
    plt.close(fig)
    print(f"   Saved scatter plot to {scatter_path}", flush=True)

    # ── 10. Additional diagnostic: distance rank plot ────────────────────
    print("8. Generating rank-order diagnostic plot...", flush=True)

    fig2, ax3 = plt.subplots(figsize=(8, 6))

    # Rank both distance sets and compare
    pat_rank = stats.rankdata(pat_upper)
    nw_rank = stats.rankdata(nw_upper)

    ax3.scatter(pat_rank, nw_rank, alpha=0.5, s=30, edgecolors="k", linewidths=0.2)
    ax3.plot([0, max(pat_rank)], [0, max(nw_rank)], "r--", linewidth=1, label="Perfect agreement")
    ax3.set_xlabel("Patristic distance rank", fontsize=12)
    ax3.set_ylabel("NW distance rank", fontsize=12)
    ax3.set_title(f"Rank-order comparison — {DATASET_ID}\n"
                  f"Spearman r = {spearman_r:.3f}", fontsize=11)
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3)

    rank_path = OUT_DIR / "nw_vs_patristic_ranks.png"
    fig2.savefig(rank_path, dpi=150)
    plt.close(fig2)
    print(f"   Saved rank plot to {rank_path}", flush=True)

    # ── 11. Print the full distance matrices for inspection ──────────────
    print("\n" + "=" * 70, flush=True)
    print("PAIRWISE DISTANCE MATRICES (upper triangle)", flush=True)
    print("=" * 70, flush=True)
    n = len(tree_leaf_names)
    short_names = [name[:12] for name in tree_leaf_names]

    print("\n   NW Distance Matrix:", flush=True)
    header = "              " + "  ".join(f"{s:>12s}" for s in short_names)
    print(header, flush=True)
    for i in range(n):
        row = f"   {short_names[i]:>12s}"
        for j in range(n):
            if j > i:
                row += f"  {nw_dist[i,j]:>12.4f}"
            else:
                row += f"  {'':>12s}"
        print(row, flush=True)

    print("\n   Patristic Distance Matrix:", flush=True)
    print(header, flush=True)
    for i in range(n):
        row = f"   {short_names[i]:>12s}"
        for j in range(n):
            if j > i:
                row += f"  {pat_dist[i,j]:>12.6f}"
            else:
                row += f"  {'':>12s}"
        print(row, flush=True)

    # ── Summary ──────────────────────────────────────────────────────────
    print("\n" + "=" * 70, flush=True)
    print("SUMMARY", flush=True)
    print("=" * 70, flush=True)
    print(f"   Family: {DATASET_ID} ({n} sequences)", flush=True)
    print(f"   NW params: gap_open={GAP_OPEN}, gap_extend={GAP_EXTEND}", flush=True)
    print(f"   Pearson r:  {pearson_r:.4f}", flush=True)
    print(f"   Spearman r: {spearman_r:.4f}", flush=True)
    print(f"   Four-point violation rate (NW): {viol_rate_nw*100:.1f}%", flush=True)
    print(f"   Four-point violation rate (patristic): {viol_rate_pat*100:.1f}%", flush=True)

    gap = pearson_r - spearman_r
    print(f"\n   Pearson - Spearman gap: {gap:.4f}", flush=True)
    if gap > 0.05:
        print("   >>> Large Pearson-Spearman gap suggests non-linear relationship (saturation).", flush=True)
    else:
        print("   >>> Small Pearson-Spearman gap: relationship is approximately linear.", flush=True)

    print("\nDone.", flush=True)


if __name__ == "__main__":
    main()
