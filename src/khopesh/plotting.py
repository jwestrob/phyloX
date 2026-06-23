from __future__ import annotations

import re
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from .benchmark import BenchmarkSuite, FamilyBenchmarkResult

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_GEO_KEY_RE = re.compile(r"^(.+)_geo_k(\d+)$")


def _best_geodesic_nrf(result: FamilyBenchmarkResult) -> tuple[float, str] | None:
    """Return (nrf, key) for the geodesic K with the lowest nrf, or None."""
    best: tuple[float, str] | None = None
    for key, val in result.nrf.items():
        if _GEO_KEY_RE.match(key):
            if best is None or val < best[0]:
                best = (val, key)
    return best


def _baseline_nrf_key(result: FamilyBenchmarkResult) -> str | None:
    """Return the first non-geodesic nrf key (e.g. 'angular_nj')."""
    for key in result.nrf:
        if not _GEO_KEY_RE.match(key):
            return key
    return None


def _identity_bin(mean_id: float) -> str:
    """Bin mean pairwise identity into labelled ranges."""
    if mean_id > 0.60:
        return ">60%"
    elif mean_id > 0.40:
        return "40-60%"
    elif mean_id > 0.20:
        return "20-40%"
    else:
        return "<20%"


def _apply_style() -> None:
    """Set a consistent visual style."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)


# ---------------------------------------------------------------------------
# Public plotting functions
# ---------------------------------------------------------------------------


def plot_geodesic_vs_cosine_rf(results: BenchmarkSuite, out_path: str) -> None:
    """Histogram + violin of nrf_baseline - nrf_geodesic (positive = geodesic wins)."""
    _apply_style()

    deltas: list[float] = []
    for r in results.results:
        baseline_key = _baseline_nrf_key(r)
        best_geo = _best_geodesic_nrf(r)
        if baseline_key is None or best_geo is None:
            continue
        # positive means geodesic is better (lower nrf)
        deltas.append(r.nrf[baseline_key] - best_geo[0])

    if not deltas:
        return

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # Histogram
    ax = axes[0]
    ax.hist(deltas, bins=30, edgecolor="black", alpha=0.7, color="steelblue")
    ax.axvline(0, color="red", linestyle="--", linewidth=1)
    ax.set_xlabel("nRF(baseline) - nRF(geodesic)")
    ax.set_ylabel("Count")
    ax.set_title("Histogram of nRF difference")

    # Violin
    ax = axes[1]
    sns.violinplot(y=deltas, ax=ax, inner="box", color="steelblue")
    ax.axhline(0, color="red", linestyle="--", linewidth=1)
    ax.set_ylabel("nRF(baseline) - nRF(geodesic)")
    ax.set_title("Violin of nRF difference")

    fig.suptitle("Geodesic vs Baseline nRF  (positive = geodesic wins)", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_identity_stratified(results: BenchmarkSuite, out_path: str) -> None:
    """Box/violin plots of RF difference stratified by mean pairwise identity."""
    _apply_style()

    records: list[dict[str, float | str]] = []
    for r in results.results:
        baseline_key = _baseline_nrf_key(r)
        best_geo = _best_geodesic_nrf(r)
        if baseline_key is None or best_geo is None:
            continue
        delta = r.nrf[baseline_key] - best_geo[0]
        records.append({
            "bin": _identity_bin(r.mean_pairwise_identity),
            "delta_nrf": delta,
        })

    if not records:
        return

    import pandas as pd

    df = pd.DataFrame(records)
    bin_order = [">60%", "40-60%", "20-40%", "<20%"]

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.violinplot(
        data=df,
        x="bin",
        y="delta_nrf",
        hue="bin",
        order=bin_order,
        hue_order=bin_order,
        inner="box",
        palette="coolwarm",
        legend=False,
        ax=ax,
    )
    ax.axhline(0, color="red", linestyle="--", linewidth=1)
    ax.set_xlabel("Mean pairwise identity bin")
    ax.set_ylabel("nRF(baseline) - nRF(geodesic)")
    ax.set_title("Geodesic advantage stratified by sequence identity")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_divergence_vs_advantage(results: BenchmarkSuite, out_path: str) -> None:
    """Scatter: mean_pairwise_identity (x) vs nrf_geodesic - nrf_cosine (y).

    Note: y-axis is nrf_baseline - nrf_geodesic so positive = geodesic wins,
    matching the convention of the other plots.
    """
    _apply_style()

    xs: list[float] = []
    ys: list[float] = []
    for r in results.results:
        baseline_key = _baseline_nrf_key(r)
        best_geo = _best_geodesic_nrf(r)
        if baseline_key is None or best_geo is None:
            continue
        xs.append(r.mean_pairwise_identity)
        ys.append(r.nrf[baseline_key] - best_geo[0])

    if not xs:
        return

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(xs, ys, alpha=0.6, s=30, edgecolors="black", linewidths=0.3)
    ax.axhline(0, color="red", linestyle="--", linewidth=1)
    ax.set_xlabel("Mean pairwise identity")
    ax.set_ylabel("nRF(baseline) - nRF(geodesic)")
    ax.set_title("Divergence vs geodesic advantage")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_k_sensitivity(
    results: BenchmarkSuite, out_path: str, n_sample: int = 20
) -> None:
    """Line plot: K value (x) vs nrf for a sample of families."""
    _apply_style()

    # Gather per-family K -> nrf mappings
    family_curves: list[tuple[str, dict[int, float]]] = []
    for r in results.results:
        k_nrf: dict[int, float] = {}
        for key, val in r.nrf.items():
            m = _GEO_KEY_RE.match(key)
            if m:
                k_val = int(m.group(2))
                k_nrf[k_val] = val
        if k_nrf:
            family_curves.append((r.family_id, k_nrf))

    if not family_curves:
        return

    # Subsample if needed
    rng = np.random.default_rng(42)
    if len(family_curves) > n_sample:
        indices = rng.choice(len(family_curves), size=n_sample, replace=False)
        family_curves = [family_curves[i] for i in sorted(indices)]

    fig, ax = plt.subplots(figsize=(8, 5))
    for fam_id, k_nrf in family_curves:
        ks = sorted(k_nrf.keys())
        vals = [k_nrf[k] for k in ks]
        ax.plot(ks, vals, marker="o", markersize=4, alpha=0.6, label=fam_id)

    ax.set_xlabel("K (number of neighbours)")
    ax.set_ylabel("nRF")
    ax.set_title("K sensitivity: nRF vs K")
    # Show legend only if manageable
    if len(family_curves) <= 10:
        ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_n_seqs_vs_optimal_k(results: BenchmarkSuite, out_path: str) -> None:
    """Scatter: n_seqs (x) vs min_connected_k (y)."""
    _apply_style()

    xs: list[int] = []
    ys: list[int] = []
    for r in results.results:
        xs.append(r.n_seqs)
        ys.append(r.min_connected_k)

    if not xs:
        return

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(xs, ys, alpha=0.6, s=30, edgecolors="black", linewidths=0.3)
    ax.set_xlabel("Number of sequences")
    ax.set_ylabel("Minimum connected K")
    ax.set_title("Sequence count vs minimum connected K")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_mantel_comparison(results: BenchmarkSuite, out_path: str) -> None:
    """Scatter: Mantel-Pearson for baseline (x) vs best geodesic (y).

    Points above the diagonal indicate geodesic outperforms baseline.
    """
    _apply_style()

    xs: list[float] = []
    ys: list[float] = []
    for r in results.results:
        baseline_key = _baseline_nrf_key(r)
        if baseline_key is None or baseline_key not in r.mantel_pearson:
            continue

        # Find best geodesic key by lowest nrf (same K choice as other plots)
        best_geo = _best_geodesic_nrf(r)
        if best_geo is None:
            continue
        geo_key = best_geo[1]
        if geo_key not in r.mantel_pearson:
            continue

        xs.append(r.mantel_pearson[baseline_key])
        ys.append(r.mantel_pearson[geo_key])

    if not xs:
        return

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(xs, ys, alpha=0.6, s=30, edgecolors="black", linewidths=0.3)

    # Diagonal reference
    lo = min(min(xs), min(ys))
    hi = max(max(xs), max(ys))
    margin = (hi - lo) * 0.05 or 0.05
    ax.plot([lo - margin, hi + margin], [lo - margin, hi + margin],
            color="red", linestyle="--", linewidth=1)

    ax.set_xlabel("Mantel-Pearson (baseline)")
    ax.set_ylabel("Mantel-Pearson (geodesic)")
    ax.set_title("Mantel correlation: baseline vs geodesic")
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
