"""Benchmarking harness for Khopesh tree-inference methods.

Compares distance-based NJ, geodesic NJ, and NW-alignment NJ trees
against a reference tree using RF distance, Mantel correlations, and
quartet agreement.
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .distance import neighbor_joining, repair_infinite_distances
from .embedding_align import pairwise_nw_distances
from .embeddings import angular_distance_matrix, cosine_distance_matrix, euclidean_distance_matrix
from .geodesic import find_min_connected_k, geodesic_distances
from .mantel import mantel_test
from .metrics import rf_distance, sampled_quartet_agreement
from .tree import PhyloTree, pairwise_leaf_distances


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FamilyBenchmarkResult:
    """Metrics for a single protein family across all tested methods."""

    family_id: str
    n_seqs: int
    embed_dim: int
    mean_pairwise_identity: float | None
    min_pairwise_identity: float | None
    max_pairwise_identity: float | None
    tree_diameter: float
    min_connected_k: int | None
    nrf: dict[str, float]
    wrf: dict[str, float]
    mantel_pearson: dict[str, float]
    mantel_spearman: dict[str, float]
    quartet_agreement: dict[str, float]


@dataclass(frozen=True)
class BenchmarkSuite:
    """Collection of :class:`FamilyBenchmarkResult` with helpers."""

    results: list[FamilyBenchmarkResult]

    def to_dataframe(self) -> "pd.DataFrame":  # noqa: F821
        """Flatten results into a :class:`pandas.DataFrame`."""
        import pandas as pd

        rows: list[dict[str, Any]] = []
        for r in self.results:
            base = {
                "family_id": r.family_id,
                "n_seqs": r.n_seqs,
                "embed_dim": r.embed_dim,
                "mean_pairwise_identity": r.mean_pairwise_identity,
                "min_pairwise_identity": r.min_pairwise_identity,
                "max_pairwise_identity": r.max_pairwise_identity,
                "tree_diameter": r.tree_diameter,
                "min_connected_k": r.min_connected_k,
            }
            # One row per method
            all_methods = sorted(
                set(r.nrf) | set(r.wrf) | set(r.mantel_pearson)
                | set(r.mantel_spearman) | set(r.quartet_agreement)
            )
            for method in all_methods:
                row = dict(base)
                row["method"] = method
                row["nrf"] = r.nrf.get(method, np.nan)
                row["wrf"] = r.wrf.get(method, np.nan)
                row["mantel_pearson"] = r.mantel_pearson.get(method, np.nan)
                row["mantel_spearman"] = r.mantel_spearman.get(method, np.nan)
                row["quartet_agreement"] = r.quartet_agreement.get(method, np.nan)
                rows.append(row)
        return pd.DataFrame(rows)

    def summary(self) -> dict[str, Any]:
        """Aggregate summary across all families."""
        if not self.results:
            return {}
        import pandas as pd

        df = self.to_dataframe()
        out: dict[str, Any] = {"n_families": len(self.results)}
        for metric in ("nrf", "wrf", "mantel_pearson", "mantel_spearman", "quartet_agreement"):
            grouped = df.groupby("method")[metric]
            out[metric] = {
                method: {
                    "mean": float(vals.mean()),
                    "std": float(vals.std()),
                    "median": float(vals.median()),
                }
                for method, vals in grouped
            }
        return out

    def save(self, output_dir: str) -> None:
        """Write per-family JSON, summary JSON, and CSV to *output_dir*."""
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        # Per-family results
        for r in self.results:
            fpath = out_path / f"{r.family_id}.json"
            fpath.write_text(json.dumps(asdict(r), indent=2, default=_json_default))

        # Summary
        summary_path = out_path / "summary.json"
        summary_path.write_text(json.dumps(self.summary(), indent=2, default=_json_default))

        # CSV
        try:
            df = self.to_dataframe()
            df.to_csv(out_path / "results.csv", index=False)
        except ImportError:
            pass  # pandas not available


def _json_default(obj: Any) -> Any:
    """JSON serializer fallback for numpy types."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _evaluate_distance_matrix(
    dist_mat: np.ndarray,
    reference_tree: PhyloTree,
    labels: list[str] | None,
    n_quartet_samples: int,
) -> dict[str, float]:
    """Build NJ tree from *dist_mat* and compute metrics vs *reference_tree*.

    Returns dict with keys: nrf, wrf, mantel_pearson, mantel_spearman, quartet.
    """
    dist_mat_clean = repair_infinite_distances(dist_mat)
    nj_result = neighbor_joining(dist_mat_clean, labels=labels)
    inferred = nj_result.tree

    nrf = rf_distance(reference_tree, inferred, normalize=True)
    wrf = rf_distance(reference_tree, inferred, normalize=False)

    ref_pld = pairwise_leaf_distances(reference_tree)
    mantel_p, _ = mantel_test(ref_pld, dist_mat_clean, method="pearson")
    mantel_s, _ = mantel_test(ref_pld, dist_mat_clean, method="spearman")

    qa = sampled_quartet_agreement(
        reference_tree, inferred, n_samples=n_quartet_samples
    )

    return {
        "nrf": nrf,
        "wrf": wrf,
        "mantel_pearson": mantel_p,
        "mantel_spearman": mantel_s,
        "quartet": qa,
    }


_DISTANCE_FUNCS: dict[str, callable] = {
    "cosine": cosine_distance_matrix,
    "angular": angular_distance_matrix,
    "euclidean": euclidean_distance_matrix,
}


# ---------------------------------------------------------------------------
# Single-family benchmark
# ---------------------------------------------------------------------------

def run_family_benchmark(
    embeddings: np.ndarray,
    reference_tree: PhyloTree,
    labels: list[str] | None = None,
    alignment_distances: np.ndarray | None = None,
    alignment_ml_tree: PhyloTree | None = None,
    per_residue_embeddings: list[np.ndarray] | None = None,
    precomputed_distances: dict[str, np.ndarray] | None = None,
    family_id: str = "unknown",
    mean_pairwise_identity: float | None = None,
    min_pairwise_identity: float | None = None,
    max_pairwise_identity: float | None = None,
    k_values: list[int] | None = None,
    distance_metrics: list[str] | None = None,
    nw_gap_params: list[tuple[float, float]] | None = None,
    run_geodesic: bool = True,
    run_nw: bool = True,
    n_quartet_samples: int = 10_000,
    symmetrize: str = "union",
) -> FamilyBenchmarkResult:
    """Run the full benchmark suite for one protein family.

    Parameters
    ----------
    embeddings : (N, D) array
        Pooled per-sequence embeddings.
    reference_tree : PhyloTree
        Gold-standard reference tree.
    labels : list[str], optional
        Taxon labels (length N).
    alignment_distances : (N, N) array, optional
        Pre-computed alignment-based distance matrix (e.g. from MAFFT).
    per_residue_embeddings : list of (L_i, D) arrays, optional
        Required when *run_nw* is True.
    precomputed_distances : dict mapping name -> (N,N) array, optional
        Additional precomputed distance matrices (e.g. SWD).
    family_id : str
        Identifier for this family.
    mean_pairwise_identity, min_pairwise_identity, max_pairwise_identity : float, optional
        Sequence identity statistics.
    k_values : list[int], optional
        K values to sweep for geodesic mode.  Defaults to a range around
        min-connected-K.
    distance_metrics : list[str], optional
        Distance metrics to evaluate.  Defaults to ``["cosine", "angular", "euclidean"]``.
    nw_gap_params : list of (gap_open, gap_extend) tuples, optional
        Gap parameter combinations for NW sweep.
    run_geodesic : bool
        Whether to run geodesic-NJ benchmarks.
    run_nw : bool
        Whether to run NW-alignment benchmarks.
    n_quartet_samples : int
        Number of quartets to sample for agreement.
    symmetrize : str
        KNN graph symmetrization strategy (``"union"`` or ``"mutual"``).

    Returns
    -------
    FamilyBenchmarkResult
    """
    n_seqs, embed_dim = embeddings.shape

    if distance_metrics is None:
        distance_metrics = ["cosine", "angular", "euclidean"]

    nrf: dict[str, float] = {}
    wrf: dict[str, float] = {}
    mantel_pearson: dict[str, float] = {}
    mantel_spearman: dict[str, float] = {}
    quartet_agreement: dict[str, float] = {}

    # --- Reference tree diameter ---
    ref_pld = pairwise_leaf_distances(reference_tree)
    tree_diameter = float(np.max(ref_pld))

    # --- Distance-based NJ for each metric ---
    dist_matrices: dict[str, np.ndarray] = {}
    for metric in distance_metrics:
        func = _DISTANCE_FUNCS.get(metric)
        if func is None:
            continue
        dm = func(embeddings)
        dist_matrices[metric] = dm
        scores = _evaluate_distance_matrix(dm, reference_tree, labels, n_quartet_samples)
        nrf[metric] = scores["nrf"]
        wrf[metric] = scores["wrf"]
        mantel_pearson[metric] = scores["mantel_pearson"]
        mantel_spearman[metric] = scores["mantel_spearman"]
        quartet_agreement[metric] = scores["quartet"]

    # --- Precomputed distance matrices (e.g. SWD) ---
    if precomputed_distances:
        for name, dm in precomputed_distances.items():
            scores = _evaluate_distance_matrix(dm, reference_tree, labels, n_quartet_samples)
            nrf[name] = scores["nrf"]
            wrf[name] = scores["wrf"]
            mantel_pearson[name] = scores["mantel_pearson"]
            mantel_spearman[name] = scores["mantel_spearman"]
            quartet_agreement[name] = scores["quartet"]

    # --- Alignment-based distances ---
    if alignment_distances is not None:
        scores = _evaluate_distance_matrix(
            alignment_distances, reference_tree, labels, n_quartet_samples
        )
        nrf["alignment_nj"] = scores["nrf"]
        wrf["alignment_nj"] = scores["wrf"]
        mantel_pearson["alignment_nj"] = scores["mantel_pearson"]
        mantel_spearman["alignment_nj"] = scores["mantel_spearman"]
        quartet_agreement["alignment_nj"] = scores["quartet"]

    # --- Alignment ML tree (IQ-TREE / FastTree reference) ---
    if alignment_ml_tree is not None:
        _nrf = rf_distance(reference_tree, alignment_ml_tree, normalize=True)
        _wrf = rf_distance(reference_tree, alignment_ml_tree, normalize=False)
        _qa = sampled_quartet_agreement(reference_tree, alignment_ml_tree, n_samples=n_quartet_samples)
        nrf["alignment_ml"] = _nrf
        wrf["alignment_ml"] = _wrf
        quartet_agreement["alignment_ml"] = _qa
        # Mantel not applicable for a tree (no distance matrix), use patristic
        ref_pld2 = pairwise_leaf_distances(reference_tree)
        aml_pld = pairwise_leaf_distances(alignment_ml_tree)
        _mp, _ = mantel_test(ref_pld2, aml_pld, method="pearson")
        _ms, _ = mantel_test(ref_pld2, aml_pld, method="spearman")
        mantel_pearson["alignment_ml"] = _mp
        mantel_spearman["alignment_ml"] = _ms

    # --- Geodesic NJ ---
    min_connected_k: int | None = None
    if run_geodesic and n_seqs >= 4:
        # Use angular distance matrix for geodesic by default
        base_metric = "angular" if "angular" in dist_matrices else distance_metrics[0]
        base_dm = dist_matrices.get(base_metric)
        if base_dm is None:
            func = _DISTANCE_FUNCS.get(base_metric)
            if func is not None:
                base_dm = func(embeddings)

        if base_dm is not None:
            min_connected_k = find_min_connected_k(
                base_dm, symmetrize=symmetrize
            )

            if k_values is None:
                # Sweep: min_connected_k and a few values around it
                k_set = sorted({
                    max(1, min_connected_k - 2),
                    max(1, min_connected_k - 1),
                    min_connected_k,
                    min(n_seqs - 1, min_connected_k + 1),
                    min(n_seqs - 1, min_connected_k + 2),
                    min(n_seqs - 1, min_connected_k + 5),
                })
            else:
                k_set = sorted(k_values)

            for k in k_set:
                geo_result = geodesic_distances(base_dm, k=k, symmetrize=symmetrize)
                geo_dm = geo_result.geodesic_distances.copy()
                if not geo_result.is_connected:
                    geo_dm = repair_infinite_distances(geo_dm)
                method_key = f"geodesic_k{k}_{base_metric}"
                scores = _evaluate_distance_matrix(
                    geo_dm, reference_tree, labels, n_quartet_samples
                )
                nrf[method_key] = scores["nrf"]
                wrf[method_key] = scores["wrf"]
                mantel_pearson[method_key] = scores["mantel_pearson"]
                mantel_spearman[method_key] = scores["mantel_spearman"]
                quartet_agreement[method_key] = scores["quartet"]

    # --- NW alignment NJ ---
    if run_nw and per_residue_embeddings is not None:
        if nw_gap_params is None:
            nw_gap_params = [(-50.0, -25.0)]

        for gap_open, gap_extend in nw_gap_params:
            nw_dm = pairwise_nw_distances(
                per_residue_embeddings,
                gap_open=gap_open,
                gap_extend=gap_extend,
            )
            key = f"nw_go{gap_open}_ge{gap_extend}"
            scores = _evaluate_distance_matrix(
                nw_dm, reference_tree, labels, n_quartet_samples
            )
            nrf[key] = scores["nrf"]
            wrf[key] = scores["wrf"]
            mantel_pearson[key] = scores["mantel_pearson"]
            mantel_spearman[key] = scores["mantel_spearman"]
            quartet_agreement[key] = scores["quartet"]

    return FamilyBenchmarkResult(
        family_id=family_id,
        n_seqs=n_seqs,
        embed_dim=embed_dim,
        mean_pairwise_identity=mean_pairwise_identity,
        min_pairwise_identity=min_pairwise_identity,
        max_pairwise_identity=max_pairwise_identity,
        tree_diameter=tree_diameter,
        min_connected_k=min_connected_k,
        nrf=nrf,
        wrf=wrf,
        mantel_pearson=mantel_pearson,
        mantel_spearman=mantel_spearman,
        quartet_agreement=quartet_agreement,
    )


# ---------------------------------------------------------------------------
# Suite runner
# ---------------------------------------------------------------------------

def _run_family_wrapper(args: tuple) -> FamilyBenchmarkResult:
    """Picklable wrapper for :func:`run_family_benchmark` in multiprocessing."""
    family_dict, kwargs = args
    return run_family_benchmark(**family_dict, **kwargs)


def run_benchmark_suite(
    families: list[dict[str, Any]],
    n_workers: int = 1,
    **kwargs: Any,
) -> BenchmarkSuite:
    """Run benchmarks across multiple families.

    Parameters
    ----------
    families : list of dict
        Each dict must contain at least ``embeddings`` and ``reference_tree``
        keys (matching :func:`run_family_benchmark` parameter names).
    n_workers : int
        Number of parallel workers.  1 = serial.
    **kwargs
        Additional keyword arguments forwarded to every
        :func:`run_family_benchmark` call.

    Returns
    -------
    BenchmarkSuite
    """
    tasks = [(fam, kwargs) for fam in families]

    if n_workers <= 1:
        results = [_run_family_wrapper(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            results = list(pool.map(_run_family_wrapper, tasks))

    return BenchmarkSuite(results=results)
