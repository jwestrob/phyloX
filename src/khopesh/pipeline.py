"""ML-first tree inference pipeline for Khopesh.

Architecture: distance methods (cosine NJ, geodesic NJ, NW NJ) are
*initialization strategies* for the ML optimizer's starting tree, not
final outputs. Think IQ-TREE: BIONJ gives a starting topology, then
ML under GTR+Γ does the real work.

Pipeline:
    per-residue embeddings
        ├──→ pairwise distances → NJ starting tree (init only)
        └──→ NW alignment → aligned columns → OU likelihood → NNI/SPR → final ML tree
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .distance import neighbor_joining, repair_infinite_distances
from .embeddings import angular_distance_matrix, cosine_distance_matrix, euclidean_distance_matrix
from .geodesic import geodesic_distances
from .tree import PhyloTree


@dataclass(frozen=True)
class KhopeshConfig:
    """Configuration for tree inference.

    The ``init_method`` controls how the NJ starting tree is built.
    Unless ``distance_only=True``, the starting tree is then refined
    via OU maximum-likelihood optimization (NNI/SPR hillclimb).
    """

    # --- Initialization method (feeds NJ starting tree) ---
    init_method: str = "angular"  # cosine | angular | euclidean | geodesic | nw
    distance_metric: str = "angular"  # base metric for geodesic init
    geodesic_k: int | None = None
    geodesic_symmetrize: str = "union"
    nw_gap_open: float = -50.0
    nw_gap_extend: float = -25.0

    # --- Skip ML, return NJ tree directly ---
    distance_only: bool = False

    # --- ML optimization ---
    rate_model_path: str | None = None
    ml_block_size: int = 64
    ml_n_starts: int = 4
    ml_nni_rounds: int = 8
    ml_bc_rounds: int = 3
    ml_use_spr: bool = True
    ml_robust: bool = False
    ml_robust_rounds: int = 2

    # --- Dimensionality reduction for ML ---
    ml_embed_dim: int = 32  # PCA per-residue embeddings to this dim before NW+OU

    # --- GPU ---
    use_gpu: bool = False
    gpu_device: str = "auto"
    gpu_dtype: str = "float32"


@dataclass(frozen=True)
class KhopeshResult:
    """Result bundle from :func:`infer_tree`."""

    tree: PhyloTree
    method: str  # e.g. "ml_init_angular", "angular" (distance_only), "ml_init_nw"
    distance_matrix: np.ndarray | None
    log_likelihood: float | None
    init_tree: PhyloTree | None = None  # the NJ starting tree before ML refinement


_DISTANCE_FUNCS: dict[str, callable] = {
    "cosine": cosine_distance_matrix,
    "angular": angular_distance_matrix,
    "euclidean": euclidean_distance_matrix,
}


def _build_init_tree(
    pooled_embeddings: np.ndarray | None,
    per_residue_embeddings: list[np.ndarray] | None,
    labels: list[str] | None,
    config: KhopeshConfig,
) -> tuple[PhyloTree, np.ndarray | None, str]:
    """Build the NJ starting tree from the chosen init method.

    Returns (tree, distance_matrix_or_None, method_name).
    """
    init = config.init_method

    if init == "nw":
        if per_residue_embeddings is None:
            raise ValueError("per_residue_embeddings required for init_method='nw'")
        from .embedding_align import pairwise_nw_distances
        dist_mat = pairwise_nw_distances(
            per_residue_embeddings,
            gap_open=config.nw_gap_open,
            gap_extend=config.nw_gap_extend,
        )
        dist_mat = repair_infinite_distances(dist_mat)
        nj = neighbor_joining(dist_mat, labels=labels)
        return nj.tree, dist_mat, "nw"

    if init == "geodesic":
        if pooled_embeddings is None:
            raise ValueError("pooled_embeddings required for init_method='geodesic'")
        base_func = _DISTANCE_FUNCS.get(config.distance_metric)
        if base_func is None:
            raise ValueError(f"Unknown distance_metric: {config.distance_metric}")
        base_dm = base_func(pooled_embeddings)
        geo = geodesic_distances(base_dm, k=config.geodesic_k, symmetrize=config.geodesic_symmetrize)
        geo_dm = repair_infinite_distances(geo.geodesic_distances.copy())
        nj = neighbor_joining(geo_dm, labels=labels)
        return nj.tree, geo_dm, f"geodesic_k{geo.k}_{config.distance_metric}"

    # Plain distance init (cosine, angular, euclidean)
    if pooled_embeddings is None:
        raise ValueError(f"pooled_embeddings required for init_method='{init}'")
    func = _DISTANCE_FUNCS.get(init)
    if func is None:
        raise ValueError(f"Unknown init_method: {init}. Supported: {sorted(_DISTANCE_FUNCS)} + geodesic, nw")
    dist_mat = func(pooled_embeddings)
    dist_mat = repair_infinite_distances(dist_mat)
    nj = neighbor_joining(dist_mat, labels=labels)
    return nj.tree, dist_mat, init


def _run_ml_refinement(
    init_tree: PhyloTree,
    per_residue_embeddings: list[np.ndarray],
    config: KhopeshConfig,
) -> tuple[PhyloTree, float]:
    """Run OU ML optimization starting from init_tree.

    Returns (refined_tree, log_likelihood).
    """
    from .columns import extract_aligned_columns, columns_to_ou_input
    from .optimize import alternating_refinement, OUModelParameters, score_ou_model
    from .search import nni_hillclimb, spr_escape_move, stochastic_perturbation

    # 1. Build aligned columns from NW star-alignment
    columns = extract_aligned_columns(per_residue_embeddings)
    embeddings, mask, dim_to_partition = columns_to_ou_input(columns, block_size=config.ml_block_size)

    n_partitions = int(dim_to_partition.max()) + 1 if dim_to_partition.size > 0 else 1

    # 2. Load or initialize rate parameters
    if config.rate_model_path is not None:
        from .rate_estimation import EmbeddingRateModel
        rate_model = EmbeddingRateModel.load(config.rate_model_path)
        alpha = rate_model.alpha_by_block[:n_partitions]
        sigma2 = rate_model.sigma2_by_block[:n_partitions]
    else:
        alpha = np.ones(n_partitions, dtype=np.float64)
        sigma2 = np.full(n_partitions, 0.1, dtype=np.float64)

    params = OUModelParameters(
        alpha_by_partition=alpha,
        sigma2_by_partition=sigma2,
    )

    # 3. Build GPU-accelerated score function if available
    use_gpu = config.use_gpu
    gpu_score_fn = None
    try:
        from .gpu import build_torch_score_bundle, resolve_torch_device, torch_available
        if torch_available() and (use_gpu or True):  # Always use GPU if torch available
            device = resolve_torch_device(config.gpu_device)
            bundle = build_torch_score_bundle(
                embeddings, mask, dim_to_partition, params,
                device=device, dtype=config.gpu_dtype,
            )
            gpu_score_fn = bundle.score_fn
    except Exception:
        pass

    # 4. Alternating refinement: optimize branch lengths + partition params
    ref_result = alternating_refinement(
        tree=init_tree,
        embeddings=embeddings,
        mask=mask,
        dim_to_partition=dim_to_partition,
        params=params,
        rounds=config.ml_bc_rounds,
    )

    best_tree = ref_result.tree
    best_ll = ref_result.log_likelihood
    best_params = ref_result.params

    # 5. NNI topology search with GPU-accelerated scoring + SPR escape
    def score_fn(tree: PhyloTree) -> float:
        if gpu_score_fn is not None:
            return gpu_score_fn(tree)
        return score_ou_model(tree, embeddings, mask, dim_to_partition, best_params)

    for _ in range(config.ml_nni_rounds):
        search_result = nni_hillclimb(
            tree=best_tree,
            score_fn=score_fn,
        )
        nni_improved = search_result.log_likelihood > best_ll + 1e-6

        if nni_improved:
            best_tree = search_result.tree
            best_ll = search_result.log_likelihood
        elif config.ml_use_spr:
            # NNI stalled -- try an SPR escape move before giving up
            spr_tree, spr_score = spr_escape_move(
                best_tree, score_fn, current_score=best_ll,
            )
            if spr_score > best_ll + 1e-6:
                best_tree = spr_tree
                best_ll = spr_score
            else:
                # Neither NNI nor SPR improved; stop search
                break
        else:
            break

        # Re-optimize params on new topology
        ref_result = alternating_refinement(
            tree=best_tree,
            embeddings=embeddings,
            mask=mask,
            dim_to_partition=dim_to_partition,
            params=best_params,
            rounds=config.ml_bc_rounds,
        )
        best_tree = ref_result.tree
        best_ll = ref_result.log_likelihood
        best_params = ref_result.params

        # Rebuild GPU bundle with new params
        if gpu_score_fn is not None:
            try:
                bundle = build_torch_score_bundle(
                    embeddings, mask, dim_to_partition, best_params,
                    device=device, dtype=config.gpu_dtype,
                )
                gpu_score_fn = bundle.score_fn
            except Exception:
                pass

    # 6. Stochastic perturbation as a final escape attempt
    if config.ml_use_spr:
        perturb_result = stochastic_perturbation(
            best_tree,
            score_fn,
            perturbation_fraction=0.2,
            n_perturbations=5,
            nni_rounds_after=5,
        )
        if perturb_result.log_likelihood > best_ll + 1e-6:
            best_tree = perturb_result.tree
            best_ll = perturb_result.log_likelihood

    return best_tree, best_ll


def infer_tree(
    pooled_embeddings: np.ndarray | None = None,
    per_residue_embeddings: list[np.ndarray] | None = None,
    labels: list[str] | None = None,
    config: KhopeshConfig | None = None,
    seed: int = 0,
) -> KhopeshResult:
    """Main entry point for Khopesh tree inference.

    Default pipeline (ML-first):
        1. Build NJ starting tree using ``config.init_method``
        2. NW star-align per-residue embeddings → aligned columns
        3. OU likelihood optimization (branch lengths + partition params)
        4. NNI/SPR topology search
        5. Return ML-refined tree

    If ``config.distance_only=True``, skip steps 2-4 and return the NJ tree.

    Parameters
    ----------
    pooled_embeddings : (N, D) array, optional
        Required for cosine/angular/euclidean/geodesic init methods.
    per_residue_embeddings : list of (L_i, D) arrays, optional
        Required for NW init and for ML refinement.
    labels : list of str, optional
    config : KhopeshConfig, optional
    seed : int
    """
    if config is None:
        config = KhopeshConfig()

    # Step 1: Build NJ starting tree
    init_tree, dist_mat, init_name = _build_init_tree(
        pooled_embeddings, per_residue_embeddings, labels, config,
    )

    # Distance-only mode: return NJ tree directly
    if config.distance_only:
        return KhopeshResult(
            tree=init_tree,
            method=init_name,
            distance_matrix=dist_mat,
            log_likelihood=None,
            init_tree=None,
        )

    # Step 2-4: ML refinement
    if per_residue_embeddings is None:
        raise ValueError(
            "per_residue_embeddings required for ML refinement. "
            "Use distance_only=True to skip ML and return the NJ tree."
        )

    ml_tree, ll = _run_ml_refinement(init_tree, per_residue_embeddings, config)

    return KhopeshResult(
        tree=ml_tree,
        method=f"ml_init_{init_name}",
        distance_matrix=dist_mat,
        log_likelihood=ll,
        init_tree=init_tree,
    )
