"""Estimate per-block evolutionary rate parameters ("Embedding LG") from families.

Given a collection of protein families with known reference trees and aligned
embedding columns, estimate global (alpha, sigma2) per embedding-dimension
block by maximizing OU log-likelihood across all families jointly.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .optimize import OUModelParameters, optimize_partition_parameters, score_ou_model
from .tree import PhyloTree


@dataclass(frozen=True)
class EmbeddingRateModel:
    """Pre-estimated evolutionary rate parameters for pLM embedding dimensions."""

    alpha_by_block: np.ndarray  # (n_blocks,)
    sigma2_by_block: np.ndarray  # (n_blocks,)
    block_size: int
    embed_dim: int
    n_families_used: int
    model_name: str

    def save(self, path: str) -> None:
        """Persist the rate model to an ``.npz`` file."""
        np.savez(
            path,
            alpha_by_block=self.alpha_by_block,
            sigma2_by_block=self.sigma2_by_block,
            block_size=self.block_size,
            embed_dim=self.embed_dim,
            n_families_used=self.n_families_used,
            model_name=self.model_name,
        )

    @classmethod
    def load(cls, path: str) -> EmbeddingRateModel:
        """Load a rate model from an ``.npz`` file."""
        data = np.load(path, allow_pickle=True)
        return cls(
            alpha_by_block=data["alpha_by_block"],
            sigma2_by_block=data["sigma2_by_block"],
            block_size=int(data["block_size"]),
            embed_dim=int(data["embed_dim"]),
            n_families_used=int(data["n_families_used"]),
            model_name=str(data["model_name"]),
        )


def _sum_family_log_likelihoods(
    families: list[dict],
    alpha: np.ndarray,
    sigma2: np.ndarray,
) -> float:
    """Sum OU log-likelihood across all families for current parameters."""
    total = 0.0
    for fam in families:
        params = OUModelParameters(
            alpha_by_partition=alpha,
            sigma2_by_partition=sigma2,
        )
        ll = score_ou_model(
            tree=fam["reference_tree"],
            embeddings=fam["embeddings"],
            mask=fam["mask"],
            dim_to_partition=fam["dim_to_partition"],
            params=params,
        )
        total += ll
    return total


def estimate_rate_model(
    families: list[dict],
    block_size: int = 64,
    max_iterations: int = 50,
    convergence_tol: float = 1e-4,
    n_workers: int = 1,
    model_name: str = "embedding_lg",
) -> EmbeddingRateModel:
    """Estimate global (alpha, sigma2) per embedding dimension block.

    Each element of *families* must be a dict with keys:

    - ``"embeddings"``: ``np.ndarray`` of shape ``(n_taxa, d_total)``
    - ``"mask"``: ``np.ndarray`` of shape ``(n_taxa, d_total)`` bool
    - ``"dim_to_partition"``: ``np.ndarray`` of shape ``(d_total,)`` int64
    - ``"reference_tree"``: :class:`PhyloTree`

    The function uses :func:`optimize_partition_parameters` from
    ``khopesh.optimize`` to iteratively refine per-block (alpha, sigma2)
    across all families jointly until convergence.

    Args:
        families: list of family dicts (see above).
        block_size: number of dimensions per partition block.
        max_iterations: maximum EM-style outer iterations.
        convergence_tol: stop when relative log-likelihood change is below
            this threshold.
        n_workers: number of parallel workers (currently unused; reserved
            for future joblib parallelism).
        model_name: human-readable name stored in the output model.

    Returns:
        An :class:`EmbeddingRateModel` with the estimated parameters.
    """
    if not families:
        raise ValueError("families must not be empty")

    # Validate and determine number of blocks.
    d_total = families[0]["embeddings"].shape[1]
    for i, fam in enumerate(families):
        if fam["embeddings"].shape[1] != d_total:
            raise ValueError(
                f"family {i} has d_total={fam['embeddings'].shape[1]}, "
                f"expected {d_total}"
            )

    # Infer n_blocks from dim_to_partition of first family.
    n_blocks = int(families[0]["dim_to_partition"].max()) + 1 if d_total > 0 else 1

    # Determine embed_dim from block_size and d_total.
    embed_dim = d_total  # conservative default

    # Initialize parameters.
    alpha = np.full(n_blocks, 1.0, dtype=np.float64)
    sigma2 = np.full(n_blocks, 0.1, dtype=np.float64)

    prev_ll = _sum_family_log_likelihoods(families, alpha, sigma2)

    for iteration in range(max_iterations):
        # Optimize parameters across all families.
        # Strategy: for each family, run one round of coordinate-ascent
        # parameter optimization, then average the resulting per-block
        # parameters across families.  This is an approximate M-step that
        # pools information across families.

        alpha_accum = np.zeros(n_blocks, dtype=np.float64)
        sigma2_accum = np.zeros(n_blocks, dtype=np.float64)
        weight_accum = np.zeros(n_blocks, dtype=np.float64)

        for fam in families:
            params = OUModelParameters(
                alpha_by_partition=alpha.copy(),
                sigma2_by_partition=sigma2.copy(),
            )

            optimized_params, _ = optimize_partition_parameters(
                tree=fam["reference_tree"],
                embeddings=fam["embeddings"],
                mask=fam["mask"],
                dim_to_partition=fam["dim_to_partition"],
                params=params,
                optimize_alpha=True,
                optimize_sigma2=True,
                rounds=1,
            )

            # Weight each family by number of observed dimensions.
            n_obs = float(fam["mask"].sum())
            alpha_accum += optimized_params.alpha_by_partition * n_obs
            sigma2_accum += optimized_params.sigma2_by_partition * n_obs
            weight_accum += n_obs

        # Average across families (weighted by observed data).
        safe_weight = np.where(weight_accum > 0, weight_accum, 1.0)
        alpha = alpha_accum / safe_weight
        sigma2 = sigma2_accum / safe_weight

        # Enforce positivity bounds.
        alpha = np.clip(alpha, 1e-3, 20.0)
        sigma2 = np.clip(sigma2, 1e-6, 5.0)

        # Check convergence.
        cur_ll = _sum_family_log_likelihoods(families, alpha, sigma2)

        if prev_ll != 0.0:
            rel_change = abs(cur_ll - prev_ll) / (abs(prev_ll) + 1e-30)
        else:
            rel_change = abs(cur_ll - prev_ll)

        if rel_change < convergence_tol and iteration > 0:
            break

        prev_ll = cur_ll

    return EmbeddingRateModel(
        alpha_by_block=alpha,
        sigma2_by_block=sigma2,
        block_size=block_size,
        embed_dim=embed_dim,
        n_families_used=len(families),
        model_name=model_name,
    )
