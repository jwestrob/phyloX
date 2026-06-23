from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from khopesh.tree import PhyloTree
from khopesh.optimize import (
    OUModelParameters,
    optimize_branch_lengths_coordinate,
    alternating_refinement,
    score_ou_model,
)
from khopesh.simulate import simulate_ou_embeddings, simulate_random_binary_tree


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _setup_optimization_problem(
    n_taxa: int = 6,
    n_dims: int = 15,
    true_alpha: float = 2.0,
    true_sigma2: float = 0.1,
    seed: int = 42,
):
    """Create a tree, simulate data, and return components for optimization."""
    tree = simulate_random_binary_tree(n_taxa=n_taxa, seed=seed)
    dim_to_partition = np.zeros(n_dims, dtype=np.int64)
    alpha_arr = np.array([true_alpha])
    sigma2_arr = np.array([true_sigma2])

    embeddings, mask = simulate_ou_embeddings(
        tree=tree,
        dim_to_partition=dim_to_partition,
        alpha_by_partition=alpha_arr,
        sigma2_by_partition=sigma2_arr,
        seed=seed + 1,
    )

    params = OUModelParameters(
        alpha_by_partition=alpha_arr,
        sigma2_by_partition=sigma2_arr,
    )

    return tree, embeddings, mask, dim_to_partition, params


# ---------------------------------------------------------------------------
# Branch length optimization improves LL
# ---------------------------------------------------------------------------

class TestBranchLengthOptimization:

    def test_optimization_improves_or_maintains_ll(self):
        """
        Starting from a perturbed tree (wrong branch lengths),
        branch-length optimization should improve the log-likelihood.
        """
        tree, embeddings, mask, dim_to_partition, params = _setup_optimization_problem()

        # Perturb branch lengths to be uniformly 0.5
        perturbed_edges = [(u, v, 0.5) for u, v, _ in tree.edges]
        perturbed_tree = PhyloTree(
            num_nodes=tree.num_nodes,
            edges=perturbed_edges,
            leaf_count=tree.leaf_count,
        )

        ll_before = score_ou_model(
            perturbed_tree, embeddings, mask, dim_to_partition, params
        )

        optimized_tree, ll_after = optimize_branch_lengths_coordinate(
            tree=perturbed_tree,
            embeddings=embeddings,
            mask=mask,
            dim_to_partition=dim_to_partition,
            params=params,
            rounds=2,
        )

        assert ll_after >= ll_before - 1e-10, (
            f"Branch length optimization should not decrease LL: "
            f"before={ll_before:.4f}, after={ll_after:.4f}"
        )


# ---------------------------------------------------------------------------
# Alternating refinement monotonically increases LL
# ---------------------------------------------------------------------------

class TestAlternatingRefinement:

    def test_monotonic_ll_increase(self):
        """
        Each step of alternating refinement should yield a non-decreasing
        log-likelihood.
        """
        tree, embeddings, mask, dim_to_partition, params = _setup_optimization_problem(
            n_taxa=6, n_dims=10, seed=77,
        )

        result = alternating_refinement(
            tree=tree,
            embeddings=embeddings,
            mask=mask,
            dim_to_partition=dim_to_partition,
            params=params,
            rounds=3,
        )

        lls = [rec.log_likelihood for rec in result.history]
        # Each LL should be >= the previous one (monotonic non-decrease)
        for i in range(1, len(lls)):
            assert lls[i] >= lls[i - 1] - 1e-8, (
                f"LL decreased at step {i}: {lls[i - 1]:.6f} -> {lls[i]:.6f}"
            )

    def test_refinement_result_fields(self):
        tree, embeddings, mask, dim_to_partition, params = _setup_optimization_problem(
            n_taxa=5, n_dims=8, seed=88,
        )

        result = alternating_refinement(
            tree=tree,
            embeddings=embeddings,
            mask=mask,
            dim_to_partition=dim_to_partition,
            params=params,
            rounds=1,
        )

        assert result.tree is not None
        assert result.params is not None
        assert np.isfinite(result.log_likelihood)
        assert len(result.history) >= 1
        # history[0] should be the init step
        assert result.history[0].step == "init"

    def test_refinement_improves_over_init(self):
        tree, embeddings, mask, dim_to_partition, params = _setup_optimization_problem(
            n_taxa=7, n_dims=12, seed=99,
        )

        result = alternating_refinement(
            tree=tree,
            embeddings=embeddings,
            mask=mask,
            dim_to_partition=dim_to_partition,
            params=params,
            rounds=2,
        )

        init_ll = result.history[0].log_likelihood
        final_ll = result.log_likelihood
        assert final_ll >= init_ll - 1e-8, (
            f"Final LL ({final_ll:.4f}) should be >= init LL ({init_ll:.4f})"
        )
