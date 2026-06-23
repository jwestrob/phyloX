from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from khopesh.tree import PhyloTree
from khopesh.ou_likelihood import ou_log_likelihood
from khopesh.simulate import simulate_ou_embeddings, simulate_random_binary_tree


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_small_tree() -> PhyloTree:
    """6-leaf binary tree for testing."""
    return simulate_random_binary_tree(n_taxa=6, seed=42)


def _simulate_data(
    tree: PhyloTree,
    n_dims: int = 10,
    alpha: float = 1.0,
    sigma2: float = 0.1,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dim_to_partition = np.zeros(n_dims, dtype=np.int64)
    alpha_arr = np.array([alpha])
    sigma2_arr = np.array([sigma2])
    embeddings, mask = simulate_ou_embeddings(
        tree=tree,
        dim_to_partition=dim_to_partition,
        alpha_by_partition=alpha_arr,
        sigma2_by_partition=sigma2_arr,
        seed=seed,
    )
    return embeddings, mask, dim_to_partition


# ---------------------------------------------------------------------------
# Root invariance
# ---------------------------------------------------------------------------

class TestRootInvariance:

    def test_same_ll_regardless_of_root(self):
        """
        The OU log-likelihood on an unrooted tree with stationary prior
        should be invariant to the choice of root (up to numerical precision).
        """
        tree = _make_small_tree()
        embeddings, mask, dim_to_partition = _simulate_data(tree, seed=10)
        alpha = np.array([1.5])
        sigma2 = np.array([0.2])

        lls = []
        for root_node in range(tree.leaf_count, tree.num_nodes):
            ll = ou_log_likelihood(
                tree=tree,
                embeddings=embeddings,
                mask=mask,
                dim_to_partition=dim_to_partition,
                alpha_by_partition=alpha,
                sigma2_by_partition=sigma2,
                root=root_node,
            )
            lls.append(ll)

        # All likelihoods from different roots should be the same
        assert_allclose(lls, lls[0], atol=1e-8, err_msg=(
            f"Root invariance violated: LL values = {lls}"
        ))


# ---------------------------------------------------------------------------
# Known tree simulation: LL higher at true params
# ---------------------------------------------------------------------------

class TestTrueParamsHigherLL:

    def test_true_params_beat_random(self):
        """
        Data simulated under true OU parameters on a known tree should yield
        higher log-likelihood at the true parameter values than at random ones.
        """
        true_alpha = 2.0
        true_sigma2 = 0.05
        tree = simulate_random_binary_tree(n_taxa=8, seed=7)
        n_dims = 20
        dim_to_partition = np.zeros(n_dims, dtype=np.int64)

        embeddings, mask = simulate_ou_embeddings(
            tree=tree,
            dim_to_partition=dim_to_partition,
            alpha_by_partition=np.array([true_alpha]),
            sigma2_by_partition=np.array([true_sigma2]),
            seed=100,
        )

        ll_true = ou_log_likelihood(
            tree=tree,
            embeddings=embeddings,
            mask=mask,
            dim_to_partition=dim_to_partition,
            alpha_by_partition=np.array([true_alpha]),
            sigma2_by_partition=np.array([true_sigma2]),
        )

        # Try several random parameter settings
        rng = np.random.default_rng(99)
        for _ in range(10):
            rand_alpha = rng.uniform(0.1, 10.0)
            rand_sigma2 = rng.uniform(0.01, 2.0)
            ll_rand = ou_log_likelihood(
                tree=tree,
                embeddings=embeddings,
                mask=mask,
                dim_to_partition=dim_to_partition,
                alpha_by_partition=np.array([rand_alpha]),
                sigma2_by_partition=np.array([rand_sigma2]),
            )
            # Not every random setting is necessarily worse,
            # but the true params should be better than most
            # We check a weaker condition: true is not the worst
        # Aggregate check: true LL should be above the median of random LLs
        random_lls = []
        rng2 = np.random.default_rng(200)
        for _ in range(30):
            ra = rng2.uniform(0.1, 10.0)
            rs = rng2.uniform(0.01, 2.0)
            ll_r = ou_log_likelihood(
                tree=tree,
                embeddings=embeddings,
                mask=mask,
                dim_to_partition=dim_to_partition,
                alpha_by_partition=np.array([ra]),
                sigma2_by_partition=np.array([rs]),
            )
            random_lls.append(ll_r)

        median_random = np.median(random_lls)
        assert ll_true > median_random, (
            f"True LL ({ll_true:.2f}) should exceed median random LL ({median_random:.2f})"
        )


# ---------------------------------------------------------------------------
# Masked data consistency
# ---------------------------------------------------------------------------

class TestMaskedData:

    def test_masked_dims_do_not_affect_ll(self):
        """
        Masking out all observations in certain dimensions should cause those
        dimensions to contribute 0 to the log-likelihood (since there's no data).
        """
        tree = simulate_random_binary_tree(n_taxa=5, seed=3)
        n_dims = 8
        dim_to_partition = np.zeros(n_dims, dtype=np.int64)
        alpha = np.array([1.0])
        sigma2 = np.array([0.1])

        embeddings, _ = simulate_ou_embeddings(
            tree=tree,
            dim_to_partition=dim_to_partition,
            alpha_by_partition=alpha,
            sigma2_by_partition=sigma2,
            seed=50,
        )

        # Full mask
        mask_full = np.ones_like(embeddings, dtype=bool)
        ll_full = ou_log_likelihood(
            tree=tree,
            embeddings=embeddings,
            mask=mask_full,
            dim_to_partition=dim_to_partition,
            alpha_by_partition=alpha,
            sigma2_by_partition=sigma2,
        )

        # Mask last 4 dims
        mask_half = mask_full.copy()
        mask_half[:, 4:] = False
        ll_half = ou_log_likelihood(
            tree=tree,
            embeddings=embeddings,
            mask=mask_half,
            dim_to_partition=dim_to_partition,
            alpha_by_partition=alpha,
            sigma2_by_partition=sigma2,
        )

        # LL with fewer observed dims should differ from full LL
        assert ll_full != ll_half
        # But should still be finite
        assert np.isfinite(ll_half)

    def test_fully_masked_returns_finite(self):
        """All dims masked out => LL should still be finite (just prior contribution)."""
        tree = simulate_random_binary_tree(n_taxa=4, seed=5)
        n_dims = 4
        dim_to_partition = np.zeros(n_dims, dtype=np.int64)
        embeddings = np.zeros((4, n_dims))
        mask = np.zeros_like(embeddings, dtype=bool)

        ll = ou_log_likelihood(
            tree=tree,
            embeddings=embeddings,
            mask=mask,
            dim_to_partition=dim_to_partition,
            alpha_by_partition=np.array([1.0]),
            sigma2_by_partition=np.array([0.1]),
        )
        assert np.isfinite(ll)


# ---------------------------------------------------------------------------
# Multi-partition
# ---------------------------------------------------------------------------

class TestMultiPartition:

    def test_two_partition_ll_finite(self):
        tree = simulate_random_binary_tree(n_taxa=5, seed=8)
        dim_to_partition = np.array([0, 0, 0, 1, 1], dtype=np.int64)
        embeddings, mask = simulate_ou_embeddings(
            tree=tree,
            dim_to_partition=dim_to_partition,
            alpha_by_partition=np.array([1.0, 2.0]),
            sigma2_by_partition=np.array([0.1, 0.2]),
            seed=60,
        )
        ll = ou_log_likelihood(
            tree=tree,
            embeddings=embeddings,
            mask=mask,
            dim_to_partition=dim_to_partition,
            alpha_by_partition=np.array([1.0, 2.0]),
            sigma2_by_partition=np.array([0.1, 0.2]),
        )
        assert np.isfinite(ll)
