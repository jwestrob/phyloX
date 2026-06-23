from __future__ import annotations

import pytest
import numpy as np
from numpy.testing import assert_allclose

from khopesh.distance import (
    neighbor_joining,
    masked_euclidean_distance_matrix,
    repair_infinite_distances,
)
from khopesh.tree import pairwise_leaf_distances


# ---------------------------------------------------------------------------
# Neighbor Joining
# ---------------------------------------------------------------------------

class TestNeighborJoining:

    def test_nj_4taxa_known_topology(self):
        """
        A known 4-taxon additive distance matrix should recover the correct
        unrooted tree topology (two cherry pairs).

        Tree: ((A,B),(C,D))
          A-0.1-X-0.2-Y-0.1-C
                 |       |
          B-0.1  |  D-0.1|
                 0.3

        d(A,B)=0.2, d(A,C)=0.6, d(A,D)=0.6
        d(B,C)=0.6, d(B,D)=0.6, d(C,D)=0.2
        """
        D = np.array([
            [0.0, 0.2, 0.6, 0.6],
            [0.2, 0.0, 0.6, 0.6],
            [0.6, 0.6, 0.0, 0.2],
            [0.6, 0.6, 0.2, 0.0],
        ])
        result = neighbor_joining(D, labels=["A", "B", "C", "D"])
        tree = result.tree
        assert tree.leaf_count == 4
        assert tree.num_nodes >= 4

        # Verify patristic distances recover the input
        patristic = pairwise_leaf_distances(tree)
        assert_allclose(patristic, D, atol=1e-6)

    def test_nj_preserves_labels(self):
        D = np.array([
            [0.0, 1.0, 2.0],
            [1.0, 0.0, 1.5],
            [2.0, 1.5, 0.0],
        ])
        result = neighbor_joining(D, labels=["X", "Y", "Z"])
        assert result.labels == ["X", "Y", "Z"]

    def test_nj_no_labels(self):
        D = np.array([[0.0, 1.0], [1.0, 0.0]])
        result = neighbor_joining(D)
        assert result.labels is None

    def test_nj_nonsquare_raises(self):
        with pytest.raises(ValueError):
            neighbor_joining(np.array([[0, 1, 2], [1, 0, 3]]))


# ---------------------------------------------------------------------------
# Masked Euclidean distance
# ---------------------------------------------------------------------------

class TestMaskedEuclidean:

    def test_full_mask_proportional_to_euclidean(self):
        """
        With full mask and uniform weights, masked_euclidean normalises by d:
          d_masked(i,j) = sqrt(sum(diff^2) / d)
        which is euclidean / sqrt(d).
        """
        rng = np.random.default_rng(42)
        X = rng.normal(size=(5, 3))
        mask = np.ones_like(X, dtype=bool)
        D = masked_euclidean_distance_matrix(X, mask)

        from scipy.spatial.distance import pdist, squareform
        D_ref = squareform(pdist(X, metric="euclidean"))
        d = X.shape[1]
        assert_allclose(D, D_ref / np.sqrt(d), atol=1e-10)

    def test_no_overlap_gives_inf(self):
        X = np.array([[1.0, 0.0], [0.0, 2.0]])
        mask = np.array([[True, False], [False, True]])
        D = masked_euclidean_distance_matrix(X, mask)
        assert np.isinf(D[0, 1])
        assert np.isinf(D[1, 0])

    def test_diagonal_is_zero(self):
        rng = np.random.default_rng(7)
        X = rng.normal(size=(4, 5))
        mask = np.ones_like(X, dtype=bool)
        D = masked_euclidean_distance_matrix(X, mask)
        assert_allclose(np.diag(D), 0.0)

    def test_symmetry(self):
        rng = np.random.default_rng(12)
        X = rng.normal(size=(6, 4))
        mask = rng.random(size=X.shape) > 0.3
        # Ensure at least one dimension per taxon is observed
        mask[:, 0] = True
        D = masked_euclidean_distance_matrix(X, mask)
        assert_allclose(D, D.T)


# ---------------------------------------------------------------------------
# Repair infinite distances
# ---------------------------------------------------------------------------

class TestRepairInfinite:

    def test_inf_replaced_with_finite(self):
        D = np.array([
            [0.0, 1.0, np.inf],
            [1.0, 0.0, 2.0],
            [np.inf, 2.0, 0.0],
        ])
        D_rep = repair_infinite_distances(D)
        assert np.all(np.isfinite(D_rep))

    def test_no_inf_unchanged(self):
        D = np.array([
            [0.0, 1.0, 2.0],
            [1.0, 0.0, 3.0],
            [2.0, 3.0, 0.0],
        ])
        D_rep = repair_infinite_distances(D)
        assert_allclose(D_rep, D)

    def test_output_symmetric(self):
        D = np.array([
            [0.0, np.inf, 1.0],
            [np.inf, 0.0, np.inf],
            [1.0, np.inf, 0.0],
        ])
        D_rep = repair_infinite_distances(D)
        assert_allclose(D_rep, D_rep.T)

    def test_diagonal_zero(self):
        D = np.array([
            [0.0, np.inf],
            [np.inf, 0.0],
        ])
        D_rep = repair_infinite_distances(D)
        assert_allclose(np.diag(D_rep), 0.0)

    def test_nan_raises(self):
        D = np.array([[0.0, np.nan], [np.nan, 0.0]])
        with pytest.raises(ValueError, match="NaN"):
            repair_infinite_distances(D)
