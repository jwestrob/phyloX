from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from khopesh.geodesic import (
    geodesic_distances,
    find_min_connected_k,
    build_knn_graph,
)
from khopesh.embeddings import euclidean_distance_matrix


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _semicircle_points(n: int = 20) -> np.ndarray:
    """Points evenly spaced on a semicircle in 2D."""
    theta = np.linspace(0, np.pi, n)
    return np.column_stack([np.cos(theta), np.sin(theta)])


def _linear_points(n: int = 10) -> np.ndarray:
    """Points on a line in 2D."""
    x = np.linspace(0, 1, n)
    return np.column_stack([x, np.zeros(n)])


# ---------------------------------------------------------------------------
# Semicircle manifold: geodesic >> euclidean for antipodal points
# ---------------------------------------------------------------------------

class TestSemicircleManifold:

    def test_geodesic_exceeds_euclidean_for_antipodal(self):
        """
        On a semicircle, the geodesic distance between the two endpoints
        (antipodal points at 0 and pi) must be significantly larger than
        their Euclidean distance (which is just the chord = 2).
        """
        pts = _semicircle_points(30)
        D_euc = euclidean_distance_matrix(pts)

        result = geodesic_distances(D_euc, k=4)
        D_geo = result.geodesic_distances

        euc_antipodal = D_euc[0, -1]
        geo_antipodal = D_geo[0, -1]

        # Euclidean chord is 2.0; geodesic along the arc must be > 2.0
        assert geo_antipodal > euc_antipodal * 1.2, (
            f"geodesic {geo_antipodal:.3f} should be much larger than "
            f"euclidean {euc_antipodal:.3f} for antipodal semicircle points"
        )


# ---------------------------------------------------------------------------
# Linear embedding: geodesic proportional to euclidean
# ---------------------------------------------------------------------------

class TestLinearEmbedding:

    def test_geodesic_proportional_to_euclidean(self):
        """
        For collinear points, the geodesic on a KNN graph should be
        approximately proportional to the Euclidean distance.
        """
        pts = _linear_points(15)
        D_euc = euclidean_distance_matrix(pts)

        result = geodesic_distances(D_euc, k=2)
        D_geo = result.geodesic_distances

        # For collinear points with k>=2, each point connects to its
        # immediate neighbors, so geodesic = sum of small segments = euclidean
        # (approximately, for uniform spacing).
        assert_allclose(D_geo[0, -1], D_euc[0, -1], rtol=0.05)


# ---------------------------------------------------------------------------
# K monotonicity: increasing K -> decreasing geodesic
# ---------------------------------------------------------------------------

class TestKMonotonicity:

    def test_increasing_k_decreases_geodesic(self):
        """
        Adding more edges (higher K) can only create shorter or equal paths,
        so geodesic distances should be monotonically non-increasing in K.
        """
        pts = _semicircle_points(20)
        D_euc = euclidean_distance_matrix(pts)

        k_values = [2, 4, 8, 12]
        prev_geo_max = np.inf

        for k in k_values:
            result = geodesic_distances(D_euc, k=k)
            geo_max = np.max(result.geodesic_distances[np.isfinite(result.geodesic_distances)])
            assert geo_max <= prev_geo_max + 1e-10, (
                f"Max geodesic at k={k} ({geo_max:.4f}) should be <= "
                f"max geodesic at previous k ({prev_geo_max:.4f})"
            )
            prev_geo_max = geo_max


# ---------------------------------------------------------------------------
# find_min_connected_k
# ---------------------------------------------------------------------------

class TestFindMinConnectedK:

    def test_known_disconnected_config(self):
        """
        Two clusters far apart should require higher K to connect.
        """
        cluster1 = np.array([[0.0, 0.0], [0.1, 0.0], [0.2, 0.0]])
        cluster2 = np.array([[10.0, 0.0], [10.1, 0.0], [10.2, 0.0]])
        pts = np.vstack([cluster1, cluster2])
        D = euclidean_distance_matrix(pts)

        # k=1 with union symmetrization won't connect the two clusters
        from scipy.sparse.csgraph import connected_components
        graph_k1 = build_knn_graph(D, k=1)
        n_comp_k1, _ = connected_components(graph_k1, directed=False)
        assert n_comp_k1 > 1, "k=1 should leave the clusters disconnected"

        # find_min_connected_k should find a K > 1
        min_k = find_min_connected_k(D)
        assert min_k > 1
        # But that K should yield a connected graph
        result = geodesic_distances(D, k=min_k)
        assert result.is_connected

    def test_already_connected_at_k1(self):
        """
        Close points: k=1 with union symmetrization may already be connected.
        """
        pts = _linear_points(5)
        D = euclidean_distance_matrix(pts)
        min_k = find_min_connected_k(D)
        assert min_k >= 1
        result = geodesic_distances(D, k=min_k)
        assert result.is_connected


# ---------------------------------------------------------------------------
# Symmetry and non-negativity
# ---------------------------------------------------------------------------

class TestGeodesicProperties:

    def test_symmetry(self):
        rng = np.random.default_rng(42)
        pts = rng.normal(size=(15, 3))
        D_euc = euclidean_distance_matrix(pts)
        result = geodesic_distances(D_euc, k=5)
        D_geo = result.geodesic_distances
        assert_allclose(D_geo, D_geo.T, atol=1e-12)

    def test_non_negativity(self):
        rng = np.random.default_rng(43)
        pts = rng.normal(size=(12, 4))
        D_euc = euclidean_distance_matrix(pts)
        result = geodesic_distances(D_euc, k=5)
        D_geo = result.geodesic_distances
        assert np.all(D_geo >= -1e-12)

    def test_diagonal_zero(self):
        rng = np.random.default_rng(44)
        pts = rng.normal(size=(10, 3))
        D_euc = euclidean_distance_matrix(pts)
        result = geodesic_distances(D_euc, k=4)
        assert_allclose(np.diag(result.geodesic_distances), 0.0)

    def test_result_fields(self):
        rng = np.random.default_rng(45)
        pts = rng.normal(size=(8, 2))
        D_euc = euclidean_distance_matrix(pts)
        result = geodesic_distances(D_euc, k=3)
        assert result.k == 3
        assert isinstance(result.is_connected, bool)
        assert result.n_components >= 1
        assert result.geodesic_distances.shape == (8, 8)
