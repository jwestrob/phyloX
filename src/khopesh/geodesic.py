from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse
from scipy.sparse.csgraph import connected_components, shortest_path
from sklearn.neighbors import kneighbors_graph


@dataclass(frozen=True)
class GeodesicResult:
    """Result of geodesic distance computation on a KNN graph."""

    geodesic_distances: np.ndarray
    knn_graph: scipy.sparse.csr_matrix
    k: int
    is_connected: bool
    n_components: int


def build_knn_graph(
    distance_matrix: np.ndarray,
    k: int,
    symmetrize: str = "union",
) -> scipy.sparse.csr_matrix:
    """
    Build a K-nearest neighbor graph from a precomputed distance matrix.
    """
    D = np.asarray(distance_matrix, dtype=np.float64)
    n = D.shape[0]
    k_eff = min(k, n - 1)

    A = kneighbors_graph(
        D, n_neighbors=k_eff, metric="precomputed", mode="distance"
    ).tocsr()

    if symmetrize == "union":
        AT = A.T.tocsr()
        # Union: keep edge if present in either direction.
        # Where both are nonzero, take the minimum.
        mask_A = A.astype(bool).astype(float)
        mask_AT = AT.astype(bool).astype(float)
        # Element-wise minimum for entries present in both
        both = A.multiply(mask_AT) + AT.multiply(mask_A)
        # For entries in both, both has A+AT; we want min.
        # Simpler approach: take maximum of the two sparse matrices,
        # but we want minimum of weights. Use the identity:
        # min(a,b) = (a+b - |a-b|) / 2 where both > 0.
        # For entries in only one, that value is the result.
        sym = A.maximum(AT)  # structural union
        # Now set weights: where both nonzero, use min; otherwise keep existing.
        A_dense = np.array(A.todense())
        AT_dense = np.array(AT.todense())
        sym_dense = np.array(sym.todense())
        both_mask = (A_dense > 0) & (AT_dense > 0)
        sym_dense[both_mask] = np.minimum(A_dense[both_mask], AT_dense[both_mask])
        sym = scipy.sparse.csr_matrix(sym_dense)
    elif symmetrize == "mutual":
        AT = A.T.tocsr()
        # Mutual: only keep edges present in both directions.
        A_dense = np.array(A.todense())
        AT_dense = np.array(AT.todense())
        both_mask = (A_dense > 0) & (AT_dense > 0)
        result = np.zeros_like(A_dense)
        result[both_mask] = np.minimum(A_dense[both_mask], AT_dense[both_mask])
        sym = scipy.sparse.csr_matrix(result)
    else:
        raise ValueError(f"symmetrize must be 'union' or 'mutual', got '{symmetrize}'")

    return sym


def find_min_connected_k(
    distance_matrix: np.ndarray,
    k_min: int = 1,
    k_max: int | None = None,
    symmetrize: str = "union",
) -> int:
    """
    Binary search for the minimum K that yields a connected KNN graph.
    """
    n = distance_matrix.shape[0]
    if k_max is None:
        k_max = n - 1

    # Check that k_max actually gives a connected graph
    graph = build_knn_graph(distance_matrix, k_max, symmetrize)
    n_comp, _ = connected_components(graph, directed=False)
    if n_comp > 1:
        return k_max  # even max K is disconnected; return it anyway

    lo, hi = k_min, k_max
    while lo < hi:
        mid = (lo + hi) // 2
        graph = build_knn_graph(distance_matrix, mid, symmetrize)
        n_comp, _ = connected_components(graph, directed=False)
        if n_comp == 1:
            hi = mid
        else:
            lo = mid + 1
    return lo


def geodesic_distances(
    distance_matrix: np.ndarray,
    k: int | None = None,
    symmetrize: str = "union",
    method: str = "D",
) -> GeodesicResult:
    """
    Compute all-pairs geodesic (shortest-path) distances on a KNN graph.
    If k is None, use find_min_connected_k to determine it automatically.
    """
    if k is None:
        k = find_min_connected_k(distance_matrix, symmetrize=symmetrize)

    graph = build_knn_graph(distance_matrix, k, symmetrize)
    n_comp, _ = connected_components(graph, directed=False)
    is_connected = n_comp == 1

    geo_dist = shortest_path(graph, method=method, directed=False)

    return GeodesicResult(
        geodesic_distances=geo_dist,
        knn_graph=graph,
        k=k,
        is_connected=is_connected,
        n_components=n_comp,
    )


def geodesic_distances_multi_k(
    distance_matrix: np.ndarray,
    k_values: list[int],
    symmetrize: str = "union",
) -> dict[int, GeodesicResult]:
    """Compute geodesic distances for multiple K values."""
    return {
        k: geodesic_distances(distance_matrix, k=k, symmetrize=symmetrize)
        for k in k_values
    }
