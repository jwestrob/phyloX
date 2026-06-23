"""Embedding-space Needleman-Wunsch alignment and pairwise distance computation.

Replaces the BLOSUM substitution matrix with per-residue embedding distances.
Produces an (N, N) pairwise distance matrix from per-residue embeddings.
"""
from __future__ import annotations

import numpy as np
from numba import njit
from scipy.spatial.distance import cdist


# ---------------------------------------------------------------------------
# Precomputed cost matrix (vectorized, ~100x faster for high D)
# ---------------------------------------------------------------------------

def _precompute_cost_matrix(emb_a: np.ndarray, emb_b: np.ndarray) -> np.ndarray:
    """Return (L1, L2) matrix of -||emb_a[i] - emb_b[j]||^2.

    Uses scipy.spatial.distance.cdist for efficient vectorized computation,
    avoiding the per-cell D-dimensional inner loop in the DP.
    """
    # cdist with 'sqeuclidean' returns ||a_i - b_j||^2
    sq_dist = cdist(emb_a, emb_b, metric="sqeuclidean")
    return -sq_dist


@njit(cache=True)
def _nw_distance_precomputed(
    cost_matrix: np.ndarray,
    gap_open: float,
    gap_extend: float,
) -> float:
    """NW distance using a precomputed (L1, L2) cost matrix.

    cost_matrix[i, j] = -||emb_a[i] - emb_b[j]||^2 (match score).
    Returns normalized alignment distance (positive, lower = more similar).
    """
    la = cost_matrix.shape[0]
    lb = cost_matrix.shape[1]

    NEG_INF = -1e18
    M = np.full((la + 1, lb + 1), NEG_INF)
    X = np.full((la + 1, lb + 1), NEG_INF)
    Y = np.full((la + 1, lb + 1), NEG_INF)

    M[0, 0] = 0.0
    for i in range(1, la + 1):
        X[i, 0] = gap_open + gap_extend * (i - 1)
    for j in range(1, lb + 1):
        Y[0, j] = gap_open + gap_extend * (j - 1)

    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            match_score = cost_matrix[i - 1, j - 1]

            prev = M[i - 1, j - 1]
            if X[i - 1, j - 1] > prev:
                prev = X[i - 1, j - 1]
            if Y[i - 1, j - 1] > prev:
                prev = Y[i - 1, j - 1]
            M[i, j] = match_score + prev

            x_from_m = M[i - 1, j] + gap_open
            x_from_x = X[i - 1, j] + gap_extend
            X[i, j] = x_from_m if x_from_m > x_from_x else x_from_x

            y_from_m = M[i, j - 1] + gap_open
            y_from_y = Y[i, j - 1] + gap_extend
            Y[i, j] = y_from_m if y_from_m > y_from_y else y_from_y

    best = M[la, lb]
    if X[la, lb] > best:
        best = X[la, lb]
    if Y[la, lb] > best:
        best = Y[la, lb]

    avg_len = (la + lb) / 2.0
    if avg_len == 0:
        return 0.0
    return -best / avg_len


@njit(cache=True)
def _nw_traceback_precomputed(
    cost_matrix: np.ndarray,
    gap_open: float,
    gap_extend: float,
) -> tuple[np.ndarray, np.ndarray]:
    """NW alignment with traceback using a precomputed cost matrix.

    cost_matrix[i, j] = -||emb_a[i] - emb_b[j]||^2 (match score).
    Returns (pos_a, pos_b) aligned position arrays (-1 = gap).
    """
    la = cost_matrix.shape[0]
    lb = cost_matrix.shape[1]

    NEG_INF = -1e18

    M = np.full((la + 1, lb + 1), NEG_INF)
    X = np.full((la + 1, lb + 1), NEG_INF)
    Y = np.full((la + 1, lb + 1), NEG_INF)

    trM = np.zeros((la + 1, lb + 1), dtype=np.int8)
    trX = np.zeros((la + 1, lb + 1), dtype=np.int8)
    trY = np.zeros((la + 1, lb + 1), dtype=np.int8)

    M[0, 0] = 0.0
    for i in range(1, la + 1):
        X[i, 0] = gap_open + gap_extend * (i - 1)
        trX[i, 0] = 1 if i > 1 else 0
    for j in range(1, lb + 1):
        Y[0, j] = gap_open + gap_extend * (j - 1)
        trY[0, j] = 1 if j > 1 else 0

    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            match_score = cost_matrix[i - 1, j - 1]

            prev = M[i - 1, j - 1]
            best_tr = 0
            if X[i - 1, j - 1] > prev:
                prev = X[i - 1, j - 1]
                best_tr = 1
            if Y[i - 1, j - 1] > prev:
                prev = Y[i - 1, j - 1]
                best_tr = 2
            M[i, j] = match_score + prev
            trM[i, j] = best_tr

            x_from_m = M[i - 1, j] + gap_open
            x_from_x = X[i - 1, j] + gap_extend
            if x_from_m >= x_from_x:
                X[i, j] = x_from_m
                trX[i, j] = 0
            else:
                X[i, j] = x_from_x
                trX[i, j] = 1

            y_from_m = M[i, j - 1] + gap_open
            y_from_y = Y[i, j - 1] + gap_extend
            if y_from_m >= y_from_y:
                Y[i, j] = y_from_m
                trY[i, j] = 0
            else:
                Y[i, j] = y_from_y
                trY[i, j] = 1

    best_score = M[la, lb]
    state = 0
    if X[la, lb] > best_score:
        best_score = X[la, lb]
        state = 1
    if Y[la, lb] > best_score:
        best_score = Y[la, lb]
        state = 2

    max_len = la + lb
    buf_a = np.empty(max_len, dtype=np.int64)
    buf_b = np.empty(max_len, dtype=np.int64)
    k = 0
    i = la
    j = lb
    while i > 0 or j > 0:
        if state == 0:
            buf_a[k] = i - 1
            buf_b[k] = j - 1
            prev_state = trM[i, j]
            i -= 1
            j -= 1
            state = prev_state
        elif state == 1:
            buf_a[k] = i - 1
            buf_b[k] = -1
            prev_state_x = trX[i, j]
            i -= 1
            state = 0 if prev_state_x == 0 else 1
        else:
            buf_a[k] = -1
            buf_b[k] = j - 1
            prev_state_y = trY[i, j]
            j -= 1
            state = 0 if prev_state_y == 0 else 2
        k += 1

    pos_a = np.empty(k, dtype=np.int64)
    pos_b = np.empty(k, dtype=np.int64)
    for idx in range(k):
        pos_a[idx] = buf_a[k - 1 - idx]
        pos_b[idx] = buf_b[k - 1 - idx]
    return pos_a, pos_b


@njit(cache=True)
def _nw_distance(
    emb_a: np.ndarray,
    emb_b: np.ndarray,
    gap_open: float,
    gap_extend: float,
) -> float:
    """Needleman-Wunsch with affine gap penalties on embedding distance.

    Score for matching position i,j = -||emb_a[i] - emb_b[j]||^2
    Affine gap: gap_open for opening, gap_extend for extending.
    Both should be negative (penalties).

    Returns the normalized alignment distance (positive, lower = more similar).
    """
    la = emb_a.shape[0]
    lb = emb_b.shape[0]

    # Three DP matrices: M (match), X (gap in B), Y (gap in A)
    NEG_INF = -1e18
    M = np.full((la + 1, lb + 1), NEG_INF)
    X = np.full((la + 1, lb + 1), NEG_INF)
    Y = np.full((la + 1, lb + 1), NEG_INF)

    M[0, 0] = 0.0
    for i in range(1, la + 1):
        X[i, 0] = gap_open + gap_extend * (i - 1)
    for j in range(1, lb + 1):
        Y[0, j] = gap_open + gap_extend * (j - 1)

    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            # Match score: negative squared Euclidean distance
            diff = emb_a[i - 1] - emb_b[j - 1]
            match_score = 0.0
            for d in range(diff.shape[0]):
                match_score -= diff[d] * diff[d]

            # M[i,j] = match_score + max(M[i-1,j-1], X[i-1,j-1], Y[i-1,j-1])
            prev = M[i - 1, j - 1]
            if X[i - 1, j - 1] > prev:
                prev = X[i - 1, j - 1]
            if Y[i - 1, j - 1] > prev:
                prev = Y[i - 1, j - 1]
            M[i, j] = match_score + prev

            # X[i,j] = gap in sequence B (advancing in A)
            x_from_m = M[i - 1, j] + gap_open
            x_from_x = X[i - 1, j] + gap_extend
            X[i, j] = x_from_m if x_from_m > x_from_x else x_from_x

            # Y[i,j] = gap in sequence A (advancing in B)
            y_from_m = M[i, j - 1] + gap_open
            y_from_y = Y[i, j - 1] + gap_extend
            Y[i, j] = y_from_m if y_from_m > y_from_y else y_from_y

    # Best score at (la, lb)
    best = M[la, lb]
    if X[la, lb] > best:
        best = X[la, lb]
    if Y[la, lb] > best:
        best = Y[la, lb]

    # Normalize by alignment length (average of the two sequence lengths)
    avg_len = (la + lb) / 2.0
    if avg_len == 0:
        return 0.0

    # Convert score to distance: negate and normalize
    return -best / avg_len


@njit(cache=True)
def _nw_traceback(
    emb_a: np.ndarray,
    emb_b: np.ndarray,
    gap_open: float,
    gap_extend: float,
) -> tuple[np.ndarray, np.ndarray]:
    """NW alignment with traceback returning aligned position pairs.

    Returns two 1-D arrays of equal length:
      pos_a: position in sequence A at each alignment column (-1 = gap)
      pos_b: position in sequence B at each alignment column (-1 = gap)

    A matched pair (pos_a[k] >= 0 and pos_b[k] >= 0) means those residues
    are aligned.  A gap in one sequence is indicated by -1.
    """
    la = emb_a.shape[0]
    lb = emb_b.shape[0]

    NEG_INF = -1e18

    # DP matrices
    M = np.full((la + 1, lb + 1), NEG_INF)
    X = np.full((la + 1, lb + 1), NEG_INF)
    Y = np.full((la + 1, lb + 1), NEG_INF)

    # Traceback matrices: 0=from_M, 1=from_X, 2=from_Y
    # For M: which of M/X/Y at (i-1,j-1) was best
    # For X: 0=open (from M), 1=extend (from X)
    # For Y: 0=open (from M), 1=extend (from Y)
    trM = np.zeros((la + 1, lb + 1), dtype=np.int8)
    trX = np.zeros((la + 1, lb + 1), dtype=np.int8)
    trY = np.zeros((la + 1, lb + 1), dtype=np.int8)

    M[0, 0] = 0.0
    for i in range(1, la + 1):
        X[i, 0] = gap_open + gap_extend * (i - 1)
        trX[i, 0] = 1 if i > 1 else 0  # first is open, rest extend
    for j in range(1, lb + 1):
        Y[0, j] = gap_open + gap_extend * (j - 1)
        trY[0, j] = 1 if j > 1 else 0

    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            diff = emb_a[i - 1] - emb_b[j - 1]
            match_score = 0.0
            for d in range(diff.shape[0]):
                match_score -= diff[d] * diff[d]

            prev = M[i - 1, j - 1]
            best_tr = 0  # from M
            if X[i - 1, j - 1] > prev:
                prev = X[i - 1, j - 1]
                best_tr = 1  # from X
            if Y[i - 1, j - 1] > prev:
                prev = Y[i - 1, j - 1]
                best_tr = 2  # from Y
            M[i, j] = match_score + prev
            trM[i, j] = best_tr

            x_from_m = M[i - 1, j] + gap_open
            x_from_x = X[i - 1, j] + gap_extend
            if x_from_m >= x_from_x:
                X[i, j] = x_from_m
                trX[i, j] = 0
            else:
                X[i, j] = x_from_x
                trX[i, j] = 1

            y_from_m = M[i, j - 1] + gap_open
            y_from_y = Y[i, j - 1] + gap_extend
            if y_from_m >= y_from_y:
                Y[i, j] = y_from_m
                trY[i, j] = 0
            else:
                Y[i, j] = y_from_y
                trY[i, j] = 1

    # Determine which matrix ends best at (la, lb)
    best_score = M[la, lb]
    state = 0  # 0=M, 1=X, 2=Y
    if X[la, lb] > best_score:
        best_score = X[la, lb]
        state = 1
    if Y[la, lb] > best_score:
        best_score = Y[la, lb]
        state = 2

    # Traceback from (la, lb)
    max_len = la + lb
    buf_a = np.empty(max_len, dtype=np.int64)
    buf_b = np.empty(max_len, dtype=np.int64)
    k = 0
    i = la
    j = lb
    while i > 0 or j > 0:
        if state == 0:  # in M matrix → match
            buf_a[k] = i - 1
            buf_b[k] = j - 1
            prev_state = trM[i, j]
            i -= 1
            j -= 1
            state = prev_state
        elif state == 1:  # in X matrix → gap in B (advance A)
            buf_a[k] = i - 1
            buf_b[k] = -1
            prev_state_x = trX[i, j]
            i -= 1
            state = 0 if prev_state_x == 0 else 1
        else:  # state == 2, in Y matrix → gap in A (advance B)
            buf_a[k] = -1
            buf_b[k] = j - 1
            prev_state_y = trY[i, j]
            j -= 1
            state = 0 if prev_state_y == 0 else 2
        k += 1

    # Reverse the buffers
    pos_a = np.empty(k, dtype=np.int64)
    pos_b = np.empty(k, dtype=np.int64)
    for idx in range(k):
        pos_a[idx] = buf_a[k - 1 - idx]
        pos_b[idx] = buf_b[k - 1 - idx]
    return pos_a, pos_b


def nw_align(
    emb_a: np.ndarray,
    emb_b: np.ndarray,
    gap_open: float = -0.5,
    gap_extend: float = -0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute NW alignment with traceback.

    Args:
        emb_a: (L_a, D) per-residue embeddings for sequence A
        emb_b: (L_b, D) per-residue embeddings for sequence B
        gap_open: affine gap opening penalty (negative)
        gap_extend: affine gap extension penalty (negative)

    Returns:
        (pos_a, pos_b): two int64 arrays of equal length.
            pos_a[k] is the 0-based position in A at alignment column k, or -1 if gapped.
            pos_b[k] is the 0-based position in B at alignment column k, or -1 if gapped.
    """
    a = np.asarray(emb_a, dtype=np.float64)
    b = np.asarray(emb_b, dtype=np.float64)
    cost_matrix = _precompute_cost_matrix(a, b)
    return _nw_traceback_precomputed(cost_matrix, gap_open, gap_extend)


def _nw_pair(args):
    """Worker for parallel NW distance computation."""
    i, j, cloud_i, cloud_j, gap_open, gap_extend = args
    cost_matrix = _precompute_cost_matrix(cloud_i, cloud_j)
    d = _nw_distance_precomputed(cost_matrix, gap_open, gap_extend)
    return i, j, d


def pairwise_nw_distances(
    residue_clouds: list[np.ndarray],
    gap_open: float = -0.5,
    gap_extend: float = -0.1,
    n_workers: int = -1,
) -> np.ndarray:
    """Compute NxN pairwise NW embedding-alignment distances.

    Args:
        residue_clouds: list of (L_i, D) arrays, one per sequence
        gap_open: affine gap opening penalty (negative)
        gap_extend: affine gap extension penalty (negative)
        n_workers: number of parallel workers (-1 = all cores, 1 = serial)
    Returns:
        (N, N) symmetric distance matrix
    """
    from joblib import Parallel, delayed

    N = len(residue_clouds)
    clouds = [c.astype(np.float64) for c in residue_clouds]

    pairs = [
        (i, j, clouds[i], clouds[j], gap_open, gap_extend)
        for i in range(N) for j in range(i + 1, N)
    ]

    if n_workers == 1 or N <= 3:
        results = [_nw_pair(p) for p in pairs]
    else:
        results = Parallel(n_jobs=n_workers, prefer="threads")(
            delayed(_nw_pair)(p) for p in pairs
        )

    dist = np.zeros((N, N), dtype=np.float64)
    for i, j, d in results:
        dist[i, j] = d
        dist[j, i] = d
    return dist
