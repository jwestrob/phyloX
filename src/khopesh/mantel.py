from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr, spearmanr


def mantel_test(
    dist_a: np.ndarray,
    dist_b: np.ndarray,
    method: str = "pearson",
    permutations: int = 0,
) -> tuple[float, float | None]:
    """
    Mantel test: correlation between two distance matrices.
    Extracts upper triangle, computes Pearson or Spearman correlation.
    If permutations > 0, returns p-value from permutation test.
    Returns (correlation, p_value_or_None).
    """
    A = np.asarray(dist_a, dtype=np.float64)
    B = np.asarray(dist_b, dtype=np.float64)
    if A.shape != B.shape or A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("dist_a and dist_b must be square matrices of equal size")

    n = A.shape[0]
    idx = np.triu_indices(n, k=1)
    a_upper = A[idx]
    b_upper = B[idx]

    if method == "pearson":
        corr_func = lambda x, y: float(pearsonr(x, y).statistic)
    elif method == "spearman":
        corr_func = lambda x, y: float(spearmanr(x, y).statistic)
    else:
        raise ValueError(f"method must be 'pearson' or 'spearman', got '{method}'")

    observed = corr_func(a_upper, b_upper)

    if permutations <= 0:
        return observed, None

    rng = np.random.default_rng()
    count = 0
    for _ in range(permutations):
        perm = rng.permutation(n)
        B_perm = B[np.ix_(perm, perm)]
        b_perm_upper = B_perm[idx]
        r_perm = corr_func(a_upper, b_perm_upper)
        if r_perm >= observed:
            count += 1

    p_value = (count + 1) / (permutations + 1)
    return observed, p_value
