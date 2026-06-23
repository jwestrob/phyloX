from __future__ import annotations

import numpy as np
from numpy.testing import assert_allclose

from khopesh.mantel import mantel_test


class TestMantelIdentical:

    def test_identical_matrices_r_one(self):
        rng = np.random.default_rng(0)
        n = 8
        A = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                v = rng.uniform(0.1, 5.0)
                A[i, j] = v
                A[j, i] = v
        r, p = mantel_test(A, A, method="pearson")
        assert_allclose(r, 1.0, atol=1e-10)
        assert p is None  # no permutation test


class TestMantelRandom:

    def test_random_matrices_r_near_zero(self):
        rng = np.random.default_rng(1)
        n = 20
        A = np.zeros((n, n))
        B = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                a = rng.uniform(0.1, 5.0)
                b = rng.uniform(0.1, 5.0)
                A[i, j] = a
                A[j, i] = a
                B[i, j] = b
                B[j, i] = b

        r, _ = mantel_test(A, B, method="pearson")
        # Random independent matrices should have r near 0
        assert abs(r) < 0.5, f"Expected r near 0 for independent matrices, got {r}"


class TestMantelKnownCorrelation:

    def test_monotone_transform_high_correlation(self):
        """B = A + small noise => high correlation."""
        rng = np.random.default_rng(2)
        n = 15
        A = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                v = rng.uniform(1.0, 10.0)
                A[i, j] = v
                A[j, i] = v

        noise = rng.normal(scale=0.01, size=(n, n))
        noise = (noise + noise.T) / 2
        np.fill_diagonal(noise, 0.0)
        B = A + noise
        B = np.maximum(B, 0.0)

        r, _ = mantel_test(A, B, method="pearson")
        assert r > 0.99, f"Expected high correlation, got {r}"


class TestMantelSpearman:

    def test_spearman_identical(self):
        rng = np.random.default_rng(3)
        n = 6
        A = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                v = rng.uniform(0.5, 3.0)
                A[i, j] = v
                A[j, i] = v

        r, _ = mantel_test(A, A, method="spearman")
        assert_allclose(r, 1.0, atol=1e-10)


class TestMantelPermutation:

    def test_permutation_pvalue_for_identical(self):
        rng = np.random.default_rng(4)
        n = 8
        A = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                v = rng.uniform(0.1, 5.0)
                A[i, j] = v
                A[j, i] = v

        r, p = mantel_test(A, A, permutations=99)
        assert_allclose(r, 1.0, atol=1e-10)
        # p-value for identical matrices should be very small
        assert p is not None
        assert p <= 0.05
