from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

from khopesh.embeddings import (
    cosine_distance_matrix,
    angular_distance_matrix,
    euclidean_distance_matrix,
    load_embeddings,
)


# ---------------------------------------------------------------------------
# Cosine distance matrix
# ---------------------------------------------------------------------------

class TestCosineDistance:

    def test_known_values(self):
        X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
        D = cosine_distance_matrix(X)
        # cos(90 deg) = 0 => dist = 1.0
        assert_allclose(D[0, 1], 1.0, atol=1e-10)
        # identical vectors => dist = 0
        assert_allclose(D[0, 2], 0.0, atol=1e-10)

    def test_symmetry(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(5, 4))
        D = cosine_distance_matrix(X)
        assert_allclose(D, D.T, atol=1e-12)

    def test_diagonal_zero(self):
        rng = np.random.default_rng(2)
        X = rng.normal(size=(6, 3))
        D = cosine_distance_matrix(X)
        assert_allclose(np.diag(D), 0.0)

    def test_non_negative(self):
        rng = np.random.default_rng(3)
        X = rng.normal(size=(10, 5))
        D = cosine_distance_matrix(X)
        assert np.all(D >= -1e-12)


# ---------------------------------------------------------------------------
# Angular distance matrix
# ---------------------------------------------------------------------------

class TestAngularDistance:

    def test_orthogonal_vectors(self):
        X = np.array([[1.0, 0.0], [0.0, 1.0]])
        D = angular_distance_matrix(X)
        assert_allclose(D[0, 1], np.pi / 2, atol=1e-6)

    def test_parallel_vectors(self):
        X = np.array([[1.0, 0.0], [2.0, 0.0]])
        D = angular_distance_matrix(X)
        # Clipping with eps introduces a tiny nonzero, so use generous atol
        assert_allclose(D[0, 1], 0.0, atol=1e-4)

    def test_symmetry(self):
        rng = np.random.default_rng(10)
        X = rng.normal(size=(5, 4))
        D = angular_distance_matrix(X)
        assert_allclose(D, D.T, atol=1e-12)

    def test_diagonal_zero(self):
        rng = np.random.default_rng(11)
        X = rng.normal(size=(6, 3))
        D = angular_distance_matrix(X)
        assert_allclose(np.diag(D), 0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# Euclidean distance matrix
# ---------------------------------------------------------------------------

class TestEuclideanDistance:

    def test_known_values(self):
        X = np.array([[0.0, 0.0], [3.0, 4.0]])
        D = euclidean_distance_matrix(X)
        assert_allclose(D[0, 1], 5.0, atol=1e-10)

    def test_symmetry(self):
        rng = np.random.default_rng(20)
        X = rng.normal(size=(5, 3))
        D = euclidean_distance_matrix(X)
        assert_allclose(D, D.T, atol=1e-12)

    def test_diagonal_zero(self):
        rng = np.random.default_rng(21)
        X = rng.normal(size=(7, 2))
        D = euclidean_distance_matrix(X)
        assert_allclose(np.diag(D), 0.0)


# ---------------------------------------------------------------------------
# load_embeddings
# ---------------------------------------------------------------------------

class TestLoadEmbeddings:

    def test_load_npy(self, tmp_path: Path):
        arr = np.random.default_rng(0).normal(size=(4, 3))
        path = tmp_path / "emb.npy"
        np.save(path, arr)
        loaded, labels = load_embeddings(str(path))
        assert_allclose(loaded, arr)
        assert labels is None

    def test_load_npz_with_labels(self, tmp_path: Path):
        arr = np.random.default_rng(1).normal(size=(3, 2))
        lab = np.array(["a", "b", "c"])
        path = tmp_path / "emb.npz"
        np.savez(path, embeddings=arr, labels=lab)
        loaded, labels = load_embeddings(str(path))
        assert_allclose(loaded, arr)
        assert labels == ["a", "b", "c"]

    def test_load_npz_without_labels(self, tmp_path: Path):
        arr = np.random.default_rng(2).normal(size=(3, 2))
        path = tmp_path / "emb.npz"
        np.savez(path, embeddings=arr)
        loaded, labels = load_embeddings(str(path))
        assert_allclose(loaded, arr)
        assert labels is None

    def test_unsupported_extension_raises(self, tmp_path: Path):
        path = tmp_path / "emb.xyz"
        path.write_text("dummy")
        with pytest.raises(ValueError, match="Unsupported"):
            load_embeddings(str(path))
