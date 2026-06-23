from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist, squareform


def cosine_distance_matrix(embeddings: np.ndarray) -> np.ndarray:
    """
    Pairwise cosine distance: 1 - cosine_similarity.
    Input: (N, D) float array.
    Output: (N, N) symmetric distance matrix.
    """
    X = np.asarray(embeddings, dtype=np.float64)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    X_normed = X / norms
    sim = X_normed @ X_normed.T
    np.clip(sim, -1.0, 1.0, out=sim)
    D = 1.0 - sim
    np.fill_diagonal(D, 0.0)
    return D


def angular_distance_matrix(embeddings: np.ndarray) -> np.ndarray:
    """
    Pairwise angular distance: arccos(cosine_similarity).
    """
    X = np.asarray(embeddings, dtype=np.float64)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    X_normed = X / norms
    sim = X_normed @ X_normed.T
    eps = 1e-10
    np.clip(sim, -1.0 + eps, 1.0 - eps, out=sim)
    D = np.arccos(sim)
    np.fill_diagonal(D, 0.0)
    return D


def euclidean_distance_matrix(embeddings: np.ndarray) -> np.ndarray:
    """
    Pairwise L2 distance using scipy pdist + squareform.
    """
    X = np.asarray(embeddings, dtype=np.float64)
    return squareform(pdist(X, metric="euclidean"))


def load_embeddings(path: str) -> tuple[np.ndarray, list[str] | None]:
    """
    Load embeddings from .npy, .npz, .pt, or .pkl.
    Returns (embeddings_array, optional_labels).
    """
    p = Path(path)
    suffix = p.suffix.lower()

    if suffix == ".npy":
        embeddings = np.load(p)
        return embeddings, None

    if suffix == ".npz":
        data = np.load(p, allow_pickle=True)
        embeddings = data["embeddings"]
        labels = list(data["labels"]) if "labels" in data else None
        return embeddings, labels

    if suffix == ".pt":
        import torch

        tensor = torch.load(p, map_location="cpu", weights_only=True)
        return tensor.numpy(), None

    if suffix == ".pkl":
        with open(p, "rb") as f:
            obj = pickle.load(f)  # noqa: S301
        if isinstance(obj, np.ndarray):
            return obj, None
        if isinstance(obj, dict):
            embeddings = obj.get("embeddings", obj.get("data"))
            labels = obj.get("labels")
            if embeddings is None:
                raise ValueError(f"pkl file at {path} has no 'embeddings' or 'data' key")
            embeddings = np.asarray(embeddings)
            labels = list(labels) if labels is not None else None
            return embeddings, labels
        raise ValueError(f"Unsupported pkl content type: {type(obj)}")

    raise ValueError(f"Unsupported file extension: {suffix}")
