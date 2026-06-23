from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np


REQUIRED_REPRESENTATION = "hidden_state"


class EmbeddingArtifactError(ValueError):
    pass


@dataclass(frozen=True)
class EmbeddingArtifact:
    embeddings: np.ndarray
    labels: tuple[str, ...]
    dim_to_partition: np.ndarray
    mask: np.ndarray
    model_name: str
    layer: int
    representation: str
    family_id: str | None = None
    metadata: dict[str, Any] | None = None
    source_path: Path | None = None

    @property
    def n_taxa(self) -> int:
        return int(self.embeddings.shape[0])

    @property
    def n_dims(self) -> int:
        return int(self.embeddings.shape[1])


def load_embedding_artifact(path: str | Path) -> EmbeddingArtifact:
    """Load and validate a Phase 1 taxon-by-hidden-state embedding artifact."""
    artifact_path = Path(path)
    if artifact_path.suffix.lower() != ".npz":
        raise EmbeddingArtifactError("embedding artifact must be a .npz file")

    with np.load(artifact_path, allow_pickle=True) as data:
        keys = set(data.files)
        _require_keys(keys, artifact_path)

        embeddings = np.asarray(data["embeddings"], dtype=np.float64)
        labels = _load_labels(data["labels"])
        mask = _load_mask(data["mask"], embeddings)
        dim_to_partition = _load_dim_to_partition(data, embeddings)
        metadata = _load_metadata(data)

        model_name = _load_required_text(data, "model_name")
        representation = _load_required_text(data, "representation")
        layer = _load_required_int(data, "layer")
        family_id = _load_optional_text(data, "family_id")

    _validate_artifact_arrays(
        embeddings=embeddings,
        labels=labels,
        mask=mask,
        dim_to_partition=dim_to_partition,
        representation=representation,
    )
    return EmbeddingArtifact(
        embeddings=embeddings,
        labels=labels,
        dim_to_partition=dim_to_partition,
        mask=mask,
        model_name=model_name,
        layer=layer,
        representation=representation,
        family_id=family_id,
        metadata=metadata,
        source_path=artifact_path,
    )


def validate_embedding_artifact(artifact: EmbeddingArtifact) -> EmbeddingArtifact:
    _validate_artifact_arrays(
        embeddings=artifact.embeddings,
        labels=artifact.labels,
        mask=artifact.mask,
        dim_to_partition=artifact.dim_to_partition,
        representation=artifact.representation,
    )
    if not artifact.model_name:
        raise EmbeddingArtifactError("model_name must be non-empty")
    if int(artifact.layer) < 0:
        raise EmbeddingArtifactError("layer must be non-negative")
    return artifact


def _require_keys(keys: set[str], path: Path) -> None:
    required = {
        "embeddings",
        "labels",
        "mask",
        "model_name",
        "layer",
        "representation",
    }
    missing = sorted(required - keys)
    if missing:
        raise EmbeddingArtifactError(
            f"{path} is missing required artifact keys: {missing}"
        )


def _load_labels(value: np.ndarray) -> tuple[str, ...]:
    labels = tuple(str(item) for item in np.asarray(value).tolist())
    if len(set(labels)) != len(labels):
        duplicates = sorted({label for label in labels if labels.count(label) > 1})
        raise EmbeddingArtifactError(f"duplicate labels in artifact: {duplicates}")
    return labels


def _load_mask(value: np.ndarray, embeddings: np.ndarray) -> np.ndarray:
    mask = np.asarray(value, dtype=bool)
    if mask.shape != embeddings.shape:
        raise EmbeddingArtifactError("mask must have the same shape as embeddings")
    return mask


def _load_dim_to_partition(data: np.lib.npyio.NpzFile, embeddings: np.ndarray) -> np.ndarray:
    if "dim_to_partition" not in data.files:
        return np.zeros(embeddings.shape[1], dtype=np.int64)
    out = np.asarray(data["dim_to_partition"], dtype=np.int64)
    if out.shape != (embeddings.shape[1],):
        raise EmbeddingArtifactError("dim_to_partition must have shape (n_dims,)")
    if np.any(out < 0):
        raise EmbeddingArtifactError("dim_to_partition must be non-negative")
    return out


def _load_metadata(data: np.lib.npyio.NpzFile) -> dict[str, Any] | None:
    if "metadata_json" in data.files:
        raw = _scalar_to_python(data["metadata_json"])
        if not isinstance(raw, str):
            raise EmbeddingArtifactError("metadata_json must be a JSON string")
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise EmbeddingArtifactError("metadata_json must decode to an object")
        return parsed
    if "metadata" not in data.files:
        return None
    raw = _scalar_to_python(data["metadata"])
    if isinstance(raw, dict):
        return dict(raw)
    raise EmbeddingArtifactError("metadata must be a dict or metadata_json string")


def _load_required_text(data: np.lib.npyio.NpzFile, key: str) -> str:
    value = str(_scalar_to_python(data[key])).strip()
    if not value:
        raise EmbeddingArtifactError(f"{key} must be non-empty")
    return value


def _load_optional_text(data: np.lib.npyio.NpzFile, key: str) -> str | None:
    if key not in data.files:
        return None
    value = str(_scalar_to_python(data[key])).strip()
    return value or None


def _load_required_int(data: np.lib.npyio.NpzFile, key: str) -> int:
    try:
        value = int(_scalar_to_python(data[key]))
    except (TypeError, ValueError) as exc:
        raise EmbeddingArtifactError(f"{key} must be an integer") from exc
    if value < 0:
        raise EmbeddingArtifactError(f"{key} must be non-negative")
    return value


def _scalar_to_python(value: np.ndarray) -> Any:
    arr = np.asarray(value)
    if arr.shape == ():
        return arr.item()
    if arr.size == 1:
        return arr.reshape(()).item()
    return arr.tolist()


def _validate_artifact_arrays(
    *,
    embeddings: np.ndarray,
    labels: tuple[str, ...],
    mask: np.ndarray,
    dim_to_partition: np.ndarray,
    representation: str,
) -> None:
    if embeddings.ndim != 2:
        raise EmbeddingArtifactError("embeddings must be a 2D taxon-by-dimension array")
    if embeddings.shape[0] != len(labels):
        raise EmbeddingArtifactError("labels length must match embedding rows")
    if not np.all(np.isfinite(np.where(mask, embeddings, 0.0))):
        raise EmbeddingArtifactError("observed embedding values must be finite")
    if dim_to_partition.shape != (embeddings.shape[1],):
        raise EmbeddingArtifactError("dim_to_partition must have shape (n_dims,)")
    if representation != REQUIRED_REPRESENTATION:
        raise EmbeddingArtifactError(
            f"representation must be {REQUIRED_REPRESENTATION!r}, got {representation!r}"
        )
