from __future__ import annotations

import json

import numpy as np
import pytest
from numpy.testing import assert_allclose

from khopesh.embedding_artifacts import (
    EmbeddingArtifactError,
    load_embedding_artifact,
)


def _write_artifact(path, **overrides):
    data = {
        "embeddings": np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32),
        "labels": np.array(["taxon_a", "taxon_b"]),
        "mask": np.ones((2, 2), dtype=bool),
        "dim_to_partition": np.array([0, 0], dtype=np.int64),
        "model_name": np.array("esm2_t33_650M_UR50D"),
        "layer": np.array(33),
        "representation": np.array("hidden_state"),
        "family_id": np.array("fam1"),
        "metadata_json": np.array(json.dumps({"source": "unit-test"})),
    }
    data.update(overrides)
    np.savez(path, **data)


def test_load_embedding_artifact_valid_npz(tmp_path):
    path = tmp_path / "family.npz"
    _write_artifact(path)

    artifact = load_embedding_artifact(path)

    assert artifact.labels == ("taxon_a", "taxon_b")
    assert artifact.model_name == "esm2_t33_650M_UR50D"
    assert artifact.layer == 33
    assert artifact.representation == "hidden_state"
    assert artifact.family_id == "fam1"
    assert artifact.metadata == {"source": "unit-test"}
    assert artifact.n_taxa == 2
    assert artifact.n_dims == 2
    assert_allclose(artifact.embeddings, [[0.1, 0.2], [0.3, 0.4]], atol=1e-7)


def test_load_embedding_artifact_defaults_dim_to_partition(tmp_path):
    path = tmp_path / "family.npz"
    _write_artifact(path)
    with np.load(path, allow_pickle=True) as data:
        rewritten = {key: data[key] for key in data.files if key != "dim_to_partition"}
    np.savez(path, **rewritten)

    artifact = load_embedding_artifact(path)

    assert artifact.dim_to_partition.tolist() == [0, 0]


def test_load_embedding_artifact_rejects_missing_required_keys(tmp_path):
    path = tmp_path / "legacy_pooled.npz"
    np.savez(path, embeddings=np.zeros((2, 2)), labels=np.array(["a", "b"]))

    with pytest.raises(EmbeddingArtifactError, match="missing required artifact keys"):
        load_embedding_artifact(path)


def test_load_embedding_artifact_rejects_pooled_representation(tmp_path):
    path = tmp_path / "pooled.npz"
    _write_artifact(path, representation=np.array("pooled_mean"))

    with pytest.raises(EmbeddingArtifactError, match="representation"):
        load_embedding_artifact(path)


def test_load_embedding_artifact_rejects_label_row_mismatch(tmp_path):
    path = tmp_path / "bad_labels.npz"
    _write_artifact(path, labels=np.array(["only_one"]))

    with pytest.raises(EmbeddingArtifactError, match="labels length"):
        load_embedding_artifact(path)


def test_load_embedding_artifact_rejects_duplicate_labels(tmp_path):
    path = tmp_path / "duplicate_labels.npz"
    _write_artifact(path, labels=np.array(["taxon_a", "taxon_a"]))

    with pytest.raises(EmbeddingArtifactError, match="duplicate labels"):
        load_embedding_artifact(path)
