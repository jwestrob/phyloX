from __future__ import annotations

import numpy as np
import pytest

from khopesh.embedding_artifacts import EmbeddingArtifact
from khopesh.optimize import OUModelParameters
from khopesh.rogue_diagnostics import (
    diagnose_taxon_mismatch,
    leave_one_taxon_embedding_influence,
)


def _artifact() -> EmbeddingArtifact:
    return EmbeddingArtifact(
        embeddings=np.array(
            [
                [0.0, 0.1],
                [0.2, -0.1],
                [2.0, 2.5],
            ],
            dtype=np.float64,
        ),
        labels=("A", "B", "C"),
        dim_to_partition=np.zeros(2, dtype=np.int64),
        mask=np.ones((3, 2), dtype=bool),
        model_name="esm2_test",
        layer=1,
        representation="hidden_state",
    )


def _params() -> OUModelParameters:
    return OUModelParameters(
        alpha_by_partition=np.array([1.0], dtype=np.float64),
        sigma2_by_partition=np.array([0.2], dtype=np.float64),
    )


def test_diagnose_taxon_mismatch_reports_deterministic_sets():
    diagnostic = diagnose_taxon_mismatch(["B", "A"], ["A", "C"])

    assert diagnostic.status == "taxon_mismatch"
    assert diagnostic.comparison.missing == ("B",)
    assert diagnostic.comparison.extra == ("C",)


def test_leave_one_taxon_embedding_influence_returns_ranked_taxa():
    influences = leave_one_taxon_embedding_influence(
        "((A:1,B:1):0.5,C:1);",
        _artifact(),
        _params(),
    )

    assert [item.rank for item in influences] == [1, 2, 3]
    assert {item.label for item in influences} == {"A", "B", "C"}
    assert influences[0].delta >= influences[1].delta >= influences[2].delta


def test_leave_one_taxon_embedding_influence_rejects_mismatched_labels():
    bad_artifact = EmbeddingArtifact(
        embeddings=np.zeros((3, 1), dtype=np.float64),
        labels=("A", "B", "D"),
        dim_to_partition=np.zeros(1, dtype=np.int64),
        mask=np.ones((3, 1), dtype=bool),
        model_name="esm2_test",
        layer=1,
        representation="hidden_state",
    )

    with pytest.raises(ValueError, match="labels do not match"):
        leave_one_taxon_embedding_influence("(A:1,B:1,C:1);", bad_artifact, _params())


def test_leave_one_taxon_embedding_influence_requires_three_taxa():
    small_artifact = EmbeddingArtifact(
        embeddings=np.zeros((2, 1), dtype=np.float64),
        labels=("A", "B"),
        dim_to_partition=np.zeros(1, dtype=np.int64),
        mask=np.ones((2, 1), dtype=bool),
        model_name="esm2_test",
        layer=1,
        representation="hidden_state",
    )

    with pytest.raises(ValueError, match="at least three taxa"):
        leave_one_taxon_embedding_influence("(A:1,B:1);", small_artifact, _params())
