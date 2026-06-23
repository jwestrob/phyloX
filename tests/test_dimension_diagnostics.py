from __future__ import annotations

import numpy as np
from numpy.testing import assert_allclose

from khopesh.dimension_diagnostics import summarize_embedding_dimensions
from khopesh.embedding_artifacts import EmbeddingArtifact


def _artifact() -> EmbeddingArtifact:
    return EmbeddingArtifact(
        embeddings=np.array(
            [
                [1.0, 10.0, 5.0],
                [2.0, 20.0, 5.0],
                [3.0, 0.0, 5.0],
            ],
            dtype=np.float64,
        ),
        labels=("A", "B", "C"),
        dim_to_partition=np.array([0, 0, 1], dtype=np.int64),
        mask=np.array(
            [
                [True, True, True],
                [True, True, True],
                [True, False, False],
            ],
            dtype=bool,
        ),
        model_name="esm2_test",
        layer=1,
        representation="hidden_state",
    )


def test_summarize_embedding_dimensions_reports_dimension_stats():
    diagnostics = summarize_embedding_dimensions(_artifact())

    assert diagnostics.n_taxa == 3
    assert diagnostics.n_dims == 3
    dim0, dim1, dim2 = diagnostics.dimensions
    assert dim0.observed_count == 3
    assert_allclose(dim0.mean, 2.0)
    assert_allclose(dim0.variance, 1.0)
    assert dim1.observed_count == 2
    assert_allclose(dim1.coverage_fraction, 2 / 3)
    assert dim2.observed_count == 2
    assert_allclose(dim2.variance, 0.0)


def test_summarize_embedding_dimensions_reports_partition_stats():
    diagnostics = summarize_embedding_dimensions(_artifact())

    assert [item.partition for item in diagnostics.partitions] == [0, 1]
    part0, part1 = diagnostics.partitions
    assert part0.n_dims == 2
    assert_allclose(part0.mean_coverage_fraction, (1.0 + 2 / 3) / 2)
    assert part1.n_dims == 1
    assert_allclose(part1.max_variance, 0.0)


def test_high_variance_dimensions_sorted_descending():
    diagnostics = summarize_embedding_dimensions(_artifact())

    ranked = diagnostics.high_variance_dimensions
    assert ranked[0].dim == 1
    assert ranked[-1].dim == 2
