from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from khopesh.embedding_likelihood import (
    EmbeddingLikelihoodScorer,
    TaxonLabelMismatchError,
    score_labeled_embeddings,
)
from khopesh.optimize import OUModelParameters
from khopesh.ou_likelihood import ou_log_likelihood
from khopesh.tree import parse_labeled_newick


def _params() -> OUModelParameters:
    return OUModelParameters(
        alpha_by_partition=np.array([1.2], dtype=np.float64),
        sigma2_by_partition=np.array([0.3], dtype=np.float64),
    )


def test_score_labeled_tree_reorders_embeddings_by_taxon_label():
    labeled = parse_labeled_newick("((A:1,B:1):0.5,C:1);")
    embeddings = np.array(
        [
            [0.8, 0.1],
            [-0.2, 0.4],
            [0.5, -0.3],
        ],
        dtype=np.float64,
    )
    input_labels = ("C", "A", "B")
    mask = np.ones_like(embeddings, dtype=bool)
    dim_to_partition = np.zeros(embeddings.shape[1], dtype=np.int64)

    scorer = EmbeddingLikelihoodScorer(
        embeddings=embeddings,
        taxon_labels=input_labels,
        mask=mask,
        dim_to_partition=dim_to_partition,
        params=_params(),
    )
    score = scorer.score_labeled_tree(labeled)

    order = np.array([1, 2, 0], dtype=np.int64)
    expected = ou_log_likelihood(
        tree=labeled.tree,
        embeddings=embeddings[order],
        mask=mask[order],
        dim_to_partition=dim_to_partition,
        alpha_by_partition=_params().alpha_by_partition,
        sigma2_by_partition=_params().sigma2_by_partition,
    )
    assert_allclose(score, expected)


def test_score_labeled_embeddings_convenience_function_matches_scorer():
    labeled = parse_labeled_newick("(A:1,B:2);")
    embeddings = np.array([[0.0, 1.0], [0.25, -0.5]], dtype=np.float64)
    dim_to_partition = np.zeros(2, dtype=np.int64)

    score = score_labeled_embeddings(
        labeled_tree=labeled,
        embeddings=embeddings,
        taxon_labels=("A", "B"),
        dim_to_partition=dim_to_partition,
        params=_params(),
    )
    scorer_score = EmbeddingLikelihoodScorer(
        embeddings=embeddings,
        taxon_labels=("A", "B"),
        dim_to_partition=dim_to_partition,
        params=_params(),
    ).score_labeled_tree(labeled)
    assert_allclose(score, scorer_score)


def test_score_labeled_tree_reports_missing_and_extra_deterministically():
    labeled = parse_labeled_newick("(A:1,C:2);")
    scorer = EmbeddingLikelihoodScorer(
        embeddings=np.zeros((2, 1), dtype=np.float64),
        taxon_labels=("A", "B"),
        dim_to_partition=np.zeros(1, dtype=np.int64),
        params=_params(),
    )

    with pytest.raises(TaxonLabelMismatchError) as err:
        scorer.score_labeled_tree(labeled)

    assert err.value.comparison.missing == ("B",)
    assert err.value.comparison.extra == ("C",)


def test_duplicate_embedding_labels_raise_before_scoring():
    with pytest.raises(TaxonLabelMismatchError) as err:
        EmbeddingLikelihoodScorer(
            embeddings=np.zeros((2, 1), dtype=np.float64),
            taxon_labels=("A", "A"),
            dim_to_partition=np.zeros(1, dtype=np.int64),
            params=_params(),
        )

    assert err.value.comparison.duplicate_expected == ("A",)
