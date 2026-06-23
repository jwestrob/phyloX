from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence

import numpy as np

from .datasets.common import TaxonLabelComparison, compare_taxon_labels
from .optimize import OUModelParameters
from .ou_likelihood import ou_log_likelihood
from .tree import LabeledPhyloTree, PhyloTree


class TaxonLabelMismatchError(ValueError):
    def __init__(self, comparison: TaxonLabelComparison) -> None:
        self.comparison = comparison
        super().__init__(
            "taxon labels do not match: "
            f"missing={list(comparison.missing)!r}, "
            f"extra={list(comparison.extra)!r}, "
            f"duplicate_expected={list(comparison.duplicate_expected)!r}, "
            f"duplicate_observed={list(comparison.duplicate_observed)!r}"
        )


@dataclass(frozen=True)
class EmbeddingLikelihoodScorer:
    embeddings: np.ndarray
    taxon_labels: tuple[str, ...]
    dim_to_partition: np.ndarray
    params: OUModelParameters
    mask: np.ndarray | None = None

    def __post_init__(self) -> None:
        embeddings = np.asarray(self.embeddings, dtype=np.float64)
        dim_to_partition = np.asarray(self.dim_to_partition, dtype=np.int64)
        if self.mask is None:
            mask = np.ones_like(embeddings, dtype=bool)
        else:
            mask = np.asarray(self.mask, dtype=bool)
        labels = tuple(str(label) for label in self.taxon_labels)

        if embeddings.ndim != 2:
            raise ValueError("embeddings must be a 2D array")
        if mask.shape != embeddings.shape:
            raise ValueError("mask must have the same shape as embeddings")
        if dim_to_partition.shape != (embeddings.shape[1],):
            raise ValueError("dim_to_partition must have shape (n_dims,)")
        if len(labels) != embeddings.shape[0]:
            raise ValueError("taxon_labels length must match embedding rows")

        comparison = compare_taxon_labels(labels, labels)
        if comparison.duplicate_expected:
            raise TaxonLabelMismatchError(comparison)

        object.__setattr__(self, "embeddings", embeddings)
        object.__setattr__(self, "mask", mask)
        object.__setattr__(self, "dim_to_partition", dim_to_partition)
        object.__setattr__(self, "taxon_labels", labels)

    def score_tree(self, tree: PhyloTree) -> float:
        """Score a tree whose leaf ids already match embedding row order."""
        return self._score_arrays(tree, self.embeddings, self.mask, self.params)

    def score_labeled_tree(self, labeled_tree: LabeledPhyloTree) -> float:
        """Score a labeled candidate tree after deterministic taxon matching."""
        comparison = compare_taxon_labels(self.taxon_labels, labeled_tree.taxon_labels)
        if not comparison.matches:
            raise TaxonLabelMismatchError(comparison)

        row_by_label = {label: i for i, label in enumerate(self.taxon_labels)}
        order = np.asarray(
            [row_by_label[label] for label in labeled_tree.taxon_labels],
            dtype=np.int64,
        )
        params = self._params_for_order(order)
        return self._score_arrays(
            labeled_tree.tree,
            self.embeddings[order],
            self.mask[order],
            params,
        )

    def _params_for_order(self, order: np.ndarray) -> OUModelParameters:
        coverage_scale = self.params.coverage_scale
        precision_weights = self.params.precision_weights
        return OUModelParameters(
            alpha_by_partition=self.params.alpha_by_partition,
            sigma2_by_partition=self.params.sigma2_by_partition,
            partition_weights=self.params.partition_weights,
            coverage_scale=None if coverage_scale is None else coverage_scale[order],
            rate_by_dim=self.params.rate_by_dim,
            precision_weights=None if precision_weights is None else precision_weights[order],
            student_t_dof_by_partition=self.params.student_t_dof_by_partition,
            gamma_rates_by_partition=self.params.gamma_rates_by_partition,
        )

    def _score_arrays(
        self,
        tree: PhyloTree,
        embeddings: np.ndarray,
        mask: np.ndarray,
        params: OUModelParameters,
    ) -> float:
        return float(
            ou_log_likelihood(
                tree=tree,
                embeddings=embeddings,
                mask=mask,
                dim_to_partition=self.dim_to_partition,
                alpha_by_partition=params.alpha_by_partition,
                sigma2_by_partition=params.sigma2_by_partition,
                partition_weights=params.partition_weights,
                coverage_scale=params.coverage_scale,
                rate_by_dim=params.rate_by_dim,
                precision_weights=params.precision_weights,
                gamma_rates_by_partition=params.gamma_rates_by_partition,
            )
        )


def score_labeled_embeddings(
    labeled_tree: LabeledPhyloTree,
    embeddings: np.ndarray,
    taxon_labels: Sequence[str],
    dim_to_partition: np.ndarray,
    params: OUModelParameters,
    mask: np.ndarray | None = None,
) -> float:
    scorer = EmbeddingLikelihoodScorer(
        embeddings=embeddings,
        taxon_labels=tuple(taxon_labels),
        dim_to_partition=dim_to_partition,
        params=params,
        mask=mask,
    )
    return scorer.score_labeled_tree(labeled_tree)
