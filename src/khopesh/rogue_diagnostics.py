from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence

import numpy as np

from .datasets.common import TaxonLabelComparison, compare_taxon_labels, prune_newick_to_labels
from .embedding_artifacts import EmbeddingArtifact
from .embedding_likelihood import EmbeddingLikelihoodScorer
from .optimize import OUModelParameters
from .tree import LabeledPhyloTree, parse_labeled_newick


@dataclass(frozen=True)
class TaxonMismatchDiagnostic:
    comparison: TaxonLabelComparison

    @property
    def status(self) -> str:
        return "ok" if self.comparison.matches else "taxon_mismatch"


@dataclass(frozen=True)
class TaxonInfluence:
    label: str
    full_log_likelihood: float
    leave_one_out_log_likelihood: float
    delta: float
    rank: int


def diagnose_taxon_mismatch(
    expected_labels: Sequence[str],
    observed_labels: Sequence[str],
) -> TaxonMismatchDiagnostic:
    return TaxonMismatchDiagnostic(
        comparison=compare_taxon_labels(expected_labels, observed_labels)
    )


def diagnose_labeled_tree_artifact_mismatch(
    labeled_tree: LabeledPhyloTree,
    artifact: EmbeddingArtifact,
) -> TaxonMismatchDiagnostic:
    return diagnose_taxon_mismatch(artifact.labels, labeled_tree.taxon_labels)


def leave_one_taxon_embedding_influence(
    candidate_newick: str,
    artifact: EmbeddingArtifact,
    params: OUModelParameters,
) -> tuple[TaxonInfluence, ...]:
    """
    Heuristic leave-one-out influence for a candidate tree and embedding artifact.

    The returned delta is ``full_score - leave_one_out_score``. Scores with
    different taxon counts are not directly comparable as absolute likelihoods;
    this diagnostic is intended only to rank taxa within the same family/run.
    """
    labeled_tree = parse_labeled_newick(candidate_newick)
    mismatch = diagnose_labeled_tree_artifact_mismatch(labeled_tree, artifact)
    if not mismatch.comparison.matches:
        raise ValueError(
            "candidate tree and embedding artifact labels do not match: "
            f"missing={list(mismatch.comparison.missing)!r}, "
            f"extra={list(mismatch.comparison.extra)!r}"
        )
    if artifact.n_taxa < 3:
        raise ValueError("leave-one-out influence requires at least three taxa")

    scorer = EmbeddingLikelihoodScorer(
        embeddings=artifact.embeddings,
        taxon_labels=artifact.labels,
        mask=artifact.mask,
        dim_to_partition=artifact.dim_to_partition,
        params=params,
    )
    full_ll = scorer.score_labeled_tree(labeled_tree)

    row_by_label = {label: i for i, label in enumerate(artifact.labels)}
    influences: list[tuple[str, float, float]] = []
    label_set = set(artifact.labels)
    for label in artifact.labels:
        keep_labels = label_set - {label}
        pruned_newick = prune_newick_to_labels(candidate_newick, keep_labels)
        pruned_tree = parse_labeled_newick(pruned_newick)
        order = np.asarray([row_by_label[item] for item in pruned_tree.taxon_labels])
        subset_scorer = EmbeddingLikelihoodScorer(
            embeddings=artifact.embeddings[order],
            taxon_labels=pruned_tree.taxon_labels,
            mask=artifact.mask[order],
            dim_to_partition=artifact.dim_to_partition,
            params=_subset_params(params, order),
        )
        loo_ll = subset_scorer.score_labeled_tree(pruned_tree)
        influences.append((label, float(loo_ll), float(full_ll - loo_ll)))

    ranked = sorted(influences, key=lambda item: (-item[2], item[0]))
    return tuple(
        TaxonInfluence(
            label=label,
            full_log_likelihood=float(full_ll),
            leave_one_out_log_likelihood=loo_ll,
            delta=delta,
            rank=i + 1,
        )
        for i, (label, loo_ll, delta) in enumerate(ranked)
    )


def _subset_params(params: OUModelParameters, order: np.ndarray) -> OUModelParameters:
    return OUModelParameters(
        alpha_by_partition=params.alpha_by_partition,
        sigma2_by_partition=params.sigma2_by_partition,
        partition_weights=params.partition_weights,
        coverage_scale=None if params.coverage_scale is None else params.coverage_scale[order],
        rate_by_dim=params.rate_by_dim,
        precision_weights=(
            None if params.precision_weights is None else params.precision_weights[order]
        ),
        student_t_dof_by_partition=params.student_t_dof_by_partition,
        gamma_rates_by_partition=params.gamma_rates_by_partition,
    )
