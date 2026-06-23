from __future__ import annotations

from dataclasses import asdict, dataclass
import csv
import json
from pathlib import Path
from typing import Iterable

import numpy as np

from .candidate_discovery import CandidateTreeArtifact, discover_family_candidates
from .embedding_artifacts import EmbeddingArtifact, load_embedding_artifact
from .embedding_likelihood import EmbeddingLikelihoodScorer, TaxonLabelMismatchError
from .optimize import OUModelParameters
from .tree import parse_labeled_newick


@dataclass(frozen=True)
class RerankRow:
    family_id: str
    candidate: str
    model_tag: str
    treefile: str
    sequence_log_likelihood: float | None
    embedding_log_likelihood: float | None
    embedding_weight: float
    joint_score: float | None
    rank: int | None
    status: str
    message: str


def rerank_family_candidates(
    family_dir: str | Path,
    embedding_artifact_path: str | Path | None,
    params: OUModelParameters,
    embedding_weight: float = 1.0,
) -> list[RerankRow]:
    discovered = discover_family_candidates(family_dir)
    artifact = _load_optional_artifact(embedding_artifact_path)

    rows = [
        _score_candidate(candidate, artifact, params, embedding_weight)
        for candidate in discovered.candidates
    ]
    return _assign_ranks(rows)


def rerank_families(
    families_root: str | Path,
    embedding_artifacts_dir: str | Path,
    params: OUModelParameters,
    embedding_weight: float = 1.0,
) -> list[RerankRow]:
    root = Path(families_root)
    artifacts_dir = Path(embedding_artifacts_dir)
    rows: list[RerankRow] = []
    for family_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        artifact_path = artifacts_dir / f"{family_dir.name}.npz"
        rows.extend(
            rerank_family_candidates(
                family_dir=family_dir,
                embedding_artifact_path=artifact_path if artifact_path.exists() else None,
                params=params,
                embedding_weight=embedding_weight,
            )
        )
    return rows


def write_rerank_csv(rows: Iterable[RerankRow], path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(RerankRow.__dataclass_fields__)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def write_rerank_json(rows: Iterable[RerankRow], path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps([asdict(row) for row in rows], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _load_optional_artifact(path: str | Path | None) -> EmbeddingArtifact | None:
    if path is None:
        return None
    return load_embedding_artifact(path)


def _score_candidate(
    candidate: CandidateTreeArtifact,
    artifact: EmbeddingArtifact | None,
    params: OUModelParameters,
    embedding_weight: float,
) -> RerankRow:
    embedding_ll: float | None = None
    status = "ok"
    message = ""

    if artifact is None:
        status = "missing_embedding_artifact"
        message = "no validated hidden-state embedding artifact was provided"
    else:
        try:
            labeled_tree = parse_labeled_newick(candidate.treefile.read_text(encoding="utf-8"))
            scorer = EmbeddingLikelihoodScorer(
                embeddings=artifact.embeddings,
                taxon_labels=artifact.labels,
                mask=artifact.mask,
                dim_to_partition=artifact.dim_to_partition,
                params=params,
            )
            embedding_ll = scorer.score_labeled_tree(labeled_tree)
        except TaxonLabelMismatchError as exc:
            status = "taxon_mismatch"
            message = str(exc)
        except ValueError as exc:
            status = "tree_parse_or_score_error"
            message = str(exc)

    if candidate.sequence_log_likelihood is None:
        status = "missing_sequence_likelihood" if status == "ok" else status
        if not message:
            message = "candidate has no parsed sequence log-likelihood"

    joint_score = None
    if candidate.sequence_log_likelihood is not None and embedding_ll is not None:
        joint_score = float(candidate.sequence_log_likelihood + embedding_weight * embedding_ll)

    return RerankRow(
        family_id=candidate.family_id,
        candidate=candidate.prefix,
        model_tag=candidate.model_tag,
        treefile=str(candidate.treefile),
        sequence_log_likelihood=candidate.sequence_log_likelihood,
        embedding_log_likelihood=embedding_ll,
        embedding_weight=float(embedding_weight),
        joint_score=joint_score,
        rank=None,
        status=status,
        message=message,
    )


def _assign_ranks(rows: list[RerankRow]) -> list[RerankRow]:
    ranked = sorted(
        rows,
        key=lambda row: (
            row.family_id,
            row.joint_score is None,
            -(row.joint_score if row.joint_score is not None else -np.inf),
            row.candidate,
        ),
    )
    out: list[RerankRow] = []
    current_family: str | None = None
    rank = 0
    for row in ranked:
        if row.family_id != current_family:
            current_family = row.family_id
            rank = 0
        row_rank = None
        if row.joint_score is not None:
            rank += 1
            row_rank = rank
        out.append(
            RerankRow(
                family_id=row.family_id,
                candidate=row.candidate,
                model_tag=row.model_tag,
                treefile=row.treefile,
                sequence_log_likelihood=row.sequence_log_likelihood,
                embedding_log_likelihood=row.embedding_log_likelihood,
                embedding_weight=row.embedding_weight,
                joint_score=row.joint_score,
                rank=row_rank,
                status=row.status,
                message=row.message,
            )
        )
    return out
