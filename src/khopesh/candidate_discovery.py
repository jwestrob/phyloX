from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re


_TREE_LL_RE = re.compile(r"Log-likelihood of the tree:\s+([-+0-9.eE]+)")
_BEST_SCORE_RE = re.compile(r"BEST SCORE FOUND\s*:\s*([-+0-9.eE]+)")
_OPTIMAL_LL_RE = re.compile(r"Optimal log-likelihood:\s+([-+0-9.eE]+)")
_MODEL_RE = re.compile(r"Model of substitution:\s+(.+)")


@dataclass(frozen=True)
class CandidateTreeArtifact:
    family_id: str
    prefix: str
    model_tag: str
    treefile: Path
    iqtree_file: Path | None
    log_file: Path | None
    sequence_log_likelihood: float | None
    substitution_model: str | None

    @property
    def has_sequence_likelihood(self) -> bool:
        return self.sequence_log_likelihood is not None


@dataclass(frozen=True)
class FamilyCandidateArtifacts:
    family_id: str
    family_dir: Path
    candidates: tuple[CandidateTreeArtifact, ...]

    @property
    def has_candidates(self) -> bool:
        return bool(self.candidates)


def discover_family_candidates(family_dir: str | Path) -> FamilyCandidateArtifacts:
    """Discover existing candidate tree and IQ-TREE artifacts in one family dir."""
    path = Path(family_dir)
    family_id = path.name
    candidates: list[CandidateTreeArtifact] = []
    for treefile in sorted(path.glob("*.treefile"), key=lambda p: p.name):
        prefix = treefile.name[: -len(".treefile")]
        iqtree_file = _existing_or_none(path / f"{prefix}.iqtree")
        log_file = _existing_or_none(path / f"{prefix}.log")
        likelihood, model = _parse_iqtree_metadata(iqtree_file, log_file)
        candidates.append(
            CandidateTreeArtifact(
                family_id=family_id,
                prefix=prefix,
                model_tag=_model_tag_from_prefix(prefix),
                treefile=treefile,
                iqtree_file=iqtree_file,
                log_file=log_file,
                sequence_log_likelihood=likelihood,
                substitution_model=model,
            )
        )
    return FamilyCandidateArtifacts(
        family_id=family_id,
        family_dir=path,
        candidates=tuple(candidates),
    )


def discover_ensembl_candidate_artifacts(
    families_root: str | Path,
) -> tuple[FamilyCandidateArtifacts, ...]:
    """Discover candidate artifacts below an Ensembl Compara families root."""
    root = Path(families_root)
    families = [path for path in root.iterdir() if path.is_dir()]
    return tuple(discover_family_candidates(path) for path in sorted(families))


def _existing_or_none(path: Path) -> Path | None:
    return path if path.exists() else None


def _model_tag_from_prefix(prefix: str) -> str:
    if prefix == "iqtree":
        return "standard"
    if prefix.startswith("iqtree_"):
        return prefix[len("iqtree_") :]
    return prefix


def _parse_iqtree_metadata(
    iqtree_file: Path | None,
    log_file: Path | None,
) -> tuple[float | None, str | None]:
    likelihood: float | None = None
    model: str | None = None

    if iqtree_file is not None:
        text = iqtree_file.read_text(encoding="utf-8", errors="replace")
        likelihood = _first_float_match(_TREE_LL_RE, text)
        model = _first_text_match(_MODEL_RE, text)

    if likelihood is None and log_file is not None:
        text = log_file.read_text(encoding="utf-8", errors="replace")
        likelihood = (
            _last_float_match(_BEST_SCORE_RE, text)
            or _last_float_match(_OPTIMAL_LL_RE, text)
            or _last_float_match(_TREE_LL_RE, text)
        )
    return likelihood, model


def _first_float_match(pattern: re.Pattern[str], text: str) -> float | None:
    match = pattern.search(text)
    if match is None:
        return None
    return float(match.group(1))


def _last_float_match(pattern: re.Pattern[str], text: str) -> float | None:
    matches = pattern.findall(text)
    if not matches:
        return None
    return float(matches[-1])


def _first_text_match(pattern: re.Pattern[str], text: str) -> str | None:
    match = pattern.search(text)
    if match is None:
        return None
    return match.group(1).strip()
