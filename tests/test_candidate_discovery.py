from __future__ import annotations

from khopesh.candidate_discovery import (
    discover_ensembl_candidate_artifacts,
    discover_family_candidates,
)


def test_discover_family_candidates_parses_iqtree_metadata(tmp_path):
    family = tmp_path / "EC000001"
    family.mkdir()
    (family / "iqtree.treefile").write_text("(A:1,B:1);\n", encoding="utf-8")
    (family / "iqtree.iqtree").write_text(
        "\n".join(
            [
                "Model of substitution: LG+G4",
                "Log-likelihood of the tree: -123.456 (s.e. 7.89)",
            ]
        ),
        encoding="utf-8",
    )
    (family / "iqtree_esm20.treefile").write_text("(A:1,B:2);\n", encoding="utf-8")
    (family / "iqtree_esm20.log").write_text(
        "Optimal log-likelihood: -222.0\nBEST SCORE FOUND : -111.5\n",
        encoding="utf-8",
    )

    discovered = discover_family_candidates(family)

    assert discovered.family_id == "EC000001"
    assert [candidate.prefix for candidate in discovered.candidates] == [
        "iqtree",
        "iqtree_esm20",
    ]
    standard, esm20 = discovered.candidates
    assert standard.model_tag == "standard"
    assert standard.sequence_log_likelihood == -123.456
    assert standard.substitution_model == "LG+G4"
    assert standard.has_sequence_likelihood is True
    assert esm20.model_tag == "esm20"
    assert esm20.sequence_log_likelihood == -111.5
    assert esm20.iqtree_file is None


def test_discover_family_candidates_does_not_fabricate_missing_likelihood(tmp_path):
    family = tmp_path / "EC000002"
    family.mkdir()
    (family / "iqtree_c20.treefile").write_text("(A:1,B:1);\n", encoding="utf-8")

    discovered = discover_family_candidates(family)

    assert len(discovered.candidates) == 1
    candidate = discovered.candidates[0]
    assert candidate.model_tag == "c20"
    assert candidate.sequence_log_likelihood is None
    assert candidate.has_sequence_likelihood is False


def test_discover_ensembl_candidate_artifacts_is_deterministic(tmp_path):
    root = tmp_path / "families"
    root.mkdir()
    for family_id in ("EC000010", "EC000001"):
        family = root / family_id
        family.mkdir()
        (family / "iqtree.treefile").write_text("(A:1,B:1);\n", encoding="utf-8")

    discovered = discover_ensembl_candidate_artifacts(root)

    assert [family.family_id for family in discovered] == ["EC000001", "EC000010"]
