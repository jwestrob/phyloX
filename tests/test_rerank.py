from __future__ import annotations

import csv
import json
import subprocess
import sys

import numpy as np

from khopesh.optimize import OUModelParameters
from khopesh.rerank import (
    rerank_family_candidates,
    write_rerank_csv,
    write_rerank_json,
)


def _write_family(root, family_id="EC000001"):
    family = root / family_id
    family.mkdir(parents=True)
    (family / "iqtree.treefile").write_text("(A:1,B:1);\n", encoding="utf-8")
    (family / "iqtree.iqtree").write_text(
        "Log-likelihood of the tree: -10.0 (s.e. 1.0)\n",
        encoding="utf-8",
    )
    (family / "iqtree_c20.treefile").write_text("(A:1,B:2);\n", encoding="utf-8")
    (family / "iqtree_c20.iqtree").write_text(
        "Log-likelihood of the tree: -12.0 (s.e. 1.0)\n",
        encoding="utf-8",
    )
    return family


def _write_artifact(path):
    np.savez(
        path,
        embeddings=np.array([[0.1, 0.2], [0.2, -0.1]], dtype=np.float32),
        labels=np.array(["A", "B"]),
        mask=np.ones((2, 2), dtype=bool),
        dim_to_partition=np.zeros(2, dtype=np.int64),
        model_name=np.array("esm2_test"),
        layer=np.array(1),
        representation=np.array("hidden_state"),
    )


def _params():
    return OUModelParameters(
        alpha_by_partition=np.array([1.0], dtype=np.float64),
        sigma2_by_partition=np.array([0.2], dtype=np.float64),
    )


def test_rerank_family_candidates_outputs_ranked_rows(tmp_path):
    family = _write_family(tmp_path)
    artifact = tmp_path / "EC000001.npz"
    _write_artifact(artifact)

    rows = rerank_family_candidates(family, artifact, _params(), embedding_weight=0.5)

    assert [row.rank for row in rows] == [1, 2]
    assert all(row.status == "ok" for row in rows)
    assert all(row.joint_score is not None for row in rows)
    assert rows[0].joint_score >= rows[1].joint_score


def test_rerank_family_candidates_reports_missing_embedding_artifact(tmp_path):
    family = _write_family(tmp_path)

    rows = rerank_family_candidates(family, None, _params())

    assert {row.status for row in rows} == {"missing_embedding_artifact"}
    assert all(row.joint_score is None for row in rows)


def test_write_rerank_outputs_are_stable(tmp_path):
    family = _write_family(tmp_path)
    artifact = tmp_path / "EC000001.npz"
    _write_artifact(artifact)
    rows = rerank_family_candidates(family, artifact, _params())
    csv_path = tmp_path / "out" / "rerank.csv"
    json_path = tmp_path / "out" / "rerank.json"

    write_rerank_csv(rows, csv_path)
    write_rerank_json(rows, json_path)

    with csv_path.open(encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    json_rows = json.loads(json_path.read_text(encoding="utf-8"))
    assert csv_rows[0]["family_id"] == "EC000001"
    assert json_rows[0]["family_id"] == "EC000001"


def test_cli_rerank_help_exits_zero():
    result = subprocess.run(
        [sys.executable, "-m", "khopesh.cli", "rerank", "--help"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0
    assert "--families-root" in result.stdout
