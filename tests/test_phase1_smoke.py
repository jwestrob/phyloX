from __future__ import annotations

import csv
import json
import subprocess
import sys

import numpy as np


def test_phase1_rerank_cli_smoke_on_narrow_fixture(tmp_path):
    families_root = tmp_path / "families"
    artifacts_dir = tmp_path / "artifacts"
    out_dir = tmp_path / "out"
    family_dir = families_root / "EC_SMOKE"
    family_dir.mkdir(parents=True)
    artifacts_dir.mkdir()

    (family_dir / "iqtree.treefile").write_text("(A:1,B:1);\n", encoding="utf-8")
    (family_dir / "iqtree.iqtree").write_text(
        "Model of substitution: LG+G4\n"
        "Log-likelihood of the tree: -10.0 (s.e. 1.0)\n",
        encoding="utf-8",
    )
    np.savez(
        artifacts_dir / "EC_SMOKE.npz",
        embeddings=np.array([[0.1, 0.2], [0.2, -0.1]], dtype=np.float32),
        labels=np.array(["A", "B"]),
        mask=np.ones((2, 2), dtype=bool),
        dim_to_partition=np.zeros(2, dtype=np.int64),
        model_name=np.array("esm2_test"),
        layer=np.array(1),
        representation=np.array("hidden_state"),
    )

    csv_path = out_dir / "rerank.csv"
    json_path = out_dir / "rerank.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "khopesh.cli",
            "rerank",
            "--families-root",
            str(families_root),
            "--embedding-artifacts-dir",
            str(artifacts_dir),
            "--out-csv",
            str(csv_path),
            "--out-json",
            str(json_path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr
    assert csv_path.exists()
    assert json_path.exists()
    with csv_path.open(encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    json_rows = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(csv_rows) == 1
    assert csv_rows[0]["family_id"] == "EC_SMOKE"
    assert csv_rows[0]["status"] == "ok"
    assert json_rows[0]["rank"] == 1
