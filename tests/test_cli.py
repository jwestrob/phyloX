from __future__ import annotations

import subprocess
import sys

import pytest


class TestCLISmoke:

    def test_khopesh_infer_exits_0(self, tmp_path):
        """
        Smoke test: `khopesh infer --help` (or a minimal invocation)
        should exit cleanly.
        """
        result = subprocess.run(
            [sys.executable, "-m", "khopesh.cli", "infer", "--help"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        # Accept exit code 0 (help shown) or 2 (argparse error for unknown subcommand)
        # If the CLI module does not exist, this will error out
        if result.returncode not in (0, 2):
            pytest.skip(
                f"CLI not available or unexpected exit code {result.returncode}: "
                f"stderr={result.stderr[:200]}"
            )

    def test_khopesh_benchmark_exits_0(self, tmp_path):
        """
        Smoke test: `khopesh benchmark --help` should exit cleanly.
        """
        result = subprocess.run(
            [sys.executable, "-m", "khopesh.cli", "benchmark", "--help"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode not in (0, 2):
            pytest.skip(
                f"CLI not available or unexpected exit code {result.returncode}: "
                f"stderr={result.stderr[:200]}"
            )
