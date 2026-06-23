from __future__ import annotations

import numpy as np
import pytest

# The benchmark module may not exist yet; skip tests if unavailable
pytest.importorskip("khopesh.benchmark")

from khopesh.benchmark import BenchmarkSuite, run_benchmark_suite, run_family_benchmark
from khopesh.distance import neighbor_joining
from khopesh.embeddings import angular_distance_matrix


def _make_synthetic_family(n_taxa: int, n_dims: int, seed: int, family_id: str = "synth"):
    """Create a synthetic family dict for benchmarking."""
    rng = np.random.default_rng(seed)
    emb = rng.standard_normal((n_taxa, n_dims))
    labels = [f"T{i}" for i in range(n_taxa)]
    # Build a reference tree from angular distances
    dm = angular_distance_matrix(emb)
    nj = neighbor_joining(dm, labels=labels)
    return {
        "embeddings": emb,
        "reference_tree": nj.tree,
        "labels": labels,
        "family_id": family_id,
    }


class TestBenchmarkSmoke:

    @pytest.mark.slow
    def test_synthetic_benchmark_valid_output(self):
        """
        Smoke test: generate synthetic embeddings, run benchmark,
        verify output structure.
        """
        families = [
            _make_synthetic_family(8, 10, seed=42, family_id="fam0"),
            _make_synthetic_family(8, 10, seed=43, family_id="fam1"),
        ]
        suite = run_benchmark_suite(
            families,
            run_geodesic=False,
            run_nw=False,
            n_quartet_samples=200,
        )
        assert isinstance(suite, BenchmarkSuite)
        assert len(suite.results) == 2

        for result in suite.results:
            assert result.n_seqs == 8
            assert result.embed_dim == 10
            assert len(result.nrf) > 0
            assert len(result.quartet_agreement) > 0

    @pytest.mark.slow
    def test_at_least_one_method_nrf_below_one(self):
        """At least one tree-building method should achieve nRF < 1.0."""
        families = [
            _make_synthetic_family(8, 15, seed=7 + i, family_id=f"fam{i}")
            for i in range(3)
        ]
        suite = run_benchmark_suite(
            families,
            run_geodesic=False,
            run_nw=False,
            n_quartet_samples=200,
        )
        best_nrf = min(
            nrf
            for result in suite.results
            for nrf in result.nrf.values()
        )
        assert best_nrf < 1.0, (
            f"Expected at least one method with nRF < 1.0, best was {best_nrf:.3f}"
        )
