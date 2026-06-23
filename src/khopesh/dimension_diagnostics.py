from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .embedding_artifacts import EmbeddingArtifact


@dataclass(frozen=True)
class DimensionSummary:
    dim: int
    partition: int
    observed_count: int
    coverage_fraction: float
    mean: float | None
    variance: float | None
    iqr: float | None
    min_value: float | None
    max_value: float | None


@dataclass(frozen=True)
class PartitionSummary:
    partition: int
    n_dims: int
    mean_coverage_fraction: float
    mean_variance: float | None
    median_variance: float | None
    max_variance: float | None


@dataclass(frozen=True)
class DimensionDiagnostics:
    n_taxa: int
    n_dims: int
    dimensions: tuple[DimensionSummary, ...]
    partitions: tuple[PartitionSummary, ...]

    @property
    def high_variance_dimensions(self) -> tuple[DimensionSummary, ...]:
        return tuple(
            sorted(
                [item for item in self.dimensions if item.variance is not None],
                key=lambda item: (-(item.variance or 0.0), item.dim),
            )
        )


def summarize_embedding_dimensions(artifact: EmbeddingArtifact) -> DimensionDiagnostics:
    embeddings = np.asarray(artifact.embeddings, dtype=np.float64)
    mask = np.asarray(artifact.mask, dtype=bool)
    dim_to_partition = np.asarray(artifact.dim_to_partition, dtype=np.int64)
    n_taxa, n_dims = embeddings.shape

    dimension_rows = tuple(
        _summarize_dimension(
            dim=dim,
            partition=int(dim_to_partition[dim]),
            values=embeddings[:, dim],
            observed=mask[:, dim],
            n_taxa=n_taxa,
        )
        for dim in range(n_dims)
    )
    partition_rows = tuple(
        _summarize_partition(partition, dimension_rows)
        for partition in sorted(set(int(item) for item in dim_to_partition.tolist()))
    )
    return DimensionDiagnostics(
        n_taxa=n_taxa,
        n_dims=n_dims,
        dimensions=dimension_rows,
        partitions=partition_rows,
    )


def _summarize_dimension(
    *,
    dim: int,
    partition: int,
    values: np.ndarray,
    observed: np.ndarray,
    n_taxa: int,
) -> DimensionSummary:
    observed_values = values[observed]
    observed_count = int(observed_values.size)
    if observed_count == 0:
        return DimensionSummary(
            dim=dim,
            partition=partition,
            observed_count=0,
            coverage_fraction=0.0,
            mean=None,
            variance=None,
            iqr=None,
            min_value=None,
            max_value=None,
        )
    q25, q75 = np.percentile(observed_values, [25, 75])
    variance = float(np.var(observed_values, ddof=1)) if observed_count > 1 else 0.0
    return DimensionSummary(
        dim=dim,
        partition=partition,
        observed_count=observed_count,
        coverage_fraction=float(observed_count / n_taxa),
        mean=float(np.mean(observed_values)),
        variance=variance,
        iqr=float(q75 - q25),
        min_value=float(np.min(observed_values)),
        max_value=float(np.max(observed_values)),
    )


def _summarize_partition(
    partition: int,
    dimensions: tuple[DimensionSummary, ...],
) -> PartitionSummary:
    part_dims = [item for item in dimensions if item.partition == partition]
    variances = np.asarray(
        [item.variance for item in part_dims if item.variance is not None],
        dtype=np.float64,
    )
    coverage = np.asarray([item.coverage_fraction for item in part_dims], dtype=np.float64)
    return PartitionSummary(
        partition=partition,
        n_dims=len(part_dims),
        mean_coverage_fraction=float(np.mean(coverage)) if coverage.size else 0.0,
        mean_variance=None if variances.size == 0 else float(np.mean(variances)),
        median_variance=None if variances.size == 0 else float(np.median(variances)),
        max_variance=None if variances.size == 0 else float(np.max(variances)),
    )
