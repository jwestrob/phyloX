from .data import (
    ConcatenatedEmbeddings,
    concatenate_partition_embeddings,
    compute_partition_weights,
    partition_indices,
    partition_presence_from_mask,
    partition_weights_from_mapping,
    split_concatenated_embeddings,
)
from .distance import (
    NeighborJoiningResult,
    masked_euclidean_distance_matrix,
    neighbor_joining,
    repair_infinite_distances,
)
from .embeddings import (
    angular_distance_matrix,
    cosine_distance_matrix,
    euclidean_distance_matrix,
    load_embeddings,
)
from .geodesic import (
    GeodesicResult,
    build_knn_graph,
    find_min_connected_k,
    geodesic_distances,
    geodesic_distances_multi_k,
)
from .mantel import mantel_test
from .metrics import (
    all_quartet_agreement,
    bipartition_splits,
    rf_distance,
    sampled_quartet_agreement,
)
from .preprocess import (
    PartitionWhitening,
    WhiteningResult,
    coverage_noise_scale,
    preprocess_embeddings,
    regress_out_confounders,
    zca_whiten_global,
    zca_whiten_partitions,
)
from .tree import PhyloTree, RootedTree, pairwise_leaf_distances, to_newick
from .embedding_likelihood import (
    EmbeddingLikelihoodScorer,
    TaxonLabelMismatchError,
    score_labeled_embeddings,
)
from .embedding_artifacts import (
    EmbeddingArtifact,
    EmbeddingArtifactError,
    load_embedding_artifact,
    validate_embedding_artifact,
)
from .candidate_discovery import (
    CandidateTreeArtifact,
    FamilyCandidateArtifacts,
    discover_ensembl_candidate_artifacts,
    discover_family_candidates,
)
from .rerank import (
    RerankRow,
    rerank_families,
    rerank_family_candidates,
    write_rerank_csv,
    write_rerank_json,
)
from .rogue_diagnostics import (
    TaxonInfluence,
    TaxonMismatchDiagnostic,
    diagnose_labeled_tree_artifact_mismatch,
    diagnose_taxon_mismatch,
    leave_one_taxon_embedding_influence,
)
from .dimension_diagnostics import (
    DimensionDiagnostics,
    DimensionSummary,
    PartitionSummary,
    summarize_embedding_dimensions,
)
from .pipeline import KhopeshConfig, KhopeshResult, infer_tree

_BENCHMARK_EXPORTS = {
    "BenchmarkSuite",
    "FamilyBenchmarkResult",
    "run_benchmark_suite",
    "run_family_benchmark",
}


def __getattr__(name: str):
    if name in _BENCHMARK_EXPORTS:
        from . import benchmark

        value = getattr(benchmark, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'khopesh' has no attribute {name!r}")

__all__ = [
    "BenchmarkSuite",
    "ConcatenatedEmbeddings",
    "FamilyBenchmarkResult",
    "GeodesicResult",
    "KhopeshConfig",
    "KhopeshResult",
    "NeighborJoiningResult",
    "PartitionWhitening",
    "PhyloTree",
    "RootedTree",
    "WhiteningResult",
    "all_quartet_agreement",
    "angular_distance_matrix",
    "bipartition_splits",
    "build_knn_graph",
    "CandidateTreeArtifact",
    "compute_partition_weights",
    "concatenate_partition_embeddings",
    "cosine_distance_matrix",
    "coverage_noise_scale",
    "euclidean_distance_matrix",
    "EmbeddingLikelihoodScorer",
    "EmbeddingArtifact",
    "EmbeddingArtifactError",
    "FamilyCandidateArtifacts",
    "find_min_connected_k",
    "geodesic_distances",
    "geodesic_distances_multi_k",
    "infer_tree",
    "load_embeddings",
    "load_embedding_artifact",
    "mantel_test",
    "masked_euclidean_distance_matrix",
    "neighbor_joining",
    "pairwise_leaf_distances",
    "partition_indices",
    "partition_presence_from_mask",
    "partition_weights_from_mapping",
    "preprocess_embeddings",
    "regress_out_confounders",
    "repair_infinite_distances",
    "discover_ensembl_candidate_artifacts",
    "discover_family_candidates",
    "DimensionDiagnostics",
    "DimensionSummary",
    "rf_distance",
    "PartitionSummary",
    "RerankRow",
    "rerank_families",
    "rerank_family_candidates",
    "run_benchmark_suite",
    "run_family_benchmark",
    "sampled_quartet_agreement",
    "score_labeled_embeddings",
    "split_concatenated_embeddings",
    "summarize_embedding_dimensions",
    "TaxonLabelMismatchError",
    "TaxonInfluence",
    "TaxonMismatchDiagnostic",
    "to_newick",
    "validate_embedding_artifact",
    "write_rerank_csv",
    "write_rerank_json",
    "diagnose_labeled_tree_artifact_mismatch",
    "diagnose_taxon_mismatch",
    "leave_one_taxon_embedding_influence",
    "zca_whiten_global",
    "zca_whiten_partitions",
]
