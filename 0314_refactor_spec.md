# CLAUDE.md — phyloX Rebuild Spec

## Mission

Rebuild phyloX from a failed OU-likelihood phylogeny tool into a **geodesic phylogeny benchmark**: does Isomap-style shortest-path distance on pLM embedding KNN graphs produce better phylogenetic trees than raw cosine/euclidean distance → NJ?

This is a methods benchmark first, potential tool second. The core hypothesis: for divergent protein families (twilight zone and below), geodesic distances on the embedding manifold recover phylogeny better than naive distances, because they respect the manifold's curvature.

## Execution Strategy

**Use subagents aggressively.** The tasks below are designed for maximum parallelism. Launch subagents for independent workstreams and only serialize where there are real dependencies. Limits are 2x this week — use them.

Suggested subagent topology:
- **Subagent 1 (Cleanup + Scaffold)**: Delete dead files, restructure package, update pyproject.toml
- **Subagent 2 (Geodesic Core)**: Implement KNN graph builder, geodesic distance computation, manifold utilities — can start as soon as Subagent 1 has committed the scaffold
- **Subagent 3 (Benchmark Pipeline)**: Implement the benchmark runner, CLI, result aggregation, plotting — depends on Subagent 2's geodesic module
- **Subagent 4 (Tests)**: Write tests for all new modules — can start in parallel with Subagent 2, testing against known fixtures

Subagents 2 and 4 can run concurrently if 4 writes test stubs/fixtures first and fills in assertions as modules land.

---

## Phase 0: Cleanup

### Delete these files entirely — they are OU-specific and not salvageable:

```
rm src/phylox/ou_likelihood.py
rm src/phylox/optimize.py
rm src/phylox/search.py
rm src/phylox/robust.py
rm src/phylox/gpu.py
rm src/phylox/pipeline.py
rm src/phylox/cli.py
rm src/phylox/simulate.py
rm src/phylox/benchmark.py
rm benchmarks/scale_benchmark.py
rm -rf docs/planning/handoffs/
rm docs/planning/TASK_BOARD.md
rm docs/planning/ROADMAP.md
rm docs/planning/OWNERSHIP.md
rm docs/planning/HANDOFF_TEMPLATE.md
rm docs/planning/README.md
```

### Delete all existing tests — they test the OU pipeline:

```
rm tests/test_ou_likelihood.py
rm tests/test_distance_and_nj.py
rm tests/test_data_and_preprocess.py
rm tests/test_ou_rates_gamma.py
rm tests/test_optimize_and_search.py
rm tests/test_pipeline_and_metrics.py
rm tests/test_robust_and_gpu.py
rm tests/test_benchmark.py
```

Delete any other `test_*.py` files in `tests/`.

### Keep these files (salvageable infrastructure):

- `src/phylox/tree.py` — PhyloTree, RootedTree, Newick export, pairwise_leaf_distances. **Keep as-is.**
- `src/phylox/distance.py` — neighbor_joining, masked_euclidean_distance_matrix, repair_infinite_distances. **Keep as-is.**
- `src/phylox/metrics.py` — rf_distance, bipartition_splits, quartet agreement. **Keep as-is.**
- `src/phylox/data.py` — partition handling, concatenation, masking. **Keep as-is.**
- `src/phylox/preprocess.py` — confounder regression, ZCA whitening. **Keep but may not be used in v1; it's there if needed.**

### Rewrite from scratch:

- `src/phylox/__init__.py` — new public API reflecting the rebuilt package
- `pyproject.toml` — updated deps, entry points, description
- `README.md` — new readme for the geodesic benchmark tool

---

## Phase 1: New Modules

### 1A. `src/phylox/embeddings.py` — Embedding I/O and distance matrices

Responsible for loading embeddings and computing pairwise distance matrices in multiple metrics.

```python
def cosine_distance_matrix(embeddings: np.ndarray) -> np.ndarray:
    """
    Pairwise cosine distance: 1 - cosine_similarity.
    Input: (N, D) float array.
    Output: (N, N) symmetric distance matrix.
    Clamp similarities to [-1, 1] before computing.
    """

def angular_distance_matrix(embeddings: np.ndarray) -> np.ndarray:
    """
    Pairwise angular distance: arccos(cosine_similarity).
    Clamp cosine similarities to [-1+eps, 1-eps] before arccos.
    """

def euclidean_distance_matrix(embeddings: np.ndarray) -> np.ndarray:
    """
    Pairwise L2 distance. Use scipy.spatial.distance.pdist + squareform for efficiency.
    """

def load_embeddings(path: str) -> tuple[np.ndarray, list[str] | None]:
    """
    Load embeddings from .npy, .npz, .pt, or .pkl.
    For .npz, expect key 'embeddings' and optional key 'labels'.
    For .pt, load tensor and convert to numpy.
    Returns (embeddings_array, optional_labels).
    """
```

### 1B. `src/phylox/geodesic.py` — KNN graph construction and geodesic distances

This is the core new module. Implements the Isomap-style manifold distance computation from the Goodfire paper.

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class GeodesicResult:
    """Result of geodesic distance computation on a KNN graph."""
    geodesic_distances: np.ndarray       # (N, N) all-pairs shortest path distances
    knn_graph: scipy.sparse.csr_matrix   # the KNN graph used
    k: int                               # K value used
    is_connected: bool                   # whether the graph was connected at this K
    n_components: int                    # number of connected components


def build_knn_graph(
    distance_matrix: np.ndarray,
    k: int,
    symmetrize: str = "union",  # "union" or "mutual"
) -> scipy.sparse.csr_matrix:
    """
    Build a K-nearest neighbor graph from a precomputed distance matrix.
    
    Args:
        distance_matrix: (N, N) pairwise distances (angular, cosine, or euclidean)
        k: number of neighbors
        symmetrize: 
            "union" — edge exists if EITHER node has the other in its K neighborhood (standard)
            "mutual" — edge exists only if BOTH nodes have each other (more conservative)
    
    Returns:
        Sparse weighted adjacency matrix where edge weights are the original distances.
    
    Use sklearn.neighbors.kneighbors_graph with metric='precomputed' and mode='distance',
    then symmetrize. For "union" symmetrization, take element-wise minimum of A and A.T
    for entries where both are nonzero, and the nonzero value where only one is nonzero.
    For "mutual", only keep edges where both A[i,j] and A[j,i] are nonzero.
    """

def find_min_connected_k(
    distance_matrix: np.ndarray,
    k_min: int = 1,
    k_max: int | None = None,
    symmetrize: str = "union",
) -> int:
    """
    Binary search for the minimum K that yields a connected KNN graph.
    Default k_max is N-1.
    Uses scipy.sparse.csgraph.connected_components to check connectivity.
    """

def geodesic_distances(
    distance_matrix: np.ndarray,
    k: int | None = None,
    symmetrize: str = "union",
    method: str = "D",  # "D" for Dijkstra, "FW" for Floyd-Warshall
) -> GeodesicResult:
    """
    Compute all-pairs geodesic (shortest-path) distances on a KNN graph.
    
    If k is None, use find_min_connected_k to determine it automatically.
    
    Uses scipy.sparse.csgraph.shortest_path.
    
    If the graph is disconnected at the given K, distances between components are np.inf.
    """

def geodesic_distances_multi_k(
    distance_matrix: np.ndarray,
    k_values: list[int],
    symmetrize: str = "union",
) -> dict[int, GeodesicResult]:
    """
    Compute geodesic distances for multiple K values. For the benchmark sweep.
    """
```

### 1C. `src/phylox/benchmark.py` — Benchmark runner

The main benchmark pipeline. Takes a directory of protein family data and runs the full comparison.

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class FamilyBenchmarkResult:
    """Results for a single protein family."""
    family_id: str
    n_seqs: int
    embed_dim: int
    mean_pairwise_identity: float  # from alignment, if available
    min_pairwise_identity: float
    max_pairwise_identity: float
    tree_diameter: float           # max patristic distance in reference tree
    min_connected_k: int
    
    # Per-method results: keys are method names like "cosine_nj", "geodesic_k10_nj", etc.
    nrf: dict[str, float]          # normalized Robinson-Foulds vs reference
    wrf: dict[str, float]          # weighted RF vs reference (if meaningful)
    mantel_pearson: dict[str, float]   # Pearson r of distance matrix vs patristic distances
    mantel_spearman: dict[str, float]  # Spearman rho
    quartet_agreement: dict[str, float] # quartet agreement vs reference tree


@dataclass(frozen=True) 
class BenchmarkSuite:
    """Aggregated benchmark results."""
    results: list[FamilyBenchmarkResult]
    
    def to_dataframe(self) -> "pd.DataFrame":
        """Flatten to a pandas DataFrame for analysis."""
    
    def summary(self) -> dict:
        """Aggregate win/loss/tie counts, stratified by identity bins."""


def run_family_benchmark(
    embeddings: np.ndarray,
    reference_tree: PhyloTree,
    labels: list[str] | None = None,
    alignment_distances: np.ndarray | None = None,
    family_id: str = "unknown",
    mean_pairwise_identity: float | None = None,
    min_pairwise_identity: float | None = None,
    max_pairwise_identity: float | None = None,
    k_values: list[int] | None = None,
    distance_metrics: list[str] | None = None,  # ["cosine", "angular", "euclidean"]
    symmetrize: str = "union",
    n_quartet_samples: int = 10000,
) -> FamilyBenchmarkResult:
    """
    Run the full benchmark for a single protein family.
    
    Pipeline per family:
    1. Compute cosine, angular, and euclidean distance matrices from embeddings.
    2. For each distance metric:
       a. Build NJ tree from raw distances → "cosine_nj", "angular_nj", "euclidean_nj"
       b. For each K in k_values (plus min_connected_k):
          - Compute geodesic distances on KNN graph
          - Build NJ tree from geodesic distances → "geodesic_{metric}_k{K}_nj"
    3. Optionally: build NJ tree from alignment distances → "alignment_nj"
    4. Compare all inferred trees to reference_tree using RF, quartet, Mantel.
    5. Return FamilyBenchmarkResult.
    
    Default k_values: [5, 10, 15, 20, 25, 30, 50, min_connected_k]
    Default distance_metrics: ["angular"] (this is what the Goodfire paper used)
    """

def run_benchmark_suite(
    families: list[dict],
    n_workers: int = 1,
    **kwargs,
) -> BenchmarkSuite:
    """
    Run benchmark across many families in parallel.
    
    Each dict in families must have:
        - "embeddings": np.ndarray (N, D)
        - "reference_tree": PhyloTree
    Optional keys:
        - "labels": list[str]
        - "alignment_distances": np.ndarray
        - "family_id": str
        - "mean_pairwise_identity": float
        - etc.
    
    Uses joblib or multiprocessing for parallelism.
    """
```

### 1D. `src/phylox/mantel.py` — Mantel test

```python
def mantel_test(
    dist_a: np.ndarray,
    dist_b: np.ndarray,
    method: str = "pearson",  # "pearson" or "spearman"
    permutations: int = 0,     # 0 = no permutation test, just correlation
) -> tuple[float, float | None]:
    """
    Mantel test: correlation between two distance matrices.
    
    Extracts upper triangle, computes Pearson or Spearman correlation.
    If permutations > 0, returns p-value from permutation test.
    Returns (correlation, p_value_or_None).
    """
```

### 1E. `src/phylox/plotting.py` — Benchmark visualization

```python
def plot_geodesic_vs_cosine_rf(results: BenchmarkSuite, out_path: str) -> None:
    """
    Histogram + violin of nrf_cosine - nrf_geodesic (positive = geodesic wins).
    """

def plot_identity_stratified(results: BenchmarkSuite, out_path: str) -> None:
    """
    Stratify by mean_pairwise_identity bins: >60%, 40-60%, 20-40%, <20%.
    Box/violin plots of RF difference per bin.
    """

def plot_divergence_vs_advantage(results: BenchmarkSuite, out_path: str) -> None:
    """
    Scatter: mean_pairwise_identity (x) vs nrf_geodesic - nrf_cosine (y).
    """

def plot_k_sensitivity(results: BenchmarkSuite, out_path: str, n_sample: int = 20) -> None:
    """
    Line plot: K value (x) vs nrf for a sample of families.
    """

def plot_n_seqs_vs_optimal_k(results: BenchmarkSuite, out_path: str) -> None:
    """
    Scatter: n_seqs (x) vs min_connected_k (y). Is there a scaling rule?
    """

def plot_mantel_comparison(results: BenchmarkSuite, out_path: str) -> None:
    """
    Scatter: mantel_pearson for cosine (x) vs geodesic (y). Points above diagonal = geodesic wins.
    """
```

### 1F. `src/phylox/cli.py` — New CLI

Two commands:

```
phylox-benchmark     # run benchmark on a directory of families
phylox-geodesic-nj   # one-shot: embeddings in, geodesic NJ tree out
```

**`phylox-benchmark`**:
```
--input-dir DIR        # directory of .npz files, one per family
--output-dir DIR       # where to write results
--k-values 5,10,15,20,25,30,50
--distance-metric angular
--symmetrize union
--n-workers 4
--n-quartet-samples 10000
```

Each .npz file in input-dir should contain:
- `embeddings`: (N, D) float
- `reference_tree_newick`: string (Newick format) — the ground truth tree
- Optional: `alignment_distances`: (N, N) float
- Optional: `labels`: (N,) string
- Optional: `mean_pairwise_identity`: scalar float
- Optional: `min_pairwise_identity`: scalar float
- Optional: `max_pairwise_identity`: scalar float

**`phylox-geodesic-nj`**:
```
--embeddings FILE      # .npy or .npz with embeddings
--out-newick FILE      # output tree
--k INT                # optional; auto-detect if omitted
--distance-metric angular
--symmetrize union
--labels FILE          # optional, one label per line
```

---

## Phase 2: Rewrite package files

### `src/phylox/__init__.py`

Export only the modules that exist post-cleanup:
- From `tree`: PhyloTree, RootedTree, to_newick, pairwise_leaf_distances
- From `distance`: neighbor_joining, masked_euclidean_distance_matrix, repair_infinite_distances
- From `metrics`: rf_distance, bipartition_splits, sampled_quartet_agreement, all_quartet_agreement
- From `data`: ConcatenatedEmbeddings, concatenate_partition_embeddings, partition_indices, etc.
- From `embeddings`: cosine_distance_matrix, angular_distance_matrix, euclidean_distance_matrix, load_embeddings
- From `geodesic`: GeodesicResult, build_knn_graph, find_min_connected_k, geodesic_distances, geodesic_distances_multi_k
- From `mantel`: mantel_test
- From `benchmark`: FamilyBenchmarkResult, BenchmarkSuite, run_family_benchmark, run_benchmark_suite

### `pyproject.toml`

Update:
- Description: "Geodesic phylogeny benchmark: alignment-free tree inference from protein language model embeddings"
- Dependencies: numpy, scipy, scikit-learn, scikit-bio (for NJ if you want, though we already have our own), matplotlib, seaborn, pandas, tqdm, joblib
- Optional deps: dendropy, ete3 (for weighted RF), torch (for loading .pt embeddings)
- Entry points:
  - `phylox-benchmark = phylox.cli:benchmark_main`
  - `phylox-geodesic-nj = phylox.cli:geodesic_nj_main`

Remove all OU/GPU-related deps and entry points.

### `README.md`

New readme. Quick start, what this tool does, expected input format, example commands.

---

## Phase 3: Tests

### `tests/test_tree.py`
- PhyloTree construction, rooting, Newick round-trip
- pairwise_leaf_distances correctness on a known small tree

### `tests/test_distance.py`
- NJ on a known distance matrix recovers expected topology
- masked_euclidean_distance_matrix handles missing data correctly
- repair_infinite_distances fills +inf entries

### `tests/test_metrics.py`
- RF distance: identical trees → 0, known different trees → expected value
- Quartet agreement: identical trees → 1.0

### `tests/test_embeddings.py`
- cosine_distance_matrix: unit vectors at known angles → expected distances
- angular_distance_matrix: verify arccos relationship
- Symmetry, diagonal = 0, triangle inequality

### `tests/test_geodesic.py` — **This is the critical test file**
- **Small manifold test**: Create points on a known curved manifold (e.g., a semicircle in 2D embedded in 3D). Two points at opposite ends of the semicircle have small Euclidean distance but large geodesic distance. Verify that geodesic distance >> Euclidean distance for these points.
- **Linear embedding test**: Points on a line in high-D space. Geodesic and Euclidean distances should be approximately proportional.
- **K sensitivity**: Same point set, verify that increasing K monotonically decreases geodesic distances (shorter paths become available).
- **find_min_connected_k**: Known disconnected configuration → verify it finds the right K.
- **Symmetry and non-negativity of geodesic distance matrix.**

### `tests/test_mantel.py`
- Identical matrices → correlation 1.0
- Independent random matrices → correlation ≈ 0
- Known correlation between two constructed matrices

### `tests/test_benchmark.py`
- Smoke test: generate synthetic embeddings from a known tree (just add Gaussian noise to leaf positions computed from patristic distances), run full benchmark, verify output structure.
- Verify that at least one method produces RF < 1.0 (sanity).

### `tests/test_cli.py`
- CLI smoke tests via subprocess: verify exit code 0 and output files exist.

---

## Implementation Notes

### Dependencies to use
- `scipy.sparse.csgraph.shortest_path` for all-pairs shortest paths
- `scipy.sparse.csgraph.connected_components` for connectivity checks
- `sklearn.neighbors.kneighbors_graph` for KNN graph construction from precomputed distances
- `scipy.spatial.distance.pdist` + `squareform` for efficient pairwise distances
- `scipy.stats.pearsonr` / `spearmanr` for Mantel test correlations
- `joblib.Parallel` for benchmark parallelism

### Numerical stability
- Clamp cosine similarities to `[-1 + 1e-10, 1 - 1e-10]` before `arccos`
- Handle edge cases: families with < 4 sequences (skip), identical embeddings (deduplicate), disconnected KNN graphs (report, don't crash)

### Memory considerations
- For families with N > 5000, the all-pairs shortest path matrix is ~200MB. Flag these in results but don't skip them by default.
- For N > 10000, consider warning and offering subsample option.

### Performance
- Each family is independent. Use joblib with `n_workers` processes.
- Within a family, the K sweep is also parallelizable (each K produces an independent graph + geodesic computation), but this is lower priority.

---

## What success looks like

After all phases are complete:
1. `pytest -q` passes all tests.
2. `phylox-geodesic-nj --embeddings test.npy --out-newick out.nwk` produces a valid Newick tree.
3. `phylox-benchmark --input-dir families/ --output-dir results/` produces:
   - `results/per_family.parquet` — one row per family per method per K
   - `results/summary.json` — aggregate statistics
   - `results/plots/` — all visualization PNGs
4. The synthetic manifold test in `test_geodesic.py` demonstrates that geodesic distance captures manifold structure that Euclidean distance misses.

---

## What NOT to do

- Do NOT implement any evolutionary model (OU, Brownian motion, or otherwise). This is a distance-based benchmark, not a model-based inference tool.
- Do NOT use reference trees to guide any step of tree construction. Reference trees are ONLY used for evaluation (RF, Mantel, quartet comparison). The inferred trees come purely from NJ on distance matrices computed from embeddings.
- Do NOT over-engineer. The geodesic module is ~100 lines of scipy calls. The benchmark runner is a loop. Keep it simple.
- Do NOT keep any file from the old OU pipeline that isn't explicitly listed in the "Keep" section above.
