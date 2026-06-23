# CLAUDE.md — Khopesh

## What This Is

Khopesh is an alignment-free phylogenetic inference tool that operates in protein language model embedding space. It has two complementary modes:

1. **Distance-based**: Compute pairwise distances from embeddings (cosine, geodesic, or Needleman-Wunsch in embedding space) → Neighbor-Joining tree.
2. **Likelihood-based**: NW-align per-residue embeddings → treat aligned columns as continuous character data evolving under an Ornstein-Uhlenbeck process → maximum-likelihood tree inference via Felsenstein pruning + NNI/SPR search.

The benchmark asks: which distance/method recovers known phylogenies best, and at what divergence depth does each approach win?

The name: a khopesh is an Egyptian curved sickle-sword. The core insight of this tool is that measuring along the curve (geodesic distance on the embedding manifold) beats measuring in a straight line (cosine distance). Cut along the curve, not through it.

---

## Execution Strategy: Subagents

**Use subagents aggressively for parallelism. Limits are doubled this week.**

### Dependency graph:

```
Phase 0: Cleanup + Rename + Restore
    │
    ├──→ Phase 1A: Geodesic module (independent)
    │        │
    │        └──→ Phase 1B: Geodesic benchmark runner
    │
    ├──→ Phase 1C: Embedding distance module (independent)
    │
    ├──→ Phase 1D: Columns/alignment preprocessing (independent)
    │        │
    │        └──→ Phase 1E: Rate estimation module
    │
    ├──→ Phase 1F: New pipeline + CLI (depends on 1A-1E)
    │
    └──→ Phase 1G: Tests (can start stubs immediately, fill in as modules land)
```

### Suggested subagent assignments:

- **Subagent 1**: Phase 0 (cleanup, rename, git restore). Fast, do first.
- **Subagent 2**: Phase 1A + 1B (geodesic module + benchmark). Independent workstream.
- **Subagent 3**: Phase 1C + 1D + 1E (embedding distances, column extraction, rate estimation). Independent workstream.
- **Subagent 4**: Phase 1F (pipeline, CLI). Starts after 2 and 3 have core modules committed.
- **Subagent 5**: Phase 1G (tests). Starts immediately writing fixtures and stubs, fills in assertions as modules land.

Subagents 2, 3, and 5 can all run concurrently after Phase 0.

---

## Phase 0: Cleanup, Rename, Restore

### Step 0A: Rename package from phylox to khopesh

Rename throughout:
- `src/phylox/` → `src/khopesh/`
- All internal imports: `from .module` stays the same, but `from phylox` → `from khopesh`
- `pyproject.toml`: package name, entry points, all references
- `README.md`: full rewrite (see Phase 2)

### Step 0B: Delete OU-specific and stale files

Delete these — they are either OU-pipeline-specific wiring or stale planning docs:

```
src/khopesh/pipeline.py
src/khopesh/cli.py
src/khopesh/benchmark.py
benchmarks/scale_benchmark.py
docs/planning/handoffs/
docs/planning/TASK_BOARD.md
docs/planning/ROADMAP.md
docs/planning/OWNERSHIP.md
docs/planning/HANDOFF_TEMPLATE.md
docs/planning/README.md
```

Delete ALL existing test files in `tests/` — they test the old pipeline and will be rewritten.

### Step 0C: Keep these files (proven infrastructure)

These are clean, tested, model-agnostic. Keep as-is (just update imports from phylox → khopesh):

- **`tree.py`** — PhyloTree, RootedTree, Newick export, pairwise_leaf_distances
- **`distance.py`** — neighbor_joining, masked_euclidean_distance_matrix, repair_infinite_distances
- **`metrics.py`** — rf_distance, bipartition_splits, sampled_quartet_agreement, all_quartet_agreement
- **`data.py`** — partition handling, concatenation, masking
- **`preprocess.py`** — confounder regression, ZCA whitening, coverage scaling

### Step 0D: Restore from git history

These files were deleted but are needed. Retrieve them from the most recent commit where they existed and place them back (with phylox → khopesh import rename):

- **`ou_likelihood.py`** — Gaussian Felsenstein pruning. The J/h/c canonical form message passing, discrete gamma rate variation. This is the core likelihood engine. **Keep unchanged** except import rename.
- **`optimize.py`** — Branch length optimization (golden section), partition parameter fitting (α, σ²), blockwise rate optimization, alternating refinement loop, OUModelParameters dataclass. **Keep unchanged** except import rename.
- **`search.py`** — NNI enumeration, edge-disjoint batching, SPR escape moves, hillclimb loop. Model-agnostic topology search. **Keep unchanged** except import rename.
- **`simulate.py`** — OU simulation on trees. Used for implementation validation. **Keep unchanged** except import rename.
- **`gpu.py`** — Torch-based Felsenstein pruning, batched NNI scoring, MPS/CUDA device resolution. **Keep unchanged** except import rename.
- **`robust.py`** — Student-t EM for outlier-robust observation noise. **Keep unchanged** except import rename.

---

## Phase 1: New Modules

### 1A. `src/khopesh/geodesic.py` — KNN graph + geodesic distances

The Isomap-style manifold distance computation from the Goodfire paper (Pearce et al. 2025).

```python
from dataclasses import dataclass
import numpy as np
import scipy.sparse

@dataclass(frozen=True)
class GeodesicResult:
    geodesic_distances: np.ndarray       # (N, N) all-pairs shortest path
    knn_graph: scipy.sparse.csr_matrix   # weighted adjacency matrix
    k: int
    is_connected: bool
    n_components: int

def build_knn_graph(
    distance_matrix: np.ndarray,
    k: int,
    symmetrize: str = "union",  # "union" or "mutual"
) -> scipy.sparse.csr_matrix:
    """
    Build K-nearest neighbor graph from precomputed distance matrix.
    
    Use sklearn.neighbors.kneighbors_graph(metric='precomputed', mode='distance').
    
    Symmetrize:
    - "union": edge exists if EITHER node has the other as a neighbor.
      For shared edges, take the minimum weight.
    - "mutual": edge exists only if BOTH nodes have each other as neighbors.
    """

def find_min_connected_k(
    distance_matrix: np.ndarray,
    k_min: int = 1,
    k_max: int | None = None,  # default N-1
    symmetrize: str = "union",
) -> int:
    """Binary search for minimum K yielding a connected graph."""

def geodesic_distances(
    distance_matrix: np.ndarray,
    k: int | None = None,  # None = auto via find_min_connected_k
    symmetrize: str = "union",
    method: str = "D",  # "D" = Dijkstra, "FW" = Floyd-Warshall
) -> GeodesicResult:
    """
    All-pairs geodesic distances on KNN graph.
    Uses scipy.sparse.csgraph.shortest_path.
    Disconnected pairs get np.inf.
    """

def geodesic_distances_multi_k(
    distance_matrix: np.ndarray,
    k_values: list[int],
    symmetrize: str = "union",
) -> dict[int, GeodesicResult]:
    """Sweep K values for benchmark."""
```

**Implementation notes:**
- scipy.sparse.csgraph.connected_components for connectivity checks
- sklearn.neighbors.kneighbors_graph for graph construction
- scipy.sparse.csgraph.shortest_path for Dijkstra/Floyd-Warshall
- All standard scipy/sklearn, no custom algorithms needed
- ~100 lines total

### 1B. `src/khopesh/embeddings.py` — Embedding I/O + pairwise distance matrices

```python
def cosine_distance_matrix(embeddings: np.ndarray) -> np.ndarray:
    """1 - cosine_similarity. Clamp to [0, 2]."""

def angular_distance_matrix(embeddings: np.ndarray) -> np.ndarray:
    """arccos(cosine_similarity). Clamp input to [-1+eps, 1-eps]."""

def euclidean_distance_matrix(embeddings: np.ndarray) -> np.ndarray:
    """L2 distance. Use scipy.spatial.distance.pdist + squareform."""

def load_embeddings(path: str) -> tuple[np.ndarray, list[str] | None]:
    """
    Load from .npy, .npz, .pt, .pkl.
    .npz: key 'embeddings', optional 'labels'.
    .pt: torch.load → numpy.
    Returns (array, optional_labels).
    """
```

### 1C. `src/khopesh/columns.py` — Aligned column extraction + preprocessing

Bridge between NW alignment output and the OU likelihood engine.

```python
@dataclass(frozen=True)
class AlignedColumns:
    """Aligned embedding columns for a protein family."""
    values: np.ndarray            # (n_taxa, n_columns, embed_dim) or flattened
    mask: np.ndarray              # (n_taxa, n_columns * embed_dim) bool
    dim_to_partition: np.ndarray  # maps each dim to a block/partition
    column_indices: np.ndarray    # which alignment columns were retained
    n_columns: int
    embed_dim: int

def extract_aligned_columns(
    alignments: list[tuple[int, int, list[tuple[int, int]]]],
    embeddings_per_seq: list[np.ndarray],  # list of (L_i, D) arrays
    min_occupancy: float = 0.5,
) -> AlignedColumns:
    """
    From pairwise NW alignments, extract a column representation.
    
    Gapped positions → mask = False. The OU likelihood already handles
    missing data via its masking infrastructure.
    """

def columns_to_ou_input(
    columns: AlignedColumns,
    block_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Reshape aligned columns into (embeddings, mask, dim_to_partition)
    format expected by ou_log_likelihood.
    
    dim_to_partition groups embedding dimensions into blocks of block_size.
    Each block shares (alpha, sigma2) parameters.
    
    Returns (embeddings, mask, dim_to_partition).
    """
```

**Key design decision:** The OU likelihood expects `(n_taxa, d_total)` with `dim_to_partition` and `mask`. Aligned columns are `(n_taxa, n_columns, embed_dim)`. Flatten to `(n_taxa, n_columns * embed_dim)` and set `dim_to_partition` to group embedding dimensions into blocks. Gapped positions set `mask = False` for all embed_dim dimensions at that column for that taxon. This maps directly onto the existing missing-data handling in `ou_likelihood.py`.

### 1D. `src/khopesh/rate_estimation.py` — Estimate the "Embedding LG"

Offline estimation of per-dimension-block evolutionary rate parameters from many families with known trees.

```python
@dataclass(frozen=True)
class EmbeddingRateModel:
    """Pre-estimated evolutionary rate parameters for pLM embedding dimensions."""
    alpha_by_block: np.ndarray      # (n_blocks,) mean-reversion rates
    sigma2_by_block: np.ndarray     # (n_blocks,) diffusion rates
    block_size: int
    embed_dim: int                  # e.g. 1280
    n_families_used: int
    model_name: str                 # e.g. "esm2_t33_650M"
    
    def save(self, path: str) -> None:
        """Save as .npz."""
    
    @classmethod
    def load(cls, path: str) -> "EmbeddingRateModel":
        """Load from .npz."""
    
    def to_ou_params(self, coverage_scale: np.ndarray | None = None) -> "OUModelParameters":
        """Convert to OUModelParameters for the likelihood engine."""

def estimate_rate_model(
    families: list[dict],
    block_size: int = 64,
    max_iterations: int = 50,
    convergence_tol: float = 1e-4,
    use_gpu: bool = False,
    gpu_device: str = "auto",
    n_workers: int = 1,
) -> EmbeddingRateModel:
    """
    Estimate global (alpha, sigma2) per embedding dimension block
    across many protein families with known reference trees.
    
    Each dict in families must have:
        - "aligned_columns": AlignedColumns (pre-extracted)
        - "reference_tree": PhyloTree
    
    Procedure:
    1. Initialize alpha = 1.0, sigma2 = 0.1 per block.
    2. For each iteration:
       a. For each family, compute OU log-likelihood contribution
          using the family's known reference tree.
       b. Sum log-likelihoods across families.
       c. Optimize (alpha, sigma2) per block to maximize total LL.
          Use the existing optimize_partition_parameters on fixed trees.
    3. Converge when total LL improvement < convergence_tol.
    
    Families are independent — parallelize across them with joblib.
    
    This is the analog of Le & Gascuel (2008) estimating LG from
    known alignments on known trees.
    """
```

### 1E. `src/khopesh/mantel.py` — Mantel test

```python
def mantel_test(
    dist_a: np.ndarray,
    dist_b: np.ndarray,
    method: str = "pearson",  # or "spearman"
    permutations: int = 0,
) -> tuple[float, float | None]:
    """
    Correlation between upper triangles of two distance matrices.
    Returns (correlation, p_value_or_None).
    """
```

### 1F. `src/khopesh/benchmark.py` — Benchmark runner

```python
@dataclass(frozen=True)
class FamilyBenchmarkResult:
    family_id: str
    n_seqs: int
    embed_dim: int
    mean_pairwise_identity: float | None
    min_pairwise_identity: float | None
    max_pairwise_identity: float | None
    tree_diameter: float
    min_connected_k: int | None
    
    # Per-method results: keys like "cosine_nj", "angular_nj",
    # "geodesic_angular_k15_nj", "nw_embed_nj", "ou_ml", "alignment_nj"
    nrf: dict[str, float]
    wrf: dict[str, float]
    mantel_pearson: dict[str, float]
    mantel_spearman: dict[str, float]
    quartet_agreement: dict[str, float]


@dataclass(frozen=True)
class BenchmarkSuite:
    results: list[FamilyBenchmarkResult]
    
    def to_dataframe(self) -> "pd.DataFrame":
        """Flatten to long-format DataFrame."""
    
    def summary(self, identity_bins: list[tuple[float, float]] | None = None) -> dict:
        """Win/loss/tie counts, stratified by identity bins."""
    
    def save(self, output_dir: str) -> None:
        """Write per_family.parquet, summary.json, plots/."""


def run_family_benchmark(
    embeddings: np.ndarray,
    reference_tree: PhyloTree,
    labels: list[str] | None = None,
    alignment_distances: np.ndarray | None = None,
    per_residue_embeddings: list[np.ndarray] | None = None,
    family_id: str = "unknown",
    mean_pairwise_identity: float | None = None,
    min_pairwise_identity: float | None = None,
    max_pairwise_identity: float | None = None,
    k_values: list[int] | None = None,
    distance_metrics: list[str] | None = None,
    nw_gap_params: list[tuple[float, float]] | None = None,
    run_geodesic: bool = True,
    run_nw: bool = True,
    run_ou_ml: bool = False,
    rate_model: "EmbeddingRateModel | None" = None,
    n_quartet_samples: int = 10000,
) -> FamilyBenchmarkResult:
    """
    Full benchmark for one protein family. Methods compared:
    
    Distance-based (always):
      - cosine_nj, angular_nj, euclidean_nj
    
    Geodesic (if run_geodesic):
      - geodesic_{metric}_k{K}_nj for each metric and K
    
    NW-based (if run_nw and per_residue_embeddings provided):
      - nw_embed_gX_eY_nj for each gap param set
    
    ML (if run_ou_ml and per_residue_embeddings + rate_model provided):
      - ou_ml: NJ init → OU likelihood → NNI/SPR search
    
    Baseline (if alignment_distances provided):
      - alignment_nj
    
    All inferred trees compared to reference_tree via RF, Mantel, quartets.
    
    CRITICAL: Reference tree is ONLY used for evaluation. It NEVER
    guides tree construction.
    """


def run_benchmark_suite(
    families: list[dict],
    n_workers: int = 1,
    **kwargs,
) -> BenchmarkSuite:
    """Parallel benchmark across families via joblib."""
```

### 1G. `src/khopesh/plotting.py` — Visualization

```python
def plot_method_comparison_rf(suite: BenchmarkSuite, out_path: str) -> None:
    """Histogram + violin of nRF differences between methods."""

def plot_identity_stratified(suite: BenchmarkSuite, out_path: str) -> None:
    """Box/violin of RF per method, stratified by identity bins: >60%, 40-60%, 20-40%, <20%."""

def plot_divergence_vs_advantage(suite: BenchmarkSuite, out_path: str) -> None:
    """Scatter: mean_pairwise_identity (x) vs nrf difference (y)."""

def plot_k_sensitivity(suite: BenchmarkSuite, out_path: str, n_sample: int = 20) -> None:
    """Line: K (x) vs nRF (y) for sampled families."""

def plot_n_vs_optimal_k(suite: BenchmarkSuite, out_path: str) -> None:
    """Scatter: n_seqs vs min_connected_k."""

def plot_mantel_comparison(suite: BenchmarkSuite, out_path: str) -> None:
    """Scatter: Mantel r for method A (x) vs method B (y)."""

def plot_nw_gap_sensitivity(suite: BenchmarkSuite, out_path: str) -> None:
    """Heatmap: gap_open × gap_extend vs mean nRF."""

def plot_method_rank_heatmap(suite: BenchmarkSuite, out_path: str) -> None:
    """Per-family rank of each method."""
```

### 1H. `src/khopesh/pipeline.py` — Inference orchestration

```python
@dataclass(frozen=True)
class KhopeshConfig:
    # Distance mode
    distance_metric: str = "angular"
    use_geodesic: bool = False
    geodesic_k: int | None = None
    geodesic_symmetrize: str = "union"
    
    # NW mode
    use_nw_distances: bool = False
    nw_gap_open: float = -50.0
    nw_gap_extend: float = -25.0
    
    # ML mode
    use_ml: bool = False
    rate_model_path: str | None = None
    ml_block_size: int = 64
    ml_n_starts: int = 4
    ml_nni_rounds: int = 8
    ml_bc_rounds: int = 3
    ml_use_spr: bool = True
    ml_robust: bool = False
    ml_robust_rounds: int = 2
    
    # GPU
    use_gpu: bool = False
    gpu_device: str = "auto"
    gpu_dtype: str = "float32"


@dataclass(frozen=True)
class KhopeshResult:
    tree: PhyloTree
    method: str
    distance_matrix: np.ndarray | None
    log_likelihood: float | None
    params: "OUModelParameters | None"


def infer_tree(
    pooled_embeddings: np.ndarray | None = None,
    per_residue_embeddings: list[np.ndarray] | None = None,
    labels: list[str] | None = None,
    config: KhopeshConfig | None = None,
    seed: int = 0,
) -> KhopeshResult:
    """
    Main entry point for tree inference.
    
    Distance/geodesic modes require pooled_embeddings (N, D).
    NW and ML modes require per_residue_embeddings (list of (L_i, D)).
    """
```

### 1I. `src/khopesh/cli.py` — Command-line interface

Three subcommands:

**`khopesh infer`** — infer a single tree:
```
khopesh infer \
  --embeddings data/family.npz \
  --out-newick results/tree.nwk \
  --method geodesic \
  --geodesic-k auto \
  --distance-metric angular \
  --labels data/labels.txt
```

**`khopesh benchmark`** — run the full benchmark suite:
```
khopesh benchmark \
  --input-dir data/families/ \
  --output-dir results/ \
  --k-values 5,10,15,20,25,30,50 \
  --nw-gap-params "-50,-25;-20,-10;-100,-20" \
  --run-geodesic \
  --run-nw \
  --n-workers 8
```

**`khopesh estimate-rates`** — estimate the embedding LG model:
```
khopesh estimate-rates \
  --input-dir data/families_with_trees/ \
  --output results/rate_model.npz \
  --block-size 64 \
  --max-iterations 50 \
  --use-gpu
```

Input .npz format per family:
- `embeddings`: (N, D) float — pooled (for distance/geodesic)
- `per_residue_embeddings`: list/object array of (L_i, D) arrays (for NW/ML)
- `reference_tree_newick`: string (benchmark/rate estimation only)
- Optional: `alignment_distances`: (N, N) float
- Optional: `labels`: (N,) string
- Optional: `mean_pairwise_identity`, `min_pairwise_identity`, `max_pairwise_identity`: float

Use argparse with subcommands. Entry point: `khopesh = khopesh.cli:main`.

---

## Phase 2: Rewrite Package Files

### `src/khopesh/__init__.py`

Export public API from all modules: kept files (tree, distance, metrics, data, preprocess), restored files (ou_likelihood, optimize, search, simulate, gpu, robust), and new files (geodesic, embeddings, columns, rate_estimation, mantel, benchmark, pipeline).

### `pyproject.toml`

```toml
[project]
name = "khopesh"
version = "0.1.0"
description = "Alignment-free phylogenetic inference from protein language model embeddings"
requires-python = ">=3.10"
dependencies = [
    "numpy>=1.24",
    "scipy>=1.10",
    "scikit-learn>=1.2",
    "matplotlib>=3.7",
    "seaborn>=0.12",
    "pandas>=2.0",
    "tqdm>=4.65",
    "joblib>=1.3",
    "numba>=0.57",
]

[project.optional-dependencies]
gpu = ["torch>=2.0"]
dev = ["pytest>=7.0", "pytest-cov"]
full = ["dendropy>=4.5", "ete3>=3.1"]

[project.scripts]
khopesh = "khopesh.cli:main"
```

### `README.md`

New readme: what Khopesh does, three inference modes (distance, geodesic, ML), quick start, input format, example commands, benchmark usage, rate estimation.

---

## Phase 3: Tests

### `tests/test_tree.py`
- PhyloTree construction, rooting, Newick round-trip
- pairwise_leaf_distances on known 5-leaf tree

### `tests/test_distance.py`
- NJ on known distance matrix → expected topology
- masked_euclidean handles missing data
- repair_infinite_distances fills inf entries

### `tests/test_metrics.py`
- RF: identical trees → 0, known different → expected
- Quartet: identical → 1.0

### `tests/test_embeddings.py`
- cosine_distance_matrix: orthogonal unit vectors → distance 1.0
- angular_distance_matrix: known angles → expected arccos
- Symmetry, zero diagonal, non-negativity

### `tests/test_geodesic.py` — **Critical test file**
- **Semicircle manifold**: Points along a semicircle in 3D. Antipodal points: small Euclidean, large geodesic. Adjacent points: geodesic ≈ Euclidean. Assert the ratio.
- **Linear embedding**: Points on a line in high-D. Geodesic ∝ Euclidean.
- **K monotonicity**: Increasing K → decreasing geodesic distances.
- **find_min_connected_k**: Known disconnected config → correct K.
- **Symmetry and non-negativity.**

### `tests/test_columns.py`
- Extract columns from simple 3-sequence alignment
- Gapped positions correctly masked
- dim_to_partition correct for given block_size

### `tests/test_ou_likelihood.py`
- Root invariance: same LL regardless of root
- Known-tree simulation recovery
- Consistency with masked data

### `tests/test_optimize.py`
- Branch length optimization improves LL
- Parameter optimization converges
- Alternating refinement monotonically increases LL

### `tests/test_search.py`
- NNI on wrong tree improves LL toward true tree
- Edge-disjoint selection: no overlapping moves
- SPR can exit local optima

### `tests/test_mantel.py`
- Identical matrices → r = 1.0
- Independent random → r ≈ 0

### `tests/test_rate_estimation.py`
- Smoke: few simulated families → model converges
- Estimated rates roughly recover true simulation params

### `tests/test_benchmark.py`
- Smoke: synthetic embeddings → full benchmark → valid output
- At least one method achieves nRF < 1.0

### `tests/test_pipeline.py`
- Distance mode: embeddings → tree
- Geodesic mode: embeddings → tree
- ML mode: per-residue embeddings + rate model → tree

### `tests/test_cli.py`
- Subprocess smoke tests: exit code 0, output files exist

---

## GPU Notes

### What runs on GPU (torch):

1. **Felsenstein pruning** — J/h/c message passing across all aligned columns × embedding dims. Single fused kernel per tree node. Already implemented in `gpu.py`.

2. **Batched NNI scoring** — evaluate multiple candidate topologies. Already in `gpu.py`.

3. **Substitution matrix precomputation** (future NW optimization) — `torch.bmm` on normalized per-residue embeddings. Not in v1 but interface should be clean for later drop-in.

### MPS compatibility:

Existing `gpu.py` already handles MPS:
- `resolve_torch_device` auto-detects MPS
- `PYTORCH_ENABLE_MPS_FALLBACK` for unsupported ops
- `_resolve_torch_dtype_for_device` falls back float64 → float32 on MPS
- All Felsenstein tensor ops are MPS-compatible

### What stays on CPU:

- NJ construction
- NW dynamic programming (existing implementation, optimize later)
- KNN graph building (sklearn)
- Geodesic shortest paths (scipy)
- Tree topology manipulation

---

## What NOT To Do

- **Do NOT use reference trees to guide tree construction.** Reference trees are ONLY for evaluation (RF, Mantel, quartets) and for the offline rate estimation step (a one-time training procedure, not inference). During inference, trees come from NJ initialization + ML optimization. No cheating.
- **Do NOT rewrite the NW alignment code.** The existing CPU implementation works. Optimization comes later.
- **Do NOT implement full multivariate OU with D×D rate matrices.** Start with independent dimensions within blocks (diagonal model). Low-rank extensions are stretch goals.
- **Do NOT over-engineer rate estimation.** V1 uses existing `optimize_partition_parameters` on fixed known trees.
- **Do NOT add dependencies beyond what's listed.** No JAX, no custom CUDA kernels, no MLX.
- **Do NOT modify restored files (ou_likelihood, optimize, search, simulate, gpu, robust) beyond the phylox → khopesh import rename.** They are tested and working. New functionality goes in new modules that call into them.

---

## Success Criteria

1. `pytest -q` passes all tests.
2. `khopesh infer --method cosine --embeddings test.npz --out-newick out.nwk` produces a valid tree.
3. `khopesh infer --method geodesic --embeddings test.npz --out-newick out.nwk` produces a valid tree.
4. `khopesh benchmark --input-dir families/ --output-dir results/` produces per_family.parquet, summary.json, and plots/.
5. The semicircle manifold test in test_geodesic.py demonstrates geodesic > Euclidean.
6. Simulated OU data recovery test passes.
7. ML mode on simulated data produces better trees than NJ baseline (on simulated OU data where the model is correctly specified).
