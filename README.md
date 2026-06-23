# phyloX

phyloX tests whether Isomap-style geodesic distances on protein language model (pLM) embedding KNN graphs produce better phylogenetic trees than raw cosine or euclidean distance fed directly to Neighbor Joining. Given per-protein embeddings (e.g. from ESM-2 or ProtTrans), it builds a KNN graph in embedding space, computes all-pairs shortest-path (geodesic) distances, runs Neighbor Joining, and scores the resulting tree against a reference phylogeny using normalized Robinson-Foulds, quartet agreement, and Mantel correlation.

## Quick start

```bash
pip install .

# or with dev/test dependencies
pip install ".[dev]"
```

## `phylox-geodesic-nj`

Infer a single Neighbor Joining tree from geodesic distances on a pLM embedding KNN graph.

```bash
phylox-geodesic-nj \
  --embeddings family.npz \
  --out-newick tree.nwk \
  --k 7 \
  --distance-metric angular \
  --symmetrize union \
  --labels seq1 seq2 seq3
```

| Flag | Description | Default |
|------|-------------|---------|
| `--embeddings` | Path to embeddings file (`.npy`, `.npz`, `.pt`, `.pkl`) | required |
| `--out-newick` | Output Newick file path | required |
| `--k` | Number of nearest neighbors for the KNN graph. Omit to auto-detect the minimum connected k. | auto |
| `--distance-metric` | Pairwise distance on embeddings: `euclidean`, `cosine`, or `angular` | `euclidean` |
| `--symmetrize` | KNN graph symmetrization: `union` (keep edge if either direction) or `mutual` (keep only if both directions) | `union` |
| `--labels` | Leaf labels for the output tree. If omitted, read from the embeddings file or use numeric indices. | from file |

## `phylox-benchmark`

Run the full geodesic-vs-baseline comparison across a directory of protein families.

```bash
phylox-benchmark \
  --input-dir data/families/ \
  --output-dir results/ \
  --k-values 3 5 10 20 \
  --distance-metric euclidean cosine angular \
  --symmetrize union \
  --n-workers 4 \
  --n-quartet-samples 10000
```

| Flag | Description | Default |
|------|-------------|---------|
| `--input-dir` | Directory containing `.npz` files (one per protein family) | required |
| `--output-dir` | Where to write `results.csv` and `summary.json` | required |
| `--k-values` | List of k values to sweep for geodesic NJ | `3 5 10` |
| `--distance-metric` | One or more distance metrics to test | `euclidean` |
| `--symmetrize` | KNN symmetrization strategy | `union` |
| `--n-workers` | Parallel workers | `1` |
| `--n-quartet-samples` | Number of random quartets sampled for agreement scoring | `10000` |

Outputs:
- `results.csv` -- per-family, per-method normalized RF, weighted RF, Mantel correlations, and quartet agreement.
- `summary.json` -- aggregate statistics across all families.

## Input format

Each `.npz` file represents one protein family and should contain:

| Key | Type | Required | Description |
|-----|------|----------|-------------|
| `embeddings` | `(N, D)` float array | yes | Per-protein pLM embeddings |
| `reference_newick` | string | yes | Reference phylogenetic tree in Newick format |
| `labels` | `(N,)` string array | no | Sequence/leaf labels |
| `alignment_distances` | `(N, N)` float array | no | Pairwise distances from a structural or sequence alignment |
| `mean_pairwise_identity` | float | no | Mean pairwise sequence identity for the family |

## Hypothesis

Standard pairwise distances (cosine, euclidean) between pLM embeddings treat the embedding space as flat. For closely related proteins this works fine, but for divergent families -- the twilight zone (~20-30% identity) and below -- the embedding manifold is curved. Geodesic distances, computed as shortest paths on a KNN graph, respect that curvature: two distant proteins are connected through a chain of intermediate neighbors rather than measured by a single straight-line jump through high-dimensional space. The expectation is that this manifold-aware distance recovers phylogenetic relationships more faithfully when sequences have diverged beyond the point where linear distance is informative.
