"""Stepwise addition tree construction with OU bootstrap scoring.

Build the tree from scratch: start with 3 taxa, add one at a time,
test all insertion points, pick the best by column bootstrap.
No starting tree needed. No reference in the candidate pool.
"""
import sys
import time
from itertools import combinations

import numpy as np

sys.path.insert(0, "src")

from khopesh.cli import _parse_newick_simple
from khopesh.embedding_align import pairwise_nw_distances
from khopesh.columns import extract_aligned_columns, columns_to_ou_input
from khopesh.optimize import OUModelParameters
from khopesh.gpu import build_torch_score_bundle, resolve_torch_device
from khopesh.metrics import rf_distance, sampled_quartet_agreement, bipartition_splits
from khopesh.tree import PhyloTree
from khopesh.distance import neighbor_joining, repair_infinite_distances

T0 = time.time()
def log(msg): print(f"[{time.time()-T0:5.1f}s] {msg}", flush=True)


def make_3_taxon_tree():
    """Create the only unrooted tree on 3 leaves (0,1,2), internal node 3."""
    edges = [(3, 0, 0.1), (3, 1, 0.1), (3, 2, 0.1)]
    return PhyloTree(num_nodes=4, edges=edges, leaf_count=3)


def insert_taxon_on_edge(tree, edge_idx):
    """Insert the next leaf by bisecting the specified edge.

    PhyloTree convention: leaves are 0..leaf_count-1, internals are leaf_count..num_nodes-1.
    New leaf must be at index leaf_count, so all existing internal nodes shift up by 1.
    """
    old_lc = tree.leaf_count
    new_leaf = old_lc  # new leaf takes the first internal slot
    new_lc = old_lc + 1

    # Remap: shift all internal nodes (>= old_lc) up by 1 to make room
    def remap(node):
        if node < old_lc:
            return node  # leaf stays
        return node + 1  # internal shifts up

    new_internal = tree.num_nodes + 1  # after all remapped nodes

    u_orig, v_orig, blen = tree.edges[edge_idx]
    u_r, v_r = remap(u_orig), remap(v_orig)

    new_edges = []
    for idx, (a, b, t) in enumerate(tree.edges):
        if idx == edge_idx:
            new_edges.append((new_internal, remap(a), blen / 2))
            new_edges.append((new_internal, remap(b), blen / 2))
            new_edges.append((new_internal, new_leaf, 0.1))
        else:
            new_edges.append((remap(a), remap(b), t))

    return PhyloTree(
        num_nodes=tree.num_nodes + 2,
        edges=new_edges,
        leaf_count=new_lc,
    )


def score_tree_bootstrap(tree, columns, block_size, device, n_boot=30, seed=0):
    """Score a tree by column bootstrap: mean LL across resampled column sets."""
    rng = np.random.default_rng(seed)
    n_cols = columns.n_columns
    embed_dim = columns.embed_dim
    n_taxa = columns.values.shape[0]

    lls = []
    for b in range(n_boot):
        col_idx = rng.choice(n_cols, n_cols, replace=True)
        boot_values = columns.values[:, col_idx, :]
        boot_mask = columns.mask[:, col_idx]

        d_total = n_cols * embed_dim
        emb = boot_values.reshape(n_taxa, d_total).astype(np.float64)
        msk = np.repeat(boot_mask, embed_dim, axis=1)
        d2p = np.zeros(d_total, dtype=np.int64)
        n_blocks = max(1, d_total // block_size)
        for blk in range(n_blocks):
            s = blk * block_size
            e = min(s + block_size, d_total)
            d2p[s:e] = blk
        n_part = int(d2p.max()) + 1
        params = OUModelParameters(
            alpha_by_partition=np.ones(n_part),
            sigma2_by_partition=np.full(n_part, 0.5),
        )
        bundle = build_torch_score_bundle(emb, msk, d2p, params, device=device, dtype="float32")
        lls.append(bundle.score_fn(tree))

    return np.mean(lls)


def score_tree_single(tree, emb, msk, d2p, params, device):
    """Score on full (non-resampled) data. Fast."""
    bundle = build_torch_score_bundle(emb, msk, d2p, params, device=device, dtype="float32")
    return bundle.score_fn(tree)


# --- Load ---
family_id = sys.argv[1] if len(sys.argv) > 1 else "treefam_TF101068"
log(f"Loading {family_id}...")
data = np.load(f"data/perresidue_650m/{family_id}.npz", allow_pickle=True)
clouds_full = list(data["per_residue"])
newick = str(data["reference_tree_newick"])
ref_tree = _parse_newick_simple(newick)
labels = list(data["labels"])
n = len(clouds_full)
log(f"{n} sequences")

# --- Determine addition order (by distance from centroid — add closest first) ---
log("Computing addition order...")
means = np.array([c.mean(axis=0) for c in clouds_full])
centroid = means.mean(axis=0)
dists_to_centroid = np.linalg.norm(means - centroid, axis=1)
# Start with the 3 most central taxa, add outward
order = np.argsort(dists_to_centroid)
log(f"Addition order (first 5): {[labels[i] for i in order[:5]]}")

# --- Align ALL sequences once (star alignment on full set) ---
log("Star alignment (full set)...")
columns_full = extract_aligned_columns(clouds_full, gap_open=-100.0, gap_extend=-50.0)
n_cols = columns_full.n_columns
embed_dim = columns_full.embed_dim
block_size = max(1, (n_cols * embed_dim) // 10)
log(f"Aligned: {n_cols} cols x {embed_dim}D")

device = resolve_torch_device("auto")

# --- Build full-data scorer for quick evaluation ---
emb_full, msk_full, d2p_full = columns_to_ou_input(columns_full, block_size=block_size)
n_part = int(d2p_full.max()) + 1
params_full = OUModelParameters(
    alpha_by_partition=np.ones(n_part),
    sigma2_by_partition=np.full(n_part, 0.5),
)

# --- Stepwise addition ---
log("\n=== STEPWISE ADDITION ===")

# Start with first 3 taxa from the order
# We need to remap: the tree always has leaves 0..k-1 for the first k taxa added.
# Keep a mapping from tree-leaf-index to original-taxon-index.
added = list(order[:3])

# For 3 taxa there's only one topology
# But we need to build the tree with leaves 0,1,2 mapped to added[0],added[1],added[2]
# The OU scorer expects leaf indices to match row indices in the embedding matrix.
# So we'll subset the columns to only the added taxa at each step.

def subset_columns(columns, taxa_indices):
    """Subset aligned columns to specific taxa."""
    from khopesh.columns import AlignedColumns
    idx = np.array(taxa_indices)
    return AlignedColumns(
        values=columns.values[idx],
        mask=columns.mask[idx],
        dim_to_partition=columns.dim_to_partition,
        column_indices=columns.column_indices,
        n_columns=columns.n_columns,
        embed_dim=columns.embed_dim,
    )

current_tree = make_3_taxon_tree()
log(f"Start: taxa {[labels[i] for i in added]}")

for step in range(3, n):
    new_taxon_orig = order[step]

    # Subset columns to taxa added so far + the new one
    candidate_taxa = added + [new_taxon_orig]
    cols_sub = subset_columns(columns_full, candidate_taxa)
    emb_sub, msk_sub, d2p_sub = columns_to_ou_input(cols_sub, block_size=block_size)
    n_part_sub = int(d2p_sub.max()) + 1
    params_sub = OUModelParameters(
        alpha_by_partition=np.ones(n_part_sub),
        sigma2_by_partition=np.full(n_part_sub, 0.5),
    )
    bundle_sub = build_torch_score_bundle(
        emb_sub, msk_sub, d2p_sub, params_sub, device=device, dtype="float32"
    )

    # Try inserting new taxon on every edge — BOOTSTRAP scored
    n_boot = 50
    rng_boot = np.random.default_rng(step * 1000)
    n_cols_sub = cols_sub.n_columns
    embed_dim_sub = cols_sub.embed_dim

    edge_scores = []
    for edge_idx in range(len(current_tree.edges)):
        candidate = insert_taxon_on_edge(current_tree, edge_idx)

        # Bootstrap: resample columns, score, average
        boot_lls = []
        for _ in range(n_boot):
            col_idx = rng_boot.choice(n_cols_sub, n_cols_sub, replace=True)
            bv = cols_sub.values[:, col_idx, :]
            bm = cols_sub.mask[:, col_idx]
            d_total_b = n_cols_sub * embed_dim_sub
            emb_b = bv.reshape(len(candidate_taxa), d_total_b).astype(np.float64)
            msk_b = np.repeat(bm, embed_dim_sub, axis=1)
            d2p_b = d2p_sub.copy()
            params_b = params_sub
            bb = build_torch_score_bundle(emb_b, msk_b, d2p_b, params_b, device=device, dtype="float32")
            boot_lls.append(bb.score_fn(candidate))

        mean_ll = np.mean(boot_lls)
        edge_scores.append((mean_ll, edge_idx, candidate))

    edge_scores.sort(key=lambda x: -x[0])
    best_score, best_edge, best_tree = edge_scores[0]
    second_score = edge_scores[1][0] if len(edge_scores) > 1 else best_score
    margin = best_score - second_score

    current_tree = best_tree
    added.append(new_taxon_orig)
    log(f"  Step {step}: added {labels[new_taxon_orig]:<25} edge={best_edge:>2} bootLL={best_score:.0f} margin={margin:.0f}")

# --- Evaluate final tree ---
# The final tree has leaves 0..n-1 mapped to added[0..n-1].
# To compare with ref_tree, we need to account for the reordering.
# Actually, the ref_tree has leaves 0..n-1 matching the original order.
# Our tree has leaves 0..n-1 where leaf i = original taxon added[i].
# We need RF distance accounting for this permutation.

# Build a mapping: in our tree, leaf i corresponds to original taxon added[i]
# In ref_tree, leaf j corresponds to original taxon j
# For RF comparison, we need the bipartitions in terms of original taxa

def get_original_splits(tree, leaf_to_original):
    """Get bipartition splits in terms of original taxon indices."""
    raw_splits = bipartition_splits(tree)
    mapped = set()
    for sp in raw_splits:
        mapped_sp = frozenset(leaf_to_original[i] for i in sp)
        mapped.add(mapped_sp)
    return mapped

our_splits = get_original_splits(current_tree, added)
ref_splits_orig = bipartition_splits(ref_tree)  # already in original indices

# Compare
recovered = our_splits & ref_splits_orig
false_pos = our_splits - ref_splits_orig
missed = ref_splits_orig - our_splits

log(f"\n=== RESULT ===")
log(f"Stepwise tree: {len(our_splits)} non-trivial splits")
log(f"Reference tree: {len(ref_splits_orig)} non-trivial splits")
log(f"Recovered: {len(recovered)}/{len(ref_splits_orig)}")
log(f"False positive: {len(false_pos)}")
log(f"Missed: {len(missed)}")
nrf = 1.0 - (2 * len(recovered)) / max(len(our_splits) + len(ref_splits_orig), 1)
log(f"nRF: {nrf:.3f}")

# Also compute NJ baseline for comparison
D_nw = pairwise_nw_distances(clouds_full, gap_open=-50.0, gap_extend=-25.0)
nj_tree = neighbor_joining(repair_infinite_distances(D_nw)).tree
nrf_nj = rf_distance(ref_tree, nj_tree, normalize=True)
log(f"NJ nRF: {nrf_nj:.3f}")

log(f"\nTotal time: {time.time()-T0:.0f}s")
