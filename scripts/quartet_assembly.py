"""Quartet-based tree construction with OU scoring.

For each quartet of taxa: score all 3 topologies under OU, pick winner.
Assemble full tree from resolved quartets using BUILD algorithm.
No NJ, no distance matrices, no search.
"""
import sys
import time
from itertools import combinations

import numpy as np

sys.path.insert(0, "src")

from khopesh.cli import _parse_newick_simple
from khopesh.columns import extract_aligned_columns, columns_to_ou_input, AlignedColumns
from khopesh.optimize import OUModelParameters
from khopesh.gpu import build_torch_score_bundle, resolve_torch_device
from khopesh.metrics import rf_distance, sampled_quartet_agreement, bipartition_splits
from khopesh.tree import PhyloTree

T0 = time.time()
def log(msg): print(f"[{time.time()-T0:5.1f}s] {msg}", flush=True)


def make_quartet_tree(a, b, c, d, topology):
    """Build a 4-leaf unrooted tree.

    topology 0: (a,b)|(c,d) — internal edge connects {a,b} side to {c,d} side
    topology 1: (a,c)|(b,d)
    topology 2: (a,d)|(b,c)
    """
    # Nodes: a,b,c,d are leaves (0-3 in local indexing), 4 and 5 are internal
    # We'll build with the actual taxon indices as leaves
    if topology == 0:
        edges = [(4, a, 0.1), (4, b, 0.1), (4, 5, 0.1), (5, c, 0.1), (5, d, 0.1)]
    elif topology == 1:
        edges = [(4, a, 0.1), (4, c, 0.1), (4, 5, 0.1), (5, b, 0.1), (5, d, 0.1)]
    else:
        edges = [(4, a, 0.1), (4, d, 0.1), (4, 5, 0.1), (5, b, 0.1), (5, c, 0.1)]
    return PhyloTree(num_nodes=6, edges=edges, leaf_count=4)


def resolve_quartet(columns_full, taxa, device, block_size):
    """Score all 3 topologies for a quartet. Returns (winner_topology, scores)."""
    a, b, c, d = taxa
    # Subset columns to these 4 taxa
    idx = np.array(taxa)
    cols_sub = AlignedColumns(
        values=columns_full.values[idx],
        mask=columns_full.mask[idx],
        dim_to_partition=columns_full.dim_to_partition,
        column_indices=columns_full.column_indices,
        n_columns=columns_full.n_columns,
        embed_dim=columns_full.embed_dim,
    )
    emb, msk, d2p = columns_to_ou_input(cols_sub, block_size=block_size)
    n_part = int(d2p.max()) + 1
    params = OUModelParameters(
        alpha_by_partition=np.ones(n_part),
        sigma2_by_partition=np.full(n_part, 0.5),
    )
    bundle = build_torch_score_bundle(emb, msk, d2p, params, device=device, dtype="float32")
    score_fn = bundle.score_fn

    # Score all 3 topologies (using LOCAL indices 0,1,2,3)
    scores = []
    for topo in range(3):
        tree = make_quartet_tree(0, 1, 2, 3, topo)
        scores.append(score_fn(tree))

    winner = int(np.argmax(scores))
    return winner, scores


def build_tree_from_quartets(n_taxa, quartet_results):
    """BUILD algorithm (Aho et al. 1981): assemble tree from quartet topologies.

    quartet_results: list of (a, b, c, d, topology) where topology indicates:
        0: (a,b)|(c,d)
        1: (a,c)|(b,d)
        2: (a,d)|(b,c)

    Returns a PhyloTree or None if quartets are inconsistent.
    """
    def _build(taxa_set, quartets):
        taxa = sorted(taxa_set)
        if len(taxa) <= 2:
            return taxa, []
        if len(taxa) == 3:
            # Only one topology for 3 taxa
            internal = max(taxa) + n_taxa  # unique internal node
            edges = [(internal, t, 0.1) for t in taxa]
            return [internal], edges

        # Build partition graph: taxa i and j are in the same partition
        # if there exists a quartet where they're on the same side
        from collections import defaultdict

        # Union-Find
        parent = {t: t for t in taxa}
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        def union(x, y):
            px, py = find(x), find(y)
            if px != py:
                parent[px] = py

        # For each quartet, merge taxa on the same side
        for a, b, c, d, topo in quartets:
            if not ({a, b, c, d} <= taxa_set):
                continue
            if topo == 0:  # (a,b)|(c,d)
                union(a, b)
                union(c, d)
            elif topo == 1:  # (a,c)|(b,d)
                union(a, c)
                union(b, d)
            else:  # (a,d)|(b,c)
                union(a, d)
                union(b, c)

        # Find partitions
        groups = defaultdict(set)
        for t in taxa:
            groups[find(t)].add(t)
        partitions = list(groups.values())

        if len(partitions) <= 1:
            # Can't split — star tree
            internal = max(taxa) + n_taxa
            edges = [(internal, t, 0.1) for t in taxa]
            return [internal], edges

        # Recursively build subtrees, connect with internal node
        internal = max(taxa) + n_taxa + len(partitions)
        all_edges = []
        child_roots = []

        for part in partitions:
            sub_quartets = [
                (a, b, c, d, topo) for a, b, c, d, topo in quartets
                if {a, b, c, d} <= part
            ]
            roots, edges = _build(part, sub_quartets)
            all_edges.extend(edges)
            for r in roots:
                all_edges.append((internal, r, 0.1))
            child_roots.extend(roots)

        return [internal], all_edges

    all_taxa = set(range(n_taxa))
    roots, edges = _build(all_taxa, quartet_results)

    if not edges:
        return None

    # Collect all nodes used
    nodes_used = set()
    for u, v, _ in edges:
        nodes_used.add(u)
        nodes_used.add(v)

    # Renumber: leaves 0..n_taxa-1 stay, internals get remapped
    leaf_nodes = set(range(n_taxa))
    internal_nodes = sorted(nodes_used - leaf_nodes)
    remap = {}
    for i, node in enumerate(sorted(leaf_nodes)):
        remap[node] = node
    for i, node in enumerate(internal_nodes):
        remap[node] = n_taxa + i

    remapped_edges = [(remap[u], remap[v], b) for u, v, b in edges]
    num_nodes = n_taxa + len(internal_nodes)

    try:
        return PhyloTree(num_nodes=num_nodes, edges=remapped_edges, leaf_count=n_taxa)
    except Exception as e:
        log(f"  BUILD failed: {e}")
        return None


# --- Main ---
family_id = sys.argv[1] if len(sys.argv) > 1 else "treefam_TF101068"
log(f"Loading {family_id}...")
data = np.load(f"data/perresidue_650m/{family_id}.npz", allow_pickle=True)
clouds = list(data["per_residue"])
ref_tree = _parse_newick_simple(str(data["reference_tree_newick"]))
n = len(clouds)
ref_splits = bipartition_splits(ref_tree)
log(f"{n} taxa, {len(ref_splits)} ref splits")

# Star alignment
log("Star alignment...")
columns = extract_aligned_columns(clouds, gap_open=-100.0, gap_extend=-50.0)
block_size = max(1, (columns.n_columns * columns.embed_dim) // 10)
log(f"Aligned: {columns.n_columns} cols x {columns.embed_dim}D")

device = resolve_torch_device("auto")

# Resolve all quartets
quartets = list(combinations(range(n), 4))
n_quartets = len(quartets)
log(f"Resolving {n_quartets} quartets (x3 topologies = {n_quartets*3} evals)...")

quartet_results = []
correct = 0
total = 0

# Also check against reference tree quartets
from khopesh.tree import pairwise_leaf_distances
ref_dists = pairwise_leaf_distances(ref_tree)

for qi, (a, b, c, d) in enumerate(quartets):
    winner, scores = resolve_quartet(columns, (a, b, c, d), device, block_size)

    # What's the reference quartet topology?
    s0 = ref_dists[a, b] + ref_dists[c, d]
    s1 = ref_dists[a, c] + ref_dists[b, d]
    s2 = ref_dists[a, d] + ref_dists[b, c]
    ref_winner = int(np.argmin([s0, s1, s2]))

    if winner == ref_winner:
        correct += 1
    total += 1

    if winner == 0:
        quartet_results.append((a, b, c, d, 0))
    elif winner == 1:
        quartet_results.append((a, b, c, d, 1))
    else:
        quartet_results.append((a, b, c, d, 2))

    if (qi + 1) % 200 == 0:
        log(f"  {qi+1}/{n_quartets} quartets, accuracy so far: {correct}/{total} ({100*correct/total:.1f}%)")

log(f"Quartet accuracy: {correct}/{total} ({100*correct/total:.1f}%)")

# Assemble tree from resolved quartets
log("Assembling tree from quartets (BUILD algorithm)...")
assembled = build_tree_from_quartets(n, quartet_results)

if assembled is not None:
    nrf = rf_distance(ref_tree, assembled, normalize=True)
    qa = sampled_quartet_agreement(ref_tree, assembled, n_samples=5000)
    a_splits = bipartition_splits(assembled)
    recovered = a_splits & ref_splits
    log(f"Assembled tree: {assembled.num_nodes} nodes, {assembled.leaf_count} leaves")
    log(f"nRF: {nrf:.3f}")
    log(f"Splits recovered: {len(recovered)}/{len(ref_splits)}")
    log(f"False positive: {len(a_splits - ref_splits)}")
    log(f"Quartet agreement: {qa:.3f}")
else:
    log("Assembly failed")

# NJ baseline for comparison
from khopesh.embedding_align import pairwise_nw_distances
from khopesh.distance import neighbor_joining, repair_infinite_distances
D_nw = pairwise_nw_distances(clouds, gap_open=-50.0, gap_extend=-25.0)
nj_tree = neighbor_joining(repair_infinite_distances(D_nw)).tree
nrf_nj = rf_distance(ref_tree, nj_tree, normalize=True)

log(f"\n=== SUMMARY ===")
log(f"Quartet accuracy: {100*correct/total:.1f}%")
log(f"NJ nRF: {nrf_nj:.3f}")
if assembled is not None:
    log(f"Quartet assembly nRF: {nrf:.3f}")
log(f"Time: {time.time()-T0:.0f}s")
