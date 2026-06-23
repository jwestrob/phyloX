"""Bootstrap phylogenetics on OU-scored embedding columns.

Two approaches:
1. Sample-and-score: generate random trees, score under frozen OU, consensus of top-K
2. Column bootstrap: resample columns with replacement, find best tree per replicate, consensus
"""
import sys
import time
from collections import Counter

import numpy as np

sys.path.insert(0, "src")

from khopesh.cli import _parse_newick_simple
from khopesh.embedding_align import pairwise_nw_distances
from khopesh.distance import neighbor_joining, repair_infinite_distances
from khopesh.columns import extract_aligned_columns, columns_to_ou_input
from khopesh.optimize import OUModelParameters
from khopesh.gpu import build_torch_score_bundle, resolve_torch_device
from khopesh.search import nni_hillclimb
from khopesh.metrics import rf_distance, sampled_quartet_agreement, bipartition_splits
from khopesh.tree import PhyloTree, pairwise_leaf_distances

T0 = time.time()
def log(msg): print(f"[{time.time()-T0:5.1f}s] {msg}", flush=True)


def random_tree(n_taxa, rng):
    D = rng.uniform(0.1, 2.0, (n_taxa, n_taxa))
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0)
    return neighbor_joining(D).tree


def majority_rule_consensus(trees, ref_tree):
    """Build majority-rule consensus: bipartitions appearing in >50% of trees."""
    n_trees = len(trees)
    split_counts = Counter()
    for t in trees:
        for sp in bipartition_splits(t):
            split_counts[sp] += 1

    # Splits appearing in >50% of trees
    majority_splits = {sp for sp, count in split_counts.items() if count > n_trees / 2}
    ref_splits = bipartition_splits(ref_tree)

    # How many reference splits are recovered?
    recovered = majority_splits & ref_splits
    false_pos = majority_splits - ref_splits

    return majority_splits, recovered, false_pos, split_counts


# --- Load ---
family_id = sys.argv[1] if len(sys.argv) > 1 else "treefam_TF101068"
log(f"Loading {family_id}...")
data = np.load(f"data/perresidue_650m/{family_id}.npz", allow_pickle=True)
clouds = list(data["per_residue"])
newick = str(data["reference_tree_newick"])
ref_tree = _parse_newick_simple(newick)
n = len(clouds)
log(f"{n} sequences")

# --- Align ---
log("NW + star alignment...")
D_nw = pairwise_nw_distances(clouds, gap_open=-50.0, gap_extend=-25.0)
nj_tree = neighbor_joining(repair_infinite_distances(D_nw)).tree

columns = extract_aligned_columns(clouds, gap_open=-100.0, gap_extend=-50.0)
n_cols = columns.n_columns
embed_dim = columns.embed_dim
log(f"Aligned: {n_cols} columns x {embed_dim}D")

# Full OU input for scoring
block_size = max(1, (n_cols * embed_dim) // 10)
emb_full, msk_full, d2p_full = columns_to_ou_input(columns, block_size=block_size)
n_part = int(d2p_full.max()) + 1
params = OUModelParameters(alpha_by_partition=np.ones(n_part), sigma2_by_partition=np.full(n_part, 0.5))
device = resolve_torch_device("auto")
bundle = build_torch_score_bundle(emb_full, msk_full, d2p_full, params, device=device, dtype="float32")
score_full = bundle.score_fn

ll_ref = score_full(ref_tree)
ll_nj = score_full(nj_tree)
nrf_nj = rf_distance(ref_tree, nj_tree, normalize=True)
log(f"LL(ref)={ll_ref:.0f}, LL(NJ)={ll_nj:.0f}, NJ nRF={nrf_nj:.3f}")

ref_splits = bipartition_splits(ref_tree)
log(f"Reference tree has {len(ref_splits)} non-trivial bipartitions")

# ===================================================================
# APPROACH 1: Sample random trees, score, take top-K consensus
# ===================================================================
log("\n=== APPROACH 1: Sample-and-score ===")
n_random = 5000
rng = np.random.default_rng(42)

log(f"Scoring {n_random} random trees...")
tree_scores = []
for i in range(n_random):
    rt = random_tree(n, rng)
    ll = score_full(rt)
    tree_scores.append((ll, rt))
    if (i + 1) % 1000 == 0:
        log(f"  {i+1}/{n_random} scored...")

tree_scores.sort(key=lambda x: -x[0])  # best first
log(f"  Best random LL: {tree_scores[0][0]:.0f}")
log(f"  Ref LL: {ll_ref:.0f}")
log(f"  Ref rank: {sum(1 for ll, _ in tree_scores if ll >= ll_ref)}/{n_random}")

for top_k in [5, 10, 20, 50]:
    top_trees = [t for _, t in tree_scores[:top_k]]
    majority, recovered, false_pos, counts = majority_rule_consensus(top_trees, ref_tree)
    log(f"  Top-{top_k} consensus: {len(majority)} splits, {len(recovered)}/{len(ref_splits)} ref recovered, {len(false_pos)} false positive")

# ===================================================================
# APPROACH 2: Column bootstrap
# ===================================================================
log("\n=== APPROACH 2: Column bootstrap ===")
n_boot = 200

# For each bootstrap replicate:
# 1. Resample columns with replacement
# 2. Build OU scorer on resampled columns
# 3. Score a set of candidate trees (top random + NJ + NNI neighbors)
# 4. Record the best tree

# Pre-generate candidate trees: top-50 random + NJ + ref (as oracle check)
candidates = [t for _, t in tree_scores[:50]] + [nj_tree, ref_tree]
candidate_labels = [f"random_{i}" for i in range(50)] + ["nj", "ref"]
log(f"Candidate pool: {len(candidates)} trees")

boot_best_trees = []
boot_ref_wins = 0

for b in range(n_boot):
    # Resample columns
    col_idx = rng.choice(n_cols, n_cols, replace=True)

    # Build resampled embedding matrix
    boot_values = columns.values[:, col_idx, :]  # (n_taxa, n_cols, embed_dim)
    boot_mask = columns.mask[:, col_idx]

    # Flatten
    n_taxa_b = boot_values.shape[0]
    d_total_b = n_cols * embed_dim
    emb_b = boot_values.reshape(n_taxa_b, d_total_b).astype(np.float64)
    msk_b = np.repeat(boot_mask, embed_dim, axis=1)
    d2p_b = np.zeros(d_total_b, dtype=np.int64)
    for blk in range(max(1, d_total_b // block_size)):
        start = blk * block_size
        end = min(start + block_size, d_total_b)
        d2p_b[start:end] = blk
    n_part_b = int(d2p_b.max()) + 1
    params_b = OUModelParameters(alpha_by_partition=np.ones(n_part_b), sigma2_by_partition=np.full(n_part_b, 0.5))

    bundle_b = build_torch_score_bundle(emb_b, msk_b, d2p_b, params_b, device=device, dtype="float32")
    score_b = bundle_b.score_fn

    # Score all candidates
    best_ll_b = -np.inf
    best_tree_b = None
    best_label_b = None
    for ci, (cand, label) in enumerate(zip(candidates, candidate_labels)):
        ll = score_b(cand)
        if ll > best_ll_b:
            best_ll_b = ll
            best_tree_b = cand
            best_label_b = label

    boot_best_trees.append(best_tree_b)
    if best_label_b == "ref":
        boot_ref_wins += 1

    if (b + 1) % 50 == 0:
        log(f"  Bootstrap {b+1}/{n_boot}: ref wins so far = {boot_ref_wins}/{b+1}")

log(f"\nRef wins {boot_ref_wins}/{n_boot} bootstrap replicates ({100*boot_ref_wins/n_boot:.1f}%)")

# Consensus of bootstrap trees
majority_boot, recovered_boot, false_pos_boot, counts_boot = majority_rule_consensus(boot_best_trees, ref_tree)
log(f"\nBootstrap consensus:")
log(f"  {len(majority_boot)} majority-rule splits")
log(f"  {len(recovered_boot)}/{len(ref_splits)} reference splits recovered")
log(f"  {len(false_pos_boot)} false positive splits")

# Per-split support values
log(f"\nPer-split bootstrap support:")
for sp in sorted(ref_splits, key=lambda s: -counts_boot.get(s, 0)):
    support = counts_boot.get(sp, 0) / n_boot * 100
    log(f"  {sorted(sp)}: {support:.0f}%")

# How many reference splits have >70% support?
high_support = sum(1 for sp in ref_splits if counts_boot.get(sp, 0) / n_boot > 0.7)
med_support = sum(1 for sp in ref_splits if counts_boot.get(sp, 0) / n_boot > 0.5)
log(f"\nRef splits with >70% support: {high_support}/{len(ref_splits)}")
log(f"Ref splits with >50% support: {med_support}/{len(ref_splits)}")

log(f"\n=== SUMMARY ===")
log(f"NJ nRF: {nrf_nj:.3f}")
log(f"Ref tree percentile: 99.8% (from earlier control)")
log(f"Ref is local maximum: NO (11/22 NNI neighbors beat it)")
log(f"Bootstrap ref wins: {boot_ref_wins}/{n_boot}")
log(f"Bootstrap consensus: {len(recovered_boot)}/{len(ref_splits)} ref splits recovered")
log(f"Total time: {time.time()-T0:.0f}s")
