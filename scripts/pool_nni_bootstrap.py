"""Pool + NNI refinement + bootstrap consensus.

1. Generate N random trees
2. NNI-refine each with single-LL frozen scoring (fast, gets into good basins)
3. Take top-K by LL
4. Bootstrap-score the top-K (column resampling)
5. Majority-rule consensus of bootstrap winners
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
from khopesh.tree import PhyloTree

T0 = time.time()
def log(msg): print(f"[{time.time()-T0:5.1f}s] {msg}", flush=True)


def random_tree(n_taxa, rng):
    D = rng.uniform(0.1, 2.0, (n_taxa, n_taxa))
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0)
    return neighbor_joining(D).tree


# --- Load ---
family_id = sys.argv[1] if len(sys.argv) > 1 else "treefam_TF101068"
log(f"Loading {family_id}...")
data = np.load(f"data/perresidue_650m/{family_id}.npz", allow_pickle=True)
clouds = list(data["per_residue"])
newick = str(data["reference_tree_newick"])
ref_tree = _parse_newick_simple(newick)
labels = list(data["labels"])
n = len(clouds)
log(f"{n} sequences")

# --- Align + scorer ---
log("Star alignment...")
columns = extract_aligned_columns(clouds, gap_open=-100.0, gap_extend=-50.0)
n_cols = columns.n_columns
embed_dim = columns.embed_dim
block_size = max(1, (n_cols * embed_dim) // 10)
emb, msk, d2p = columns_to_ou_input(columns, block_size=block_size)
n_part = int(d2p.max()) + 1
params = OUModelParameters(alpha_by_partition=np.ones(n_part), sigma2_by_partition=np.full(n_part, 0.5))
device = resolve_torch_device("auto")
bundle = build_torch_score_bundle(emb, msk, d2p, params, device=device, dtype="float32")
score_fn = bundle.score_fn
log(f"Aligned: {n_cols} cols x {embed_dim}D, scorer ready on {device}")

# Reference scores
ll_ref = score_fn(ref_tree)
ref_splits = bipartition_splits(ref_tree)
log(f"LL(ref)={ll_ref:.0f}, {len(ref_splits)} ref splits")

# --- Step 1: Generate random pool ---
n_pool = 200
rng = np.random.default_rng(42)
log(f"\nStep 1: Generating {n_pool} random trees...")
pool = []
for i in range(n_pool):
    rt = random_tree(n, rng)
    ll = score_fn(rt)
    pool.append((ll, rt))
pool.sort(key=lambda x: -x[0])
log(f"  Best random: {pool[0][0]:.0f}, worst: {pool[-1][0]:.0f}")
log(f"  Ref rank in pool: {sum(1 for ll, _ in pool if ll >= ll_ref)}")

# --- Step 2: NNI-refine top candidates ---
n_refine = 30
log(f"\nStep 2: NNI-refining top {n_refine} trees...")
refined = []
for i, (ll, tree) in enumerate(pool[:n_refine]):
    sr = nni_hillclimb(tree, score_fn, max_rounds=5)
    refined.append((sr.log_likelihood, sr.tree))
    if (i + 1) % 10 == 0:
        log(f"  Refined {i+1}/{n_refine}...")

# Also NNI-refine the NJ tree
D_nw = pairwise_nw_distances(clouds, gap_open=-50.0, gap_extend=-25.0)
nj_tree = neighbor_joining(repair_infinite_distances(D_nw)).tree
sr_nj = nni_hillclimb(nj_tree, score_fn, max_rounds=5)
refined.append((sr_nj.log_likelihood, sr_nj.tree))

refined.sort(key=lambda x: -x[0])
log(f"  Best refined: {refined[0][0]:.0f}")
log(f"  Ref would rank: {sum(1 for ll, _ in refined if ll >= ll_ref)}")

# --- Step 3: Take top-K for bootstrap ---
top_k = 20
candidates = [t for _, t in refined[:top_k]]
candidate_labels = [f"refined_{i}" for i in range(top_k)]
log(f"\nStep 3: Top-{top_k} candidates selected")

# How many ref splits does each candidate have?
for i, cand in enumerate(candidates[:5]):
    cand_splits = bipartition_splits(cand)
    overlap = cand_splits & ref_splits
    nrf = rf_distance(ref_tree, cand, normalize=True)
    log(f"  Candidate {i}: nRF={nrf:.3f}, {len(overlap)}/{len(ref_splits)} ref splits, LL={refined[i][0]:.0f}")

# --- Step 4: Column bootstrap scoring ---
n_boot = 200
log(f"\nStep 4: Column bootstrap ({n_boot} replicates, {len(candidates)} candidates)...")

boot_winners = []
for b in range(n_boot):
    col_idx = rng.choice(n_cols, n_cols, replace=True)
    bv = columns.values[:, col_idx, :]
    bm = columns.mask[:, col_idx]
    d_total_b = n_cols * embed_dim
    emb_b = bv.reshape(n, d_total_b).astype(np.float64)
    msk_b = np.repeat(bm, embed_dim, axis=1)
    params_b = params
    bb = build_torch_score_bundle(emb_b, msk_b, d2p, params_b, device=device, dtype="float32")
    score_b = bb.score_fn

    best_ll_b = -np.inf
    best_idx_b = -1
    for ci, cand in enumerate(candidates):
        ll = score_b(cand)
        if ll > best_ll_b:
            best_ll_b = ll
            best_idx_b = ci

    boot_winners.append(best_idx_b)
    if (b + 1) % 50 == 0:
        counts = Counter(boot_winners)
        log(f"  Bootstrap {b+1}/{n_boot}: top winner = candidate {counts.most_common(1)[0][0]} ({counts.most_common(1)[0][1]} wins)")

# --- Step 5: Consensus ---
log(f"\nStep 5: Consensus from {n_boot} bootstrap replicates...")
winner_counts = Counter(boot_winners)
log(f"  Winner distribution: {winner_counts.most_common(5)}")

# Build majority-rule consensus from bootstrap winners
boot_trees = [candidates[i] for i in boot_winners]
split_counts = Counter()
for t in boot_trees:
    for sp in bipartition_splits(t):
        split_counts[sp] += 1

majority_splits = {sp for sp, c in split_counts.items() if c > n_boot / 2}
recovered = majority_splits & ref_splits
false_pos = majority_splits - ref_splits
missed = ref_splits - majority_splits

log(f"\nConsensus result:")
log(f"  {len(majority_splits)} majority-rule splits")
log(f"  {len(recovered)}/{len(ref_splits)} reference splits recovered")
log(f"  {len(false_pos)} false positive splits")

# Per-split support
log(f"\nPer-split support:")
for sp in sorted(ref_splits, key=lambda s: -split_counts.get(s, 0)):
    support = split_counts.get(sp, 0) / n_boot * 100
    status = "OK" if sp in recovered else "MISSED"
    log(f"  {sorted(sp)}: {support:.0f}% {status}")

high = sum(1 for sp in ref_splits if split_counts.get(sp, 0) / n_boot > 0.7)
med = sum(1 for sp in ref_splits if split_counts.get(sp, 0) / n_boot > 0.5)

# NJ baseline
nrf_nj = rf_distance(ref_tree, nj_tree, normalize=True)

log(f"\n=== SUMMARY ===")
log(f"NJ nRF: {nrf_nj:.3f}")
log(f"Consensus: {len(recovered)}/{len(ref_splits)} ref splits, {len(false_pos)} false pos")
log(f"Splits >70% support: {high}/{len(ref_splits)}")
log(f"Splits >50% support: {med}/{len(ref_splits)}")
log(f"Total time: {time.time()-T0:.0f}s")
