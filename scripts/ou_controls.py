"""Critical controls for the OU discrimination result.

Control 1: Where does the reference tree rank among random trees?
Control 2: Does LL decrease monotonically with NNI distance from truth?
"""
import sys
import time
import numpy as np

sys.path.insert(0, "src")

from khopesh.cli import _parse_newick_simple
from khopesh.embedding_align import pairwise_nw_distances
from khopesh.distance import neighbor_joining, repair_infinite_distances
from khopesh.columns import extract_aligned_columns, columns_to_ou_input
from khopesh.optimize import OUModelParameters
from khopesh.gpu import build_torch_score_bundle, resolve_torch_device
from khopesh.search import enumerate_nni_moves, apply_nni_swap
from khopesh.metrics import rf_distance
from khopesh.tree import PhyloTree

T0 = time.time()
def log(msg): print(f"[{time.time()-T0:5.1f}s] {msg}", flush=True)


def random_tree(n_taxa: int, rng: np.random.Generator) -> PhyloTree:
    """Generate a random binary tree topology with n_taxa leaves."""
    # Random distance matrix → NJ gives a random-ish topology
    D = rng.uniform(0.1, 2.0, (n_taxa, n_taxa))
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0)
    return neighbor_joining(D).tree


def random_tree_with_ref_blens(ref_tree: PhyloTree, rng: np.random.Generator) -> PhyloTree:
    """Random topology but with branch lengths sampled from the ref tree's distribution."""
    n_taxa = ref_tree.leaf_count
    ref_blens = np.array([t for _, _, t in ref_tree.edges])
    mean_blen = ref_blens.mean()
    std_blen = ref_blens.std()

    D = rng.uniform(0.1, 2.0, (n_taxa, n_taxa))
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0)
    tree = neighbor_joining(D).tree

    # Replace branch lengths with samples from ref distribution
    new_edges = []
    for u, v, _ in tree.edges:
        blen = max(1e-6, rng.normal(mean_blen, max(std_blen, 1e-6)))
        new_edges.append((u, v, blen))
    return PhyloTree(num_nodes=tree.num_nodes, edges=new_edges, leaf_count=tree.leaf_count)


# --- Load family ---
family_id = sys.argv[1] if len(sys.argv) > 1 else "treefam_TF101068"
log(f"Loading {family_id}...")
data = np.load(f"data/perresidue_650m/{family_id}.npz", allow_pickle=True)
clouds = list(data["per_residue"])
newick = str(data["reference_tree_newick"])
ref_tree = _parse_newick_simple(newick)
n = len(clouds)
log(f"Loaded: {n} seqs")

# --- NW + NJ init ---
log("NW distances...")
D_nw = pairwise_nw_distances(clouds, gap_open=-50.0, gap_extend=-25.0)
D_rep = repair_infinite_distances(D_nw)
nj_tree = neighbor_joining(D_rep).tree
log("NJ tree built")

# --- Aligned columns + frozen OU scorer ---
log("Star alignment...")
columns = extract_aligned_columns(clouds, gap_open=-100.0, gap_extend=-50.0)
block_size = max(1, (columns.n_columns * columns.embed_dim) // 10)
emb, msk, d2p = columns_to_ou_input(columns, block_size=block_size)
n_part = int(d2p.max()) + 1
params = OUModelParameters(alpha_by_partition=np.ones(n_part), sigma2_by_partition=np.full(n_part, 0.5))
device = resolve_torch_device("auto")
bundle = build_torch_score_bundle(emb, msk, d2p, params, device=device, dtype="float32")
score = bundle.score_fn
log(f"Scorer ready: {emb.shape[1]}D, {n_part} partitions")

# Score reference and NJ trees
ll_ref = score(ref_tree)
ll_nj = score(nj_tree)
nrf_nj = rf_distance(ref_tree, nj_tree, normalize=True)
log(f"LL(ref)={ll_ref:.0f}, LL(NJ)={ll_nj:.0f}, gap={ll_ref-ll_nj:+.0f}, NJ nRF={nrf_nj:.3f}")

# ==========================================================
# CONTROL 1: Rank of reference tree among random trees
# ==========================================================
log("\n=== CONTROL 1: Reference tree rank among random trees ===")
n_random = 500
rng = np.random.default_rng(42)
random_lls = []

for i in range(n_random):
    rtree = random_tree_with_ref_blens(ref_tree, rng)
    ll = score(rtree)
    random_lls.append(ll)
    if (i + 1) % 100 == 0:
        log(f"  Scored {i+1}/{n_random} random trees...")

random_lls = np.array(random_lls)
rank = (random_lls >= ll_ref).sum()  # how many random trees beat the reference
percentile = 100.0 * (1.0 - rank / n_random)

log(f"\nResults:")
log(f"  LL(ref)     = {ll_ref:.0f}")
log(f"  LL(NJ)      = {ll_nj:.0f}")
log(f"  Random LLs: mean={random_lls.mean():.0f}, std={random_lls.std():.0f}")
log(f"  Random LLs: min={random_lls.min():.0f}, max={random_lls.max():.0f}")
log(f"  Random trees beating ref: {rank}/{n_random}")
log(f"  Reference tree percentile: {percentile:.1f}%")
log(f"  NJ rank: {(random_lls >= ll_nj).sum()}/{n_random} beat NJ")

# ==========================================================
# CONTROL 2: LL vs NNI distance from reference tree
# ==========================================================
log("\n=== CONTROL 2: LL vs topological distance from reference ===")

# Distance 0: the reference tree itself
ll_at_distance = {0: [ll_ref]}

# Distance 1: all NNI neighbors of the reference tree
log("Scoring NNI neighbors of reference tree (distance=1)...")
nni_moves = enumerate_nni_moves(ref_tree, score)
ll_at_distance[1] = []
for move in nni_moves:
    for alt_tree in move.alternatives:
        ll = score(alt_tree)
        ll_at_distance[1].append(ll)
log(f"  {len(ll_at_distance[1])} trees at distance 1")

# Distance 2: NNI neighbors of NNI neighbors
log("Scoring distance-2 trees (sample)...")
ll_at_distance[2] = []
rng2 = np.random.default_rng(123)
# Sample up to 50 distance-1 trees, then get their NNI neighbors
d1_trees = []
for move in nni_moves:
    for alt in move.alternatives:
        d1_trees.append(alt)
if len(d1_trees) > 30:
    indices = rng2.choice(len(d1_trees), 30, replace=False)
    d1_sample = [d1_trees[i] for i in indices]
else:
    d1_sample = d1_trees

for d1_tree in d1_sample:
    moves2 = enumerate_nni_moves(d1_tree, score)
    for move2 in moves2[:3]:  # sample 3 moves per tree
        for alt2 in move2.alternatives:
            ll = score(alt2)
            ll_at_distance[2].append(ll)
log(f"  {len(ll_at_distance[2])} trees at distance 2")

# Distance 3: sample
log("Scoring distance-3 trees (sample)...")
ll_at_distance[3] = []
d2_trees = []
for d1_tree in d1_sample[:10]:
    moves2 = enumerate_nni_moves(d1_tree, score)
    for move2 in moves2[:2]:
        for alt2 in move2.alternatives:
            d2_trees.append(alt2)
if len(d2_trees) > 20:
    d2_sample = [d2_trees[i] for i in rng2.choice(len(d2_trees), 20, replace=False)]
else:
    d2_sample = d2_trees

for d2_tree in d2_sample:
    moves3 = enumerate_nni_moves(d2_tree, score)
    for move3 in moves3[:2]:
        for alt3 in move3.alternatives:
            ll = score(alt3)
            ll_at_distance[3].append(ll)
log(f"  {len(ll_at_distance[3])} trees at distance 3")

log("\nLL vs NNI distance from reference:")
for dist in sorted(ll_at_distance):
    lls = np.array(ll_at_distance[dist])
    n_better = (lls > ll_ref).sum()
    log(f"  Distance {dist}: n={len(lls):>4}, mean={lls.mean():.0f}, "
        f"best={lls.max():.0f}, beating_ref={n_better}/{len(lls)}")

# Does any tree at distance 1-3 beat the reference?
all_nearby = np.concatenate([ll_at_distance[d] for d in [1, 2, 3]])
n_nearby_better = (all_nearby > ll_ref).sum()
log(f"\n  Trees within NNI distance 1-3 beating reference: {n_nearby_better}/{len(all_nearby)}")
log(f"  Reference is local maximum: {'YES' if n_nearby_better == 0 else 'NO'}")

log(f"\n=== SUMMARY ===")
log(f"  Ref tree percentile among random: {percentile:.1f}%")
log(f"  Ref tree is local LL maximum: {'YES' if n_nearby_better == 0 else 'NO'}")
log(f"  Time: {time.time()-T0:.0f}s")
