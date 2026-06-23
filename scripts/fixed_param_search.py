"""Fixed-parameter topology search: freeze α, σ², constrain branch lengths.

The OU likelihood at fixed params prefers the true tree by 1.1M nats.
The optimizer destroys this by overfitting branch lengths.
Solution: search topology with frozen continuous parameters.
"""
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "src")

from khopesh.tools.embed_goldtrees import parse_fasta, extract_residue_embeddings
from khopesh.goldtree_registry import get_goldtree_dataset
from khopesh.cli import _parse_newick_simple
from khopesh.embedding_align import pairwise_nw_distances
from khopesh.distance import neighbor_joining, repair_infinite_distances
from khopesh.columns import extract_aligned_columns, columns_to_ou_input
from khopesh.optimize import OUModelParameters, score_ou_model, alternating_refinement
from khopesh.gpu import build_torch_score_bundle, resolve_torch_device
from khopesh.search import nni_hillclimb, stochastic_perturbation
from khopesh.metrics import rf_distance, sampled_quartet_agreement
from khopesh.tree import pairwise_leaf_distances

T0 = time.time()
def log(msg): print(f"[{time.time()-T0:6.1f}s] {msg}", flush=True)

family_id = sys.argv[1] if len(sys.argv) > 1 else "treefam:TF101068"

# --- 1. Load and embed ---
log("Loading ESM-2 650M...")
model, alphabet = torch.hub.load("facebookresearch/esm:main", "esm2_t33_650M_UR50D")
batch_converter = alphabet.get_batch_converter()
model = model.eval().to("mps")
log("Model loaded")

ds = get_goldtree_dataset("data/goldtrees/processed", family_id)
records = parse_fasta(ds.fasta_path)
newick = ds.reference_newick_path.read_text().strip()
ref_tree = _parse_newick_simple(newick)
labels = [l for l, _ in records]
n = len(records)
log(f"Family {family_id}: {n} sequences")

log("Embedding...")
clouds = extract_residue_embeddings(
    records, model, alphabet, batch_converter, 33, torch.device("mps"), batch_size=4
)
log("Embedded")

# --- 2. NJ init tree ---
log("NW distances...")
D_nw = pairwise_nw_distances(clouds, gap_open=-50.0, gap_extend=-25.0)
D_rep = repair_infinite_distances(D_nw)
nj_res = neighbor_joining(D_rep, labels=labels)
init_tree = nj_res.tree
nrf_init = rf_distance(ref_tree, init_tree, normalize=True)
log(f"NJ init: nRF={nrf_init:.3f}")

# --- 3. Aligned columns ---
log("Star alignment...")
columns = extract_aligned_columns(clouds, gap_open=-100.0, gap_extend=-50.0)
target_partitions = 10
block_size = max(1, (columns.n_columns * columns.embed_dim) // target_partitions)
emb, msk, d2p = columns_to_ou_input(columns, block_size=block_size)
n_part = int(d2p.max()) + 1
d_total = emb.shape[1]
log(f"Aligned: {columns.n_columns} cols × {columns.embed_dim}D = {d_total}D, {n_part} partitions")

# --- 4. Estimate params on init tree (ONE round only) ---
log("Estimating params on init tree (1 round)...")
params = OUModelParameters(
    alpha_by_partition=np.ones(n_part),
    sigma2_by_partition=np.full(n_part, 0.5),
)
ref_result = alternating_refinement(init_tree, emb, msk, d2p, params, rounds=1)
estimated_params = ref_result.params
estimated_tree = ref_result.tree
log(f"Estimated: α={estimated_params.alpha_by_partition.mean():.4f}, σ²={estimated_params.sigma2_by_partition.mean():.6f}")

# --- 5. FREEZE params, build GPU scorer ---
log("Freezing params, building GPU scorer...")
device = resolve_torch_device("auto")
frozen_bundle = build_torch_score_bundle(emb, msk, d2p, estimated_params, device=device, dtype="float32")
frozen_score = frozen_bundle.score_fn

# Score init tree and reference tree with frozen params
ll_init = frozen_score(init_tree)
ll_ref = frozen_score(ref_tree)
log(f"Frozen-param LL: init={ll_init:.0f}, reference={ll_ref:.0f}, gap={ll_ref-ll_init:.0f}")

# Also score the branch-length-optimized tree
ll_opt = frozen_score(estimated_tree)
log(f"Frozen-param LL after branch opt: {ll_opt:.0f}")

# --- 6. Fixed-param NNI search ---
log("NNI search with FROZEN params...")
best_tree = estimated_tree
best_ll = ll_opt
nrf_best = rf_distance(ref_tree, best_tree, normalize=True)

for nni_round in range(10):
    sr = nni_hillclimb(best_tree, frozen_score, max_rounds=5)
    nrf_new = rf_distance(ref_tree, sr.tree, normalize=True)
    if sr.log_likelihood > best_ll + 1e-6:
        delta_nrf = nrf_best - nrf_new
        best_tree = sr.tree
        best_ll = sr.log_likelihood
        nrf_best = nrf_new
        log(f"  NNI round {nni_round}: LL={best_ll:.0f}, nRF={nrf_best:.3f} (Δ={delta_nrf:+.3f})")
    else:
        log(f"  NNI round {nni_round}: no improvement, trying perturbation...")
        # Stochastic perturbation
        sp_result = stochastic_perturbation(
            best_tree, frozen_score,
            perturbation_fraction=0.3,
            n_perturbations=10,
            nni_rounds_after=5,
            seed=nni_round,
        )
        nrf_sp = rf_distance(ref_tree, sp_result.tree, normalize=True)
        if sp_result.log_likelihood > best_ll + 1e-6:
            delta_nrf = nrf_best - nrf_sp
            best_tree = sp_result.tree
            best_ll = sp_result.log_likelihood
            nrf_best = nrf_sp
            log(f"  Perturbation: LL={best_ll:.0f}, nRF={nrf_best:.3f} (Δ={delta_nrf:+.3f})")
        else:
            log(f"  Perturbation: no improvement, converged")
            break

# --- 7. Gentle branch length refinement (0.5x-2x bounds) ---
log("Gentle branch length refinement (0.5x-2x bounds)...")
from khopesh.optimize import optimize_branch_lengths_coordinate

# Create a constrained version: clamp each edge to [0.5*original, 2*original]
gentle_tree = best_tree
gentle_ll = best_ll
for edge_idx in range(len(gentle_tree.edges)):
    _, _, t_cur = gentle_tree.edges[edge_idx]
    lo = max(1e-6, t_cur * 0.5)
    hi = t_cur * 2.0
    best_t = t_cur
    best_s = gentle_ll
    for log_t in np.linspace(np.log(lo), np.log(hi), 6):
        trial = gentle_tree.with_edge_length(edge_idx, float(np.exp(log_t)))
        s = frozen_score(trial)
        if s > best_s:
            best_s = s
            best_t = float(np.exp(log_t))
    if best_s > gentle_ll + 1e-6:
        gentle_tree = gentle_tree.with_edge_length(edge_idx, best_t)
        gentle_ll = best_s

nrf_gentle = rf_distance(ref_tree, gentle_tree, normalize=True)
log(f"After gentle refinement: LL={gentle_ll:.0f}, nRF={nrf_gentle:.3f}")

# --- 8. Final result ---
nrf_final = rf_distance(ref_tree, gentle_tree, normalize=True)
qa_final = sampled_quartet_agreement(ref_tree, gentle_tree, n_samples=10000)
log("=" * 60)
log(f"Init nRF:     {nrf_init:.3f}")
log(f"Fixed-search: {nrf_best:.3f}")
log(f"Final nRF:    {nrf_final:.3f}")
log(f"Quartet:      {qa_final:.3f}")
log(f"Final LL:     {gentle_ll:.0f}")
log(f"Ref tree LL:  {ll_ref:.0f} (frozen params)")
log(f"TOTAL TIME:   {time.time()-T0:.0f}s")
