"""Test the full ML pipeline on a single TreeFam family with progress markers."""
from __future__ import annotations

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
from khopesh.optimize import OUModelParameters, alternating_refinement
from khopesh.gpu import build_torch_score_bundle, resolve_torch_device
from khopesh.search import nni_hillclimb, spr_escape_move
from khopesh.metrics import rf_distance, sampled_quartet_agreement


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


T0 = time.time()

# --- 1. Load model ---
log("Loading ESM-2 650M...")
model, alphabet = torch.hub.load("facebookresearch/esm:main", "esm2_t33_650M_UR50D")
batch_converter = alphabet.get_batch_converter()
model = model.eval().to("mps")
log("Model loaded")

# --- 2. Load family ---
family_id = sys.argv[1] if len(sys.argv) > 1 else "treefam:TF101068"
ds = get_goldtree_dataset("data/goldtrees/processed", family_id)
records = parse_fasta(ds.fasta_path)
newick = ds.reference_newick_path.read_text().strip()
ref_tree = _parse_newick_simple(newick)
labels = [l for l, _ in records]
n = len(records)
log(f"Family {family_id}: {n} sequences")

# --- 3. Embed ---
log("Embedding sequences...")
clouds = extract_residue_embeddings(
    records, model, alphabet, batch_converter, 33, torch.device("mps"), batch_size=4
)
log(f"Embedded: {n} seqs, shapes {clouds[0].shape}")

# --- 4. NW pairwise distances ---
log("Computing NW pairwise distances...")
D = pairwise_nw_distances(clouds, gap_open=-50.0, gap_extend=-25.0)
log("NW distances done")

# --- 5. NJ init tree ---
D_rep = repair_infinite_distances(D)
nj_res = neighbor_joining(D_rep, labels=labels)
init_tree = nj_res.tree
nrf_init = rf_distance(ref_tree, init_tree, normalize=True)
log(f"NJ init tree: nRF={nrf_init:.3f}")

# --- 6. Star alignment ---
log("Star-aligning (NW traceback for each pair)...")
columns = extract_aligned_columns(clouds, gap_open=-100.0, gap_extend=-50.0)
log(f"Aligned: {columns.n_columns} columns x {columns.embed_dim}D")

# Use large blocks to keep partition count low (fast param optimization)
# 10 partitions = good tradeoff between model flexibility and speed
target_partitions = 10
block_size = max(1, (columns.n_columns * columns.embed_dim) // target_partitions)
emb, msk, d2p = columns_to_ou_input(columns, block_size=block_size)
n_part = int(d2p.max()) + 1
d_total = emb.shape[1]
log(f"OU input: {d_total}D, {n_part} partitions (block_size={block_size})")

# --- 7. GPU setup ---
device = resolve_torch_device("auto")
params = OUModelParameters(
    alpha_by_partition=np.ones(n_part),
    sigma2_by_partition=np.full(n_part, 0.5),
)

def make_score_fn(p):
    bundle = build_torch_score_bundle(emb, msk, d2p, p, device=device, dtype="float32")
    return bundle.score_fn

init_ll = make_score_fn(params)(init_tree)
log(f"GPU ({device}): init LL={init_ll:.0f}")

# --- 8. Alternating refinement ---
log("Alternating refinement (3 rounds, GPU-accelerated)...")
t_ref_start = time.time()
ref_result = alternating_refinement(
    init_tree, emb, msk, d2p, params, rounds=3,
    score_fn=make_score_fn(params),
    score_fn_factory=make_score_fn,
)
best_tree = ref_result.tree
best_ll = ref_result.log_likelihood
best_params = ref_result.params
t_ref_end = time.time()
nrf_ref = rf_distance(ref_tree, best_tree, normalize=True)
log(f"Refinement done: LL={best_ll:.0f}, nRF={nrf_ref:.3f}")
log(f"  alpha={best_params.alpha_by_partition[0]:.4f}, sigma2={best_params.sigma2_by_partition[0]:.6f}")
log(f"  Sub-step timings from history:")
for rec in ref_result.history:
    log(f"    {rec.step} iter={rec.iteration}: LL={rec.log_likelihood:.2f}")
log(f"  Alternating refinement wall time: {t_ref_end - t_ref_start:.2f}s")

# --- 9. NNI + SPR search ---
ml_use_spr = True
log(f"NNI topology search (SPR escape={'ON' if ml_use_spr else 'OFF'})...")
score_fn = make_score_fn(best_params)
for nni_round in range(5):
    t_nni_start = time.time()
    log(f"  NNI round {nni_round}...")
    sr = nni_hillclimb(best_tree, score_fn, max_rounds=3)
    t_nni_end = time.time()
    nrf_new = rf_distance(ref_tree, sr.tree, normalize=True)
    nni_improved = sr.log_likelihood > best_ll + 1e-6

    if nni_improved:
        best_tree = sr.tree
        best_ll = sr.log_likelihood
        log(f"  NNI round {nni_round}: LL={best_ll:.0f}, nRF={nrf_new:.3f} ({t_nni_end - t_nni_start:.2f}s)")
    elif ml_use_spr:
        log(f"  NNI round {nni_round}: no improvement, trying SPR escape...")
        t_spr_start = time.time()
        spr_tree, spr_score = spr_escape_move(best_tree, score_fn, current_score=best_ll)
        t_spr_end = time.time()
        if spr_score > best_ll + 1e-6:
            best_tree = spr_tree
            best_ll = spr_score
            nrf_spr = rf_distance(ref_tree, best_tree, normalize=True)
            log(f"  SPR escape: LL={best_ll:.0f}, nRF={nrf_spr:.3f} ({t_spr_end - t_spr_start:.2f}s)")
        else:
            log(f"  SPR escape: no improvement ({t_spr_end - t_spr_start:.2f}s), stopping")
            break
    else:
        log(f"  NNI round {nni_round}: no improvement, stopping")
        break

    t_reopt_start = time.time()
    ref_result = alternating_refinement(
        best_tree, emb, msk, d2p, best_params, rounds=2,
        score_fn=make_score_fn(best_params),
        score_fn_factory=make_score_fn,
    )
    best_tree = ref_result.tree
    best_ll = ref_result.log_likelihood
    best_params = ref_result.params
    score_fn = make_score_fn(best_params)
    t_reopt_end = time.time()
    log(f"  Re-optimization: LL={best_ll:.0f} ({t_reopt_end - t_reopt_start:.2f}s)")

# --- 10. Final result ---
nrf_final = rf_distance(ref_tree, best_tree, normalize=True)
qa_final = sampled_quartet_agreement(ref_tree, best_tree, n_samples=5000)
log("=" * 50)
log(f"Init nRF:  {nrf_init:.3f}")
log(f"Final nRF: {nrf_final:.3f}")
log(f"Quartet:   {qa_final:.3f}")
log(f"Final LL:  {best_ll:.0f}")
log(f"TOTAL TIME: {time.time() - T0:.1f}s")
