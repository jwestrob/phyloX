"""Fixed-param OU topology search across all 100 TreeFam families.

Uses saved per-residue embeddings. No ESM-2 model loading needed.
Protocol: load clouds → NW → NJ init → star-align → OU at fixed α=1, σ²=0.5
→ NNI + stochastic perturbation → report nRF improvement.
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")

from khopesh.cli import _parse_newick_simple
from khopesh.embedding_align import pairwise_nw_distances
from khopesh.distance import neighbor_joining, repair_infinite_distances
from khopesh.columns import extract_aligned_columns, columns_to_ou_input
from khopesh.optimize import OUModelParameters
from khopesh.gpu import build_torch_score_bundle, resolve_torch_device
from khopesh.search import nni_hillclimb, stochastic_perturbation
from khopesh.metrics import rf_distance, sampled_quartet_agreement

T0 = time.time()


def log(msg):
    print(f"[{time.time()-T0:7.1f}s] {msg}", flush=True)


def process_family(npz_path, device):
    """Run fixed-param search on one family. Returns result dict or None."""
    data = np.load(npz_path, allow_pickle=True)
    clouds = list(data["per_residue"])
    newick = str(data["reference_tree_newick"])
    fam_id = str(data["family_id"])
    n = len(clouds)

    ref_tree = _parse_newick_simple(newick)
    if ref_tree is None:
        return None

    t0 = time.time()

    # NW distances → NJ init
    D_nw = pairwise_nw_distances(clouds, gap_open=-50.0, gap_extend=-25.0)
    D_rep = repair_infinite_distances(D_nw) if np.any(~np.isfinite(D_nw)) else D_nw
    init_tree = neighbor_joining(D_rep).tree
    nrf_init = rf_distance(ref_tree, init_tree, normalize=True)
    t_nw = time.time() - t0

    # Star alignment → columns
    t1 = time.time()
    columns = extract_aligned_columns(clouds, gap_open=-100.0, gap_extend=-50.0)
    target_parts = 10
    block_size = max(1, (columns.n_columns * columns.embed_dim) // target_parts)
    emb, msk, d2p = columns_to_ou_input(columns, block_size=block_size)
    n_part = int(d2p.max()) + 1
    t_align = time.time() - t1

    # Fixed params + GPU scorer
    params = OUModelParameters(
        alpha_by_partition=np.ones(n_part),
        sigma2_by_partition=np.full(n_part, 0.5),
    )
    bundle = build_torch_score_bundle(emb, msk, d2p, params, device=device, dtype="float32")
    frozen_score = bundle.score_fn

    # OU discrimination: score BOTH trees at fixed params (costs nothing)
    ll_nj = frozen_score(init_tree)
    ll_ref = frozen_score(ref_tree)
    ref_wins = ll_ref > ll_nj

    # Fixed-param NNI + perturbation (scale effort by family size)
    t2 = time.time()
    best_tree = init_tree
    best_ll = ll_nj
    n_perturb = 5 if n <= 30 else 3  # fewer perturbations for large families

    for rnd in range(6):
        sr = nni_hillclimb(best_tree, frozen_score, max_rounds=3)
        if sr.log_likelihood > best_ll + 1e-6:
            best_tree = sr.tree
            best_ll = sr.log_likelihood
        else:
            sp = stochastic_perturbation(
                best_tree, frozen_score,
                perturbation_fraction=0.3,
                n_perturbations=n_perturb,
                nni_rounds_after=3,
                seed=rnd,
            )
            if sp.log_likelihood > best_ll + 1e-6:
                best_tree = sp.tree
                best_ll = sp.log_likelihood
            else:
                break

    t_search = time.time() - t2
    nrf_final = rf_distance(ref_tree, best_tree, normalize=True)
    qa_final = sampled_quartet_agreement(ref_tree, best_tree, n_samples=5000)
    dt = time.time() - t0

    return {
        "family": fam_id, "n": n, "n_cols": columns.n_columns,
        "nrf_init": nrf_init, "nrf_final": nrf_final,
        "delta_nrf": nrf_init - nrf_final,
        "quartet": qa_final,
        "ll_nj": ll_nj, "ll_ref": ll_ref, "ll_gap": ll_ref - ll_nj,
        "ref_wins": ref_wins,
        "t_nw": t_nw, "t_align": t_align, "t_search": t_search, "t_total": dt,
    }


# --- Main ---
data_dir = Path("data/perresidue_650m")
# Sort by file size (proxy for n_seqs) — small families first for fast results
npz_files = sorted(data_dir.glob("*.npz"), key=lambda p: p.stat().st_size)
log(f"Found {len(npz_files)} families (sorted smallest first)")

device = resolve_torch_device("auto")
log(f"Device: {device}")

results = []
for idx, npz_path in enumerate(npz_files):
    r = process_family(npz_path, device)
    if r is None:
        log(f"[{idx+1:3d}/100] {npz_path.stem} — SKIPPED")
        continue

    results.append(r)
    improved = "IMPROVED" if r["delta_nrf"] > 0.001 else "same"
    ref_tag = "REF+" if r["ref_wins"] else "NJ+"
    log(
        f"[{idx+1:3d}/100] {r['family']:<20} n={r['n']:>3} "
        f"nRF: {r['nrf_init']:.3f}→{r['nrf_final']:.3f} ({r['delta_nrf']:+.3f}) "
        f"qa={r['quartet']:.3f} {ref_tag} gap={r['ll_gap']:+.0f} "
        f"[{r['t_total']:.0f}s] {improved}"
    )

# --- Summary ---
import pandas as pd

df = pd.DataFrame(results)
log("\n" + "=" * 80)
log("FIXED-PARAM OU TOPOLOGY SEARCH — 100 TreeFam families")
log("=" * 80)
log(f"Families: {len(df)}")
log(f"\nnRF before (NJ init):  mean={df.nrf_init.mean():.3f}  median={df.nrf_init.median():.3f}")
log(f"nRF after (OU search): mean={df.nrf_final.mean():.3f}  median={df.nrf_final.median():.3f}")
log(f"Delta nRF:             mean={df.delta_nrf.mean():.4f}  median={df.delta_nrf.median():.4f}")
log(f"\nFamilies improved:     {(df.delta_nrf > 0.001).sum()}")
log(f"Families same:         {(abs(df.delta_nrf) <= 0.001).sum()}")
log(f"Families worse:        {(df.delta_nrf < -0.001).sum()}")
log(f"\nnRF < 1.0 before: {(df.nrf_init < 1.0).sum()}  after: {(df.nrf_final < 1.0).sum()}")
log(f"nRF < 0.9 before: {(df.nrf_init < 0.9).sum()}  after: {(df.nrf_final < 0.9).sum()}")
log(f"nRF < 0.8 before: {(df.nrf_init < 0.8).sum()}  after: {(df.nrf_final < 0.8).sum()}")
log(f"nRF < 0.5 before: {(df.nrf_init < 0.5).sum()}  after: {(df.nrf_final < 0.5).sum()}")
log(f"\nQuartet agreement: mean={df.quartet.mean():.3f}  (random=0.333)")
log(f"\nOU DISCRIMINATION (fixed params, no search):")
log(f"  Ref tree wins: {df.ref_wins.sum()}/100")
log(f"  Mean LL gap (ref - NJ): {df.ll_gap.mean():.0f}")
log(f"  Median LL gap: {df.ll_gap.median():.0f}")
log(f"\nTiming: mean={df.t_total.mean():.0f}s  median={df.t_total.median():.0f}s  total={df.t_total.sum():.0f}s")

log(f"\nTop 15 most improved families:")
top = df.nlargest(15, "delta_nrf")[["family", "n", "nrf_init", "nrf_final", "delta_nrf", "quartet", "t_total"]]
log(top.to_string(index=False))

log(f"\nTop 10 best final nRF:")
best = df.nsmallest(10, "nrf_final")[["family", "n", "nrf_init", "nrf_final", "delta_nrf", "quartet"]]
log(best.to_string(index=False))

log(f"\nTotal wall time: {time.time()-T0:.0f}s")
df.to_csv("data/fixed_param_survey_100.csv", index=False)
log("Saved to data/fixed_param_survey_100.csv")
