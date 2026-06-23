"""Run NW survey on saved per-residue embeddings. No GPU needed."""
import sys, time, numpy as np
from pathlib import Path
sys.path.insert(0, "src")

from khopesh.cli import _parse_newick_simple
from khopesh.embedding_align import pairwise_nw_distances
from khopesh.distance import neighbor_joining, repair_infinite_distances
from khopesh.metrics import rf_distance, sampled_quartet_agreement
from khopesh.tree import pairwise_leaf_distances
from khopesh.mantel import mantel_test

T0 = time.time()
def log(msg): print(f"[{time.time()-T0:6.1f}s] {msg}", flush=True)

def four_point_violations(D, n_samples=3000, seed=42):
    rng = np.random.default_rng(seed)
    n = D.shape[0]
    if n < 4: return 0.0
    v = 0
    for _ in range(n_samples):
        idx = rng.choice(n, 4, replace=False)
        i,j,k,l = idx
        sums = sorted([D[i,j]+D[k,l], D[i,k]+D[j,l], D[i,l]+D[j,k]])
        if abs(sums[2]-sums[1]) > 0.01 * max(sums[2], 1e-10):
            v += 1
    return v / n_samples

data_dir = Path("data/perresidue_650m")
npz_files = sorted(data_dir.glob("*.npz"))
log(f"Found {len(npz_files)} saved families")

results = []
for idx, npz_path in enumerate(npz_files):
    data = np.load(npz_path, allow_pickle=True)
    clouds = list(data["per_residue"])
    newick = str(data["reference_tree_newick"])
    fam_id = str(data["family_id"])
    n = len(clouds)

    ref_tree = _parse_newick_simple(newick)
    if ref_tree is None:
        log(f"[{idx+1:3d}] {fam_id} — parse failed, skipping")
        continue

    t0 = time.time()
    D_nw = pairwise_nw_distances(clouds, gap_open=-50.0, gap_extend=-25.0)
    D_rep = repair_infinite_distances(D_nw) if np.any(~np.isfinite(D_nw)) else D_nw
    nj_res = neighbor_joining(D_rep)

    ref_dists = pairwise_leaf_distances(ref_tree)
    nrf = rf_distance(ref_tree, nj_res.tree, normalize=True)
    mr, _ = mantel_test(ref_dists, D_nw, method="pearson")
    fpv = four_point_violations(D_nw)
    qa = sampled_quartet_agreement(ref_tree, nj_res.tree, n_samples=5000)
    dt = time.time() - t0

    results.append(dict(family=fam_id, n=n, nrf=nrf, mantel=mr, fpv=fpv, quartet=qa, time=dt))
    log(f"[{idx+1:3d}/{len(npz_files)}] {fam_id:<20} n={n:>3}  nRF={nrf:.3f}  Mantel={mr:.3f}  4pt={fpv:.3f}  qa={qa:.3f}  ({dt:.1f}s)")

import pandas as pd
df = pd.DataFrame(results)
log("\n" + "=" * 70)
log("SURVEY: NW Embedding Distances → NJ on TreeFam families")
log("=" * 70)
log(f"Families: {len(df)}")
log(f"\nnRF:     mean={df.nrf.mean():.3f}  median={df.nrf.median():.3f}  <1.0: {(df.nrf<1.0).sum()}  <0.9: {(df.nrf<0.9).sum()}  <0.8: {(df.nrf<0.8).sum()}  <0.5: {(df.nrf<0.5).sum()}")
log(f"Mantel:  mean={df.mantel.mean():.3f}  median={df.mantel.median():.3f}  >0.5: {(df.mantel>0.5).sum()}  >0.7: {(df.mantel>0.7).sum()}")
log(f"4pt:     mean={df.fpv.mean():.3f}  median={df.fpv.median():.3f}")
log(f"Quartet: mean={df.quartet.mean():.3f}  median={df.quartet.median():.3f}  >0.5: {(df.quartet>0.5).sum()}  >0.7: {(df.quartet>0.7).sum()}")
log(f"\nMantel>0.5 AND qa>0.7 AND nRF<1.0: {((df.mantel>0.5)&(df.quartet>0.7)&(df.nrf<1.0)).sum()}")
log(f"Mantel>0.5 AND qa>0.5 AND nRF<1.0: {((df.mantel>0.5)&(df.quartet>0.5)&(df.nrf<1.0)).sum()}")
log(f"\nTop 10 by nRF:")
log(df.nsmallest(10, "nrf")[["family","n","nrf","mantel","fpv","quartet"]].to_string(index=False))
log(f"\nTotal time: {time.time()-T0:.0f}s")
df.to_csv("data/nw_survey_100.csv", index=False)
log("Saved to data/nw_survey_100.csv")
