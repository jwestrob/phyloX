"""Survey NW embedding distances → NJ across all 100 TreeFam families.

For each family: NW pairwise distances (full 1280D) → NJ → nRF, Mantel r,
four-point violation rate, quartet agreement. No ML, no corrections.
"""
import sys
import time

import numpy as np
import torch
from joblib import Parallel, delayed

sys.path.insert(0, "src")

from khopesh.tools.embed_goldtrees import parse_fasta, extract_residue_embeddings, is_protein, has_nontrivial_branch_lengths
from khopesh.goldtree_registry import get_goldtree_dataset, list_goldtree_datasets
from khopesh.cli import _parse_newick_simple
from khopesh.embedding_align import pairwise_nw_distances
from khopesh.distance import neighbor_joining, repair_infinite_distances
from khopesh.metrics import rf_distance, sampled_quartet_agreement
from khopesh.tree import pairwise_leaf_distances
from khopesh.mantel import mantel_test

T0 = time.time()


def log(msg):
    print(f"[{time.time()-T0:6.1f}s] {msg}", flush=True)


def four_point_violations(D, n_samples=3000, seed=42):
    rng = np.random.default_rng(seed)
    n = D.shape[0]
    if n < 4:
        return 0.0
    v = 0
    for _ in range(n_samples):
        idx = rng.choice(n, 4, replace=False)
        i, j, k, l = idx
        sums = sorted([D[i,j]+D[k,l], D[i,k]+D[j,l], D[i,l]+D[j,k]])
        if abs(sums[2] - sums[1]) > 0.01 * max(sums[2], 1e-10):
            v += 1
    return v / n_samples


log("Loading ESM-2 650M...")
model, alphabet = torch.hub.load("facebookresearch/esm:main", "esm2_t33_650M_UR50D")
batch_converter = alphabet.get_batch_converter()
model = model.eval().to("mps")
log("Model loaded")

dataset_ids = list_goldtree_datasets("data/goldtrees/processed", source="treefam")
log(f"Found {len(dataset_ids)} families")

results = []

for idx, dsid in enumerate(dataset_ids):
    ds = get_goldtree_dataset("data/goldtrees/processed", dsid)
    records = parse_fasta(ds.fasta_path)
    n = len(records)

    if n < 4:
        continue
    if not all(is_protein(s) for _, s in records[:5]):
        continue
    newick = ds.reference_newick_path.read_text().strip()
    if not has_nontrivial_branch_lengths(newick):
        continue

    ref_tree = _parse_newick_simple(newick)
    if ref_tree is None:
        continue

    t0 = time.time()

    # Embed
    clouds = extract_residue_embeddings(
        records, model, alphabet, batch_converter, 33,
        torch.device("mps"), batch_size=4,
    )

    # NW distances at full 1280D
    D_nw = pairwise_nw_distances(clouds, gap_open=-50.0, gap_extend=-25.0)

    # NJ
    D_rep = repair_infinite_distances(D_nw) if np.any(~np.isfinite(D_nw)) else D_nw
    nj_res = neighbor_joining(D_rep)
    inferred = nj_res.tree

    # Metrics
    ref_dists = pairwise_leaf_distances(ref_tree)
    nrf = rf_distance(ref_tree, inferred, normalize=True)
    mr, _ = mantel_test(ref_dists, D_nw, method="pearson")
    fpv = four_point_violations(D_nw)
    qa = sampled_quartet_agreement(ref_tree, inferred, n_samples=5000)

    dt = time.time() - t0
    fam_id = dsid.split(":")[1]
    results.append({
        "family": fam_id, "n": n, "nrf": nrf, "mantel": mr,
        "fpv": fpv, "quartet": qa, "time": dt,
    })

    log(f"[{idx+1:3d}/100] {fam_id:<12} n={n:>3}  nRF={nrf:.3f}  Mantel={mr:.3f}  4pt_viol={fpv:.3f}  qa={qa:.3f}  ({dt:.1f}s)")

    del clouds, D_nw

# Summary
import pandas as pd

df = pd.DataFrame(results)
log("\n" + "=" * 70)
log("SURVEY: NW Embedding Distances → NJ on 100 TreeFam families")
log("=" * 70)
log(f"Families tested: {len(df)}")
log(f"\nnRF distribution:")
log(f"  mean={df.nrf.mean():.3f}  median={df.nrf.median():.3f}  min={df.nrf.min():.3f}  max={df.nrf.max():.3f}")
log(f"  nRF < 1.0: {(df.nrf < 1.0).sum()}")
log(f"  nRF < 0.9: {(df.nrf < 0.9).sum()}")
log(f"  nRF < 0.8: {(df.nrf < 0.8).sum()}")
log(f"  nRF < 0.5: {(df.nrf < 0.5).sum()}")
log(f"\nMantel r distribution:")
log(f"  mean={df.mantel.mean():.3f}  median={df.mantel.median():.3f}")
log(f"  Mantel > 0.5: {(df.mantel > 0.5).sum()}")
log(f"  Mantel > 0.7: {(df.mantel > 0.7).sum()}")
log(f"\nFour-point violation rate:")
log(f"  mean={df.fpv.mean():.3f}  median={df.fpv.median():.3f}")
log(f"\nQuartet agreement:")
log(f"  mean={df.quartet.mean():.3f}  median={df.quartet.median():.3f}")
log(f"  qa > 0.5: {(df.quartet > 0.5).sum()}")
log(f"  qa > 0.7: {(df.quartet > 0.7).sum()}")
log(f"\nFamilies with Mantel > 0.5 AND qa > 0.7 AND nRF < 1.0: {((df.mantel > 0.5) & (df.quartet > 0.7) & (df.nrf < 1.0)).sum()}")
log(f"Families with Mantel > 0.5 AND qa > 0.5 AND nRF < 1.0: {((df.mantel > 0.5) & (df.quartet > 0.5) & (df.nrf < 1.0)).sum()}")

log(f"\nTop 10 families by quartet agreement:")
top = df.nsmallest(10, "nrf")[["family", "n", "nrf", "mantel", "fpv", "quartet"]]
log(top.to_string(index=False))

log(f"\nTotal time: {time.time()-T0:.0f}s")
df.to_csv("data/nw_survey_100.csv", index=False)
log("Saved to data/nw_survey_100.csv")
