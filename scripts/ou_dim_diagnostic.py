#!/usr/bin/env python3
"""Diagnostic: Does the OU likelihood discriminate the reference tree from
the NJ starting tree at different per-column embedding dimensionalities?

For TF101068 (treefam:TF101068):
  1. Load ESM-2 650M, embed, get per-residue clouds
  2. Build NJ tree from NW distances (gap_open=-50, gap_extend=-25)
  3. Parse the reference tree from goldtrees data
  4. For each dim in [full_1280, 512, 256, 128, 64, 32, 16]:
     - PCA the per-residue embeddings to that dim (if not full)
     - Star-align to get columns (gap_open=-100, gap_extend=-50)
     - Convert to OU input with ~8 partitions
     - Score BOTH the NJ tree AND the reference tree (alpha=1, sigma2=0.5)
  5. At the dim with the largest gap, run alternating_refinement on both trees
"""

import sys
import time
import numpy as np

print("=== OU Dimensionality Discrimination Diagnostic ===", flush=True)
print(f"Start time: {time.strftime('%H:%M:%S')}", flush=True)

# ---------------------------------------------------------------------------
# Step 0: Imports
# ---------------------------------------------------------------------------
print("\n[0] Importing modules...", flush=True)
from pathlib import Path
from sklearn.decomposition import PCA

from khopesh.tools.embed_goldtrees import parse_fasta, extract_residue_embeddings
from khopesh.goldtree_registry import get_goldtree_dataset
from khopesh.cli import _parse_newick_simple
from khopesh.embedding_align import pairwise_nw_distances
from khopesh.columns import extract_aligned_columns, columns_to_ou_input
from khopesh.optimize import OUModelParameters, score_ou_model, alternating_refinement
from khopesh.distance import neighbor_joining, repair_infinite_distances
from khopesh.tree import pairwise_leaf_distances, PhyloTree
print("  All imports OK.", flush=True)

# ---------------------------------------------------------------------------
# Step 1: Load ESM-2 650M and embed TF101068
# ---------------------------------------------------------------------------
print("\n[1] Loading ESM-2 650M model...", flush=True)
import torch

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
print(f"  Device: {device}", flush=True)

model, alphabet = torch.hub.load("facebookresearch/esm:main", "esm2_t33_650M_UR50D")
batch_converter = alphabet.get_batch_converter()
repr_layer = model.num_layers
model = model.eval().to(device)
embed_dim_full = model.embed_dim
print(f"  Model loaded: {embed_dim_full}D, {repr_layer} layers", flush=True)

# Load dataset
PROCESSED_ROOT = "data/goldtrees/processed"
DATASET_ID = "treefam:TF101068"

print(f"\n[1b] Loading dataset {DATASET_ID}...", flush=True)
ds = get_goldtree_dataset(PROCESSED_ROOT, DATASET_ID)
records = parse_fasta(ds.fasta_path)
labels = [label for label, _ in records]
print(f"  {len(records)} sequences, labels: {labels}", flush=True)

print("\n[1c] Extracting per-residue embeddings...", flush=True)
t0 = time.time()
clouds = extract_residue_embeddings(
    records, model, alphabet, batch_converter,
    repr_layer, device, batch_size=4,
)
dt = time.time() - t0
print(f"  Done in {dt:.1f}s. Shapes: {[c.shape for c in clouds[:3]]}...", flush=True)

# Free GPU memory
del model
if device.type in ("cuda", "mps"):
    torch.mps.empty_cache() if device.type == "mps" else torch.cuda.empty_cache()

# ---------------------------------------------------------------------------
# Step 2: Build NJ starting tree from NW distances
# ---------------------------------------------------------------------------
print("\n[2] Computing NW pairwise distances (gap_open=-50, gap_extend=-25)...", flush=True)
t0 = time.time()
nw_dist = pairwise_nw_distances(clouds, gap_open=-50.0, gap_extend=-25.0)
dt = time.time() - t0
print(f"  Done in {dt:.1f}s. Distance matrix shape: {nw_dist.shape}", flush=True)
print(f"  Distance range: [{nw_dist[nw_dist > 0].min():.4f}, {nw_dist.max():.4f}]", flush=True)

# Repair any inf values
nw_dist = repair_infinite_distances(nw_dist)

print("  Building NJ tree...", flush=True)
nj_result = neighbor_joining(nw_dist, labels=labels)
nj_tree = nj_result.tree
print(f"  NJ tree: {nj_tree.num_nodes} nodes, {nj_tree.leaf_count} leaves, {len(nj_tree.edges)} edges", flush=True)

# ---------------------------------------------------------------------------
# Step 3: Parse reference tree and remap leaves to FASTA order
# ---------------------------------------------------------------------------
print("\n[3] Parsing reference tree...", flush=True)
ref_newick = ds.reference_newick_path.read_text().strip()
print(f"  Newick: {ref_newick[:100]}...", flush=True)

# Parse with ete3 to get leaf names in Newick traversal order.
# _parse_newick_simple assigns leaf indices 0..n-1 in left-to-right Newick order.
# ete3 get_leaves() also returns left-to-right order.
try:
    from ete3 import Tree as EteTree
    ete_ref = EteTree(ref_newick, format=1)
    ref_leaf_names = [l.name for l in ete_ref.get_leaves()]
except Exception as e:
    print(f"  ete3 failed ({e}), extracting leaf names from Newick directly...", flush=True)
    import re
    # Extract leaf names: tokens before ':' that appear after '(' or ','
    ref_leaf_names = []
    i = 0
    s = ref_newick.strip().rstrip(";")
    while i < len(s):
        if s[i] in '(,':
            i += 1
            while i < len(s) and s[i] in ' \t':
                i += 1
            if i < len(s) and s[i] != '(':
                start = i
                while i < len(s) and s[i] not in ':,();':
                    i += 1
                name = s[start:i].strip()
                if name:
                    ref_leaf_names.append(name)
        else:
            i += 1

print(f"  Reference tree leaf names (parse order): {ref_leaf_names}", flush=True)
print(f"  Our FASTA label order: {labels}", flush=True)

# Verify sets match
assert set(ref_leaf_names) == set(labels), (
    f"Leaf name mismatch!\n"
    f"  In ref but not FASTA: {set(ref_leaf_names) - set(labels)}\n"
    f"  In FASTA but not ref: {set(labels) - set(ref_leaf_names)}"
)

# Parse the reference tree structure
ref_tree_raw = _parse_newick_simple(ref_newick)
print(f"  Ref tree parsed: {ref_tree_raw.num_nodes} nodes, {ref_tree_raw.leaf_count} leaves", flush=True)

# ref_tree_raw has leaf indices 0..n-1 corresponding to ref_leaf_names order.
# NJ tree has leaf indices 0..n-1 corresponding to labels (FASTA) order.
# We need BOTH trees to use the SAME leaf indexing (FASTA order).
# Remap the reference tree's leaf indices: old_leaf_i -> labels.index(ref_leaf_names[i])

leaf_remap = {}
for old_idx, name in enumerate(ref_leaf_names):
    new_idx = labels.index(name)
    leaf_remap[old_idx] = new_idx
print(f"  Leaf remap: {leaf_remap}", flush=True)

# Build full node remap: leaves get remapped, internals keep their index
node_remap = {}
n_leaves = ref_tree_raw.leaf_count
for old_idx in range(n_leaves):
    node_remap[old_idx] = leaf_remap[old_idx]
for old_idx in range(n_leaves, ref_tree_raw.num_nodes):
    node_remap[old_idx] = old_idx  # internal nodes unchanged

# Remap edges
new_edges = []
for u, v, t in ref_tree_raw.edges:
    new_edges.append((node_remap[u], node_remap[v], t))

ref_tree = PhyloTree(
    num_nodes=ref_tree_raw.num_nodes,
    edges=new_edges,
    leaf_count=ref_tree_raw.leaf_count,
)
print(f"  Remapped reference tree OK.", flush=True)

# Sanity check: patristic distances
ref_pdist = pairwise_leaf_distances(ref_tree)
nj_pdist = pairwise_leaf_distances(nj_tree)
print(f"  Ref tree patristic dist range: [{ref_pdist[ref_pdist > 0].min():.4f}, {ref_pdist.max():.4f}]", flush=True)
print(f"  NJ tree patristic dist range: [{nj_pdist[nj_pdist > 0].min():.4f}, {nj_pdist.max():.4f}]", flush=True)

# Quick topology sanity: are the two trees actually different?
print(f"  Frobenius norm of (ref_pdist - nj_pdist): {np.linalg.norm(ref_pdist - nj_pdist):.4f}", flush=True)

# ---------------------------------------------------------------------------
# Step 4: Loop over dimensionalities
# ---------------------------------------------------------------------------
print("\n[4] Dimensionality sweep...", flush=True)
print("=" * 100, flush=True)

dims_to_test = [1280, 512, 256, 128, 64, 32, 16]
results = []

for dim in dims_to_test:
    print(f"\n--- dim = {dim} ---", flush=True)
    t0 = time.time()

    # PCA if not full
    if dim < embed_dim_full:
        print(f"  Fitting PCA({dim}) on all residues concatenated...", flush=True)
        all_residues = np.concatenate(clouds, axis=0)
        print(f"    All residues shape: {all_residues.shape}", flush=True)
        pca = PCA(n_components=dim, random_state=42)
        pca.fit(all_residues)
        explained = pca.explained_variance_ratio_.sum()
        print(f"    Explained variance: {explained:.4f}", flush=True)

        clouds_dim = [pca.transform(c) for c in clouds]
        del all_residues
    else:
        clouds_dim = clouds
        print(f"  Using full {dim}D embeddings (no PCA)", flush=True)

    # Star-align
    print(f"  Star-aligning (gap_open=-100, gap_extend=-50)...", flush=True)
    cols = extract_aligned_columns(
        clouds_dim,
        min_occupancy=0.5,
        gap_open=-100.0,
        gap_extend=-50.0,
    )
    print(f"  Columns: n_columns={cols.n_columns}, embed_dim={cols.embed_dim}, values shape={cols.values.shape}", flush=True)

    # Convert to OU input with ~8 partitions
    n_cols = cols.n_columns
    d_total = n_cols * cols.embed_dim
    desired_partitions = min(8, n_cols)
    block_size = max(1, d_total // desired_partitions)
    print(f"  d_total={d_total}, block_size={block_size}, target ~{desired_partitions} partitions", flush=True)

    embeddings, mask, dim_to_partition = columns_to_ou_input(cols, block_size=block_size)
    n_partitions = int(dim_to_partition.max()) + 1 if dim_to_partition.size > 0 else 1
    print(f"  OU input: embeddings={embeddings.shape}, n_partitions={n_partitions}", flush=True)
    print(f"  Mask coverage: {mask.mean():.4f}", flush=True)

    # Score both trees with same OU params (alpha=1, sigma2=0.5)
    alpha_arr = np.full(n_partitions, 1.0)
    sigma2_arr = np.full(n_partitions, 0.5)
    params = OUModelParameters(
        alpha_by_partition=alpha_arr,
        sigma2_by_partition=sigma2_arr,
    )

    print(f"  Scoring reference tree...", flush=True)
    ll_ref = score_ou_model(ref_tree, embeddings, mask, dim_to_partition, params)
    print(f"  Scoring NJ tree...", flush=True)
    ll_nj = score_ou_model(nj_tree, embeddings, mask, dim_to_partition, params)

    diff = ll_ref - ll_nj
    winner = "REF" if diff > 0 else "NJ" if diff < 0 else "TIE"
    dt = time.time() - t0

    print(f"  LL(ref)  = {ll_ref:.2f}", flush=True)
    print(f"  LL(NJ)   = {ll_nj:.2f}", flush=True)
    print(f"  diff     = {diff:+.2f}  (positive = ref wins)", flush=True)
    print(f"  winner   = {winner}", flush=True)
    print(f"  time     = {dt:.1f}s", flush=True)

    results.append({
        "dim": dim,
        "ll_ref": ll_ref,
        "ll_nj": ll_nj,
        "diff": diff,
        "winner": winner,
        "n_partitions": n_partitions,
        "n_columns": n_cols,
        "d_total": d_total,
        "embeddings": embeddings,
        "mask": mask,
        "dim_to_partition": dim_to_partition,
        "params": params,
    })

# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------
print("\n" + "=" * 100, flush=True)
print("\nSUMMARY TABLE:", flush=True)
print(f"{'dim':>6s}  {'n_cols':>6s}  {'d_total':>7s}  {'n_part':>6s}  {'LL(ref)':>14s}  {'LL(NJ)':>14s}  {'diff':>14s}  {'winner':>6s}", flush=True)
print("-" * 84, flush=True)
for r in results:
    print(
        f"{r['dim']:>6d}  {r['n_columns']:>6d}  {r['d_total']:>7d}  {r['n_partitions']:>6d}  "
        f"{r['ll_ref']:>14.2f}  {r['ll_nj']:>14.2f}  {r['diff']:>+14.2f}  {r['winner']:>6s}",
        flush=True,
    )

# Report which dims have ref winning
ref_wins = [r for r in results if r["winner"] == "REF"]
nj_wins = [r for r in results if r["winner"] == "NJ"]
print(f"\nRef wins at dims: {[r['dim'] for r in ref_wins]}", flush=True)
print(f"NJ wins at dims: {[r['dim'] for r in nj_wins]}", flush=True)
if not ref_wins:
    print("WARNING: Reference tree NEVER wins! OU model cannot discriminate.", flush=True)
    print("  sigma2 may need a floor, or fewer dims are needed.", flush=True)

# ---------------------------------------------------------------------------
# Step 5: Refinement comparison at the dim where the gap is largest
# ---------------------------------------------------------------------------
print("\n[5] Refinement comparison at the dim where gap is largest...", flush=True)

# The absolute gap scales with d_total, so the largest gap is always at
# the highest dimensionality. For a more useful comparison, find the dim
# with the largest *relative* gap (diff / d_total), and also cap at
# dim <= 128 for tractable refinement speed.
# But the user asked for "the dim where the gap is largest" so we pick
# the largest absolute gap among dims <= 128 (for speed).
feasible = [i for i, r in enumerate(results) if r["dim"] <= 128]
if not feasible:
    feasible = list(range(len(results)))
largest_abs_idx = max(feasible, key=lambda i: abs(results[i]["diff"]))
# Also find dim where ref advantage is largest (most positive diff) among feasible
best_ref_idx = max(feasible, key=lambda i: results[i]["diff"])

use_idx = largest_abs_idx
r = results[use_idx]
print(f"\n  Selected dim={r['dim']} (largest |gap|: diff={r['diff']:+.2f}, winner={r['winner']})", flush=True)

embeddings_r = r["embeddings"]
mask_r = r["mask"]
dim_to_partition_r = r["dim_to_partition"]
params_r = r["params"]

print(f"\n  Running alternating_refinement on REFERENCE tree (rounds=3)...", flush=True)
t0 = time.time()
refine_ref = alternating_refinement(
    tree=ref_tree,
    embeddings=embeddings_r,
    mask=mask_r,
    dim_to_partition=dim_to_partition_r,
    params=params_r,
    rounds=3,
)
dt_ref = time.time() - t0
print(f"    Initial LL: {refine_ref.history[0].log_likelihood:.2f}", flush=True)
print(f"    Final LL:   {refine_ref.log_likelihood:.2f}", flush=True)
print(f"    Time: {dt_ref:.1f}s", flush=True)
for h in refine_ref.history:
    print(f"      {h.step:>10s} iter={h.iteration} LL={h.log_likelihood:.2f}", flush=True)

print(f"\n  Running alternating_refinement on NJ tree (rounds=3)...", flush=True)
t0 = time.time()
refine_nj = alternating_refinement(
    tree=nj_tree,
    embeddings=embeddings_r,
    mask=mask_r,
    dim_to_partition=dim_to_partition_r,
    params=params_r,
    rounds=3,
)
dt_nj = time.time() - t0
print(f"    Initial LL: {refine_nj.history[0].log_likelihood:.2f}", flush=True)
print(f"    Final LL:   {refine_nj.log_likelihood:.2f}", flush=True)
print(f"    Time: {dt_nj:.1f}s", flush=True)
for h in refine_nj.history:
    print(f"      {h.step:>10s} iter={h.iteration} LL={h.log_likelihood:.2f}", flush=True)

gap_before = r["ll_ref"] - r["ll_nj"]
gap_after = refine_ref.log_likelihood - refine_nj.log_likelihood
print(f"\n  Gap BEFORE refinement: {gap_before:+.2f}", flush=True)
print(f"  Gap AFTER  refinement: {gap_after:+.2f}", flush=True)
if abs(gap_after) < abs(gap_before) * 0.5:
    print("  --> Refinement CLOSED the gap significantly (possible overfitting)", flush=True)
elif abs(gap_after) < abs(gap_before):
    print("  --> Refinement partially closed the gap", flush=True)
else:
    print("  --> Refinement PRESERVED or WIDENED the gap", flush=True)

# If the best-ref-advantage dim is different, also check that one
if best_ref_idx != use_idx:
    r2 = results[best_ref_idx]
    print(f"\n  Also checking dim={r2['dim']} (best ref advantage: diff={r2['diff']:+.2f})...", flush=True)

    print(f"  Running alternating_refinement on REFERENCE tree...", flush=True)
    t0 = time.time()
    refine_ref2 = alternating_refinement(
        tree=ref_tree,
        embeddings=r2["embeddings"],
        mask=r2["mask"],
        dim_to_partition=r2["dim_to_partition"],
        params=r2["params"],
        rounds=3,
    )
    dt_ref2 = time.time() - t0
    print(f"    Final LL: {refine_ref2.log_likelihood:.2f} (init: {refine_ref2.history[0].log_likelihood:.2f}, time: {dt_ref2:.1f}s)", flush=True)

    print(f"  Running alternating_refinement on NJ tree...", flush=True)
    t0 = time.time()
    refine_nj2 = alternating_refinement(
        tree=nj_tree,
        embeddings=r2["embeddings"],
        mask=r2["mask"],
        dim_to_partition=r2["dim_to_partition"],
        params=r2["params"],
        rounds=3,
    )
    dt_nj2 = time.time() - t0
    print(f"    Final LL: {refine_nj2.log_likelihood:.2f} (init: {refine_nj2.history[0].log_likelihood:.2f}, time: {dt_nj2:.1f}s)", flush=True)

    gap2_before = r2["ll_ref"] - r2["ll_nj"]
    gap2_after = refine_ref2.log_likelihood - refine_nj2.log_likelihood
    print(f"  Gap BEFORE refinement: {gap2_before:+.2f}", flush=True)
    print(f"  Gap AFTER  refinement: {gap2_after:+.2f}", flush=True)

# ---------------------------------------------------------------------------
# Step 6: Sigma2 sensitivity at dim=64
# ---------------------------------------------------------------------------
print("\n[6] Sigma2 sensitivity check at dim=64...", flush=True)
dim64_idx = None
for i, r in enumerate(results):
    if r["dim"] == 64:
        dim64_idx = i
        break

if dim64_idx is not None:
    r64 = results[dim64_idx]
    sigma2_values = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0]
    print(f"{'sigma2':>8s}  {'LL(ref)':>14s}  {'LL(NJ)':>14s}  {'diff':>14s}  {'winner':>6s}", flush=True)
    print("-" * 64, flush=True)
    for s2 in sigma2_values:
        n_p = r64["n_partitions"]
        p = OUModelParameters(
            alpha_by_partition=np.full(n_p, 1.0),
            sigma2_by_partition=np.full(n_p, s2),
        )
        ll_r = score_ou_model(ref_tree, r64["embeddings"], r64["mask"], r64["dim_to_partition"], p)
        ll_n = score_ou_model(nj_tree, r64["embeddings"], r64["mask"], r64["dim_to_partition"], p)
        d = ll_r - ll_n
        w = "REF" if d > 0 else "NJ" if d < 0 else "TIE"
        print(f"{s2:>8.3f}  {ll_r:>14.2f}  {ll_n:>14.2f}  {d:>+14.2f}  {w:>6s}", flush=True)

print(f"\nDone. End time: {time.strftime('%H:%M:%S')}", flush=True)
