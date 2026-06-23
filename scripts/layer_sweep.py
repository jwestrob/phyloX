"""Experiment 3: Layer Sweep — ESM-2 650M layer-by-layer phylogenetic signal.

For each of 10 selected TreeFam families, extract per-residue embeddings from
every sampled layer of ESM-2 650M, compute NW pairwise distances, build an NJ
tree, and compare to the reference tree via Mantel r and normalised RF distance.

Layers sampled: [0, 4, 8, 12, 16, 20, 24, 28, 32, 33]
  (every 4th layer plus input embedding layer 0 and final layer 33)

Families: 5 smallest + 5 medium-sized from data/perresidue_650m/

Output: data/layer_sweep_results.csv
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "src")

from khopesh.tools.embed_goldtrees import (
    parse_fasta,
    is_protein,
    has_nontrivial_branch_lengths,
)
from khopesh.goldtree_registry import get_goldtree_dataset
from khopesh.cli import _parse_newick_simple
from khopesh.embedding_align import pairwise_nw_distances
from khopesh.distance import neighbor_joining, repair_infinite_distances
from khopesh.metrics import rf_distance
from khopesh.mantel import mantel_test
from khopesh.tree import pairwise_leaf_distances

# --------------------------------------------------------------------------- #
# Config                                                                      #
# --------------------------------------------------------------------------- #
LAYERS = [0, 4, 8, 12, 16, 20, 24, 28, 32, 33]
GAP_OPEN = -50.0
GAP_EXTEND = -25.0
BATCH_SIZE = 4
MAX_SEQ_LEN = 1022
NW_WORKERS = -1  # all cores
PROCESSED_ROOT = "data/goldtrees/processed"
NPZ_DIR = Path("data/perresidue_650m")
OUT_CSV = Path("data/layer_sweep_results.csv")

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# Select 10 families: 5 smallest + 5 medium                                  #
# --------------------------------------------------------------------------- #
log("Scanning .npz files to select families ...")
npz_files = sorted(NPZ_DIR.glob("*.npz"))
family_info = []
for p in npz_files:
    npz = np.load(p, allow_pickle=True)
    n_seqs = len(npz["labels"])
    # Extract the TreeFam ID from filename like treefam_TF105336
    fid = p.stem  # e.g. treefam_TF105336
    family_info.append((fid, n_seqs, p))
    npz.close()

family_info.sort(key=lambda x: x[1])

# 5 smallest (11-14 seqs)
smallest_5 = family_info[:5]
# 5 medium-sized: pick families in the 20-35 seq range to keep NW computation
# feasible (NW on 50+ seq families with long proteins takes hours)
medium_candidates = [f for f in family_info if 20 <= f[1] <= 35]
medium_5 = medium_candidates[:5]

selected = smallest_5 + medium_5
log(f"Selected {len(selected)} families:")
for fid, n, _ in selected:
    log(f"  {fid}: {n} seqs")

# --------------------------------------------------------------------------- #
# Load model                                                                  #
# --------------------------------------------------------------------------- #
log("Loading ESM-2 650M ...")
model, alphabet = torch.hub.load("facebookresearch/esm:main", "esm2_t33_650M_UR50D")
batch_converter = alphabet.get_batch_converter()

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

model = model.eval().to(device)
log(f"Model loaded on {device}")


# --------------------------------------------------------------------------- #
# Multi-layer embedding extraction                                            #
# --------------------------------------------------------------------------- #
def extract_multilayer_embeddings(
    records: list[tuple[str, str]],
    layers: list[int],
) -> dict[int, list[np.ndarray]]:
    """Run ESM-2 once with repr_layers=layers and return per-layer per-residue embeddings.

    Returns {layer_num: [array(L_i, D) for each sequence]}.
    """
    # Sort by length for efficient batching
    indexed = list(enumerate(records))
    indexed.sort(key=lambda x: len(x[1][1]))

    # Initialise result containers
    per_layer: dict[int, list[tuple[int, np.ndarray]]] = {l: [] for l in layers}

    for batch_start in range(0, len(indexed), BATCH_SIZE):
        batch_items = indexed[batch_start : batch_start + BATCH_SIZE]
        batch_data = []
        clean_lens = []
        for _, (label, seq) in batch_items:
            clean = seq.replace("-", "").replace(".", "").replace("*", "")
            if len(clean) > MAX_SEQ_LEN:
                clean = clean[:MAX_SEQ_LEN]
            batch_data.append((label, clean))
            clean_lens.append(len(clean))

        _, _, batch_tokens = batch_converter(batch_data)
        batch_tokens = batch_tokens.to(device)

        with torch.no_grad():
            out = model(batch_tokens, repr_layers=layers)

        for layer in layers:
            reps = out["representations"][layer]  # (B, L_padded, D)
            for i, (orig_idx, _) in enumerate(batch_items):
                cl = clean_lens[i]
                residue_reps = reps[i, 1 : 1 + cl].cpu().numpy().astype(np.float32)
                per_layer[layer].append((orig_idx, residue_reps))

    # Sort each layer's results back to original order
    result: dict[int, list[np.ndarray]] = {}
    for layer in layers:
        per_layer[layer].sort(key=lambda x: x[0])
        result[layer] = [r for _, r in per_layer[layer]]

    return result


# --------------------------------------------------------------------------- #
# Main loop                                                                   #
# --------------------------------------------------------------------------- #
results_rows: list[dict] = []

for fam_idx, (fid, n_seqs, npz_path) in enumerate(selected):
    log(f"=== Family {fam_idx + 1}/{len(selected)}: {fid} ({n_seqs} seqs) ===")

    # Load reference tree + labels from .npz
    npz = np.load(npz_path, allow_pickle=True)
    labels = list(npz["labels"])
    ref_newick = str(npz["reference_tree_newick"])
    npz.close()

    # Parse reference tree
    ref_tree = _parse_newick_simple(ref_newick)
    ref_dist = pairwise_leaf_distances(ref_tree)

    # Load FASTA from goldtrees/processed
    # fid looks like treefam_TF105336 -> dataset_id is treefam:TF105336
    parts = fid.split("_", 1)
    dataset_id = f"{parts[0]}:{parts[1]}"
    ds = get_goldtree_dataset(PROCESSED_ROOT, dataset_id)
    records = parse_fasta(ds.fasta_path)

    # Sanity check label alignment
    fasta_labels = [l for l, _ in records]
    if fasta_labels != labels:
        log(f"  WARNING: FASTA labels differ from .npz labels; using FASTA order")

    # Extract embeddings at all layers in one forward pass
    log(f"  Extracting embeddings at {len(LAYERS)} layers ...")
    t_embed = time.time()
    layer_clouds = extract_multilayer_embeddings(records, LAYERS)
    log(f"  Embedding done in {time.time() - t_embed:.1f}s")

    for layer in LAYERS:
        log(f"  Layer {layer:2d}: computing NW distances ...")
        t_nw = time.time()

        clouds = layer_clouds[layer]

        # Compute NW pairwise distances
        nw_dist = pairwise_nw_distances(
            clouds,
            gap_open=GAP_OPEN,
            gap_extend=GAP_EXTEND,
            n_workers=NW_WORKERS,
        )

        # Repair any infinities
        nw_dist = repair_infinite_distances(nw_dist)

        # Build NJ tree
        nj_result = neighbor_joining(nw_dist, labels=fasta_labels)
        nj_tree = nj_result.tree

        # Mantel r: correlation between NW distance matrix and reference patristic distances
        mantel_r, _ = mantel_test(nw_dist, ref_dist, method="pearson")

        # Normalised RF distance
        nrf = rf_distance(ref_tree, nj_tree, normalize=True)

        elapsed = time.time() - t_nw
        log(f"    -> Mantel r={mantel_r:.4f}  nRF={nrf:.4f}  ({elapsed:.1f}s)")

        results_rows.append({
            "family": fid,
            "n_seqs": n_seqs,
            "layer": layer,
            "mantel_r": round(mantel_r, 6),
            "nrf": round(nrf, 6),
        })

    # Free GPU memory between families
    del layer_clouds
    if device.type in ("cuda", "mps"):
        torch.mps.empty_cache() if device.type == "mps" else torch.cuda.empty_cache()

# --------------------------------------------------------------------------- #
# Save results                                                                #
# --------------------------------------------------------------------------- #
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
with open(OUT_CSV, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["family", "n_seqs", "layer", "mantel_r", "nrf"])
    writer.writeheader()
    writer.writerows(results_rows)

log(f"Results saved to {OUT_CSV}")

# --------------------------------------------------------------------------- #
# Print summary table                                                         #
# --------------------------------------------------------------------------- #
print("\n" + "=" * 80, flush=True)
print("LAYER SWEEP RESULTS: Mantel r / nRF", flush=True)
print("=" * 80, flush=True)

# Header row
families_short = []
for fid, n, _ in selected:
    short = fid.replace("treefam_", "")
    families_short.append(f"{short}({n})")

header = f"{'Layer':>6}"
for fs in families_short:
    header += f"  {fs:>18}"
print(header, flush=True)
print("-" * len(header), flush=True)

# Build lookup
from collections import defaultdict
lookup = defaultdict(dict)
for row in results_rows:
    lookup[row["layer"]][row["family"]] = (row["mantel_r"], row["nrf"])

for layer in LAYERS:
    line = f"{layer:>6}"
    for fid, n, _ in selected:
        mr, nrf_val = lookup[layer][fid]
        line += f"  {mr:+.3f}/{nrf_val:.3f}    "
    print(line, flush=True)

# Per-layer averages
print("-" * len(header), flush=True)
avg_line = f"{'AVG':>6}"
for layer in LAYERS:
    vals = [lookup[layer][fid] for fid, _, _ in selected]
    avg_mr = np.mean([v[0] for v in vals])
    avg_nrf = np.mean([v[1] for v in vals])
    print(f"  Layer {layer:2d}: avg Mantel r = {avg_mr:+.4f}, avg nRF = {avg_nrf:.4f}", flush=True)

print(f"\nResults CSV: {OUT_CSV}", flush=True)
log("Done.")
