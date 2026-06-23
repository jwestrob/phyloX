"""Validate Ensembl Compara families: MAFFT align → IQ-TREE → compare to reference.

Filters for families where the reference tree is recoverable from sequence data.
Samples 200 families spanning the size range.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")

from khopesh.cli import _parse_newick_simple
from khopesh.metrics import rf_distance
from khopesh.distance import neighbor_joining, repair_infinite_distances

T0 = time.time()
def log(msg): print(f"[{time.time()-T0:6.1f}s] {msg}", flush=True)


def compute_pairwise_identity(alignment_path):
    """Compute mean pairwise sequence identity from an aligned FASTA."""
    seqs = []
    for line in open(alignment_path):
        if line.startswith(">"): seqs.append("")
        else: seqs[-1] += line.strip()

    if len(seqs) < 2: return 0.0

    ids = []
    n = len(seqs); L = len(seqs[0])
    # Sample pairs for speed
    rng = np.random.default_rng(42)
    pairs = min(100, n * (n-1) // 2)
    for _ in range(pairs):
        i, j = rng.choice(n, 2, replace=False)
        match = sum(1 for c in range(L) if seqs[i][c] == seqs[j][c] and seqs[i][c] != "-")
        total = sum(1 for c in range(L) if seqs[i][c] != "-" and seqs[j][c] != "-")
        if total > 0: ids.append(match / total)

    return np.mean(ids) if ids else 0.0


# Select 200 families spanning sizes
families_dir = Path("data/ensembl_compara/families")
all_families = sorted([d for d in families_dir.iterdir() if (d / "seqs.faa").exists()])

rng = np.random.default_rng(42)
sample = list(rng.choice(len(all_families), min(200, len(all_families)), replace=False))
sample_families = [all_families[i] for i in sorted(sample)]
log(f"Selected {len(sample_families)} families to validate")

results = []
for fi, fam_dir in enumerate(sample_families):
    fam_id = fam_dir.name
    seqs_path = fam_dir / "seqs.faa"
    ref_tree_path = fam_dir / "ref_tree.nwk"
    meta = json.loads((fam_dir / "metadata.json").read_text())
    n = meta["n_seqs"]

    # Skip very large families for speed
    if n > 50:
        continue

    t0 = time.time()

    # MAFFT align
    aligned_path = fam_dir / "mafft_aligned.faa"
    if not aligned_path.exists():
        result = subprocess.run(
            ["mafft", "--thread", "4", "--auto", str(seqs_path)],
            capture_output=True, text=True, timeout=120,
        )
        if result.returncode != 0:
            log(f"[{fi+1:3d}] {fam_id} n={n} — MAFFT failed")
            continue
        aligned_path.write_text(result.stdout)

    # Compute pairwise identity
    mean_id = compute_pairwise_identity(str(aligned_path))

    # IQ-TREE
    iq_prefix = fam_dir / "iqtree"
    iq_treefile = Path(str(iq_prefix) + ".treefile")
    if not iq_treefile.exists():
        result = subprocess.run(
            ["/Users/jacob/Downloads/iqtree/iqtree-2.4.0-macOS-arm/bin/iqtree2", "-s", str(aligned_path), "-m", "LG+G4", "-T", "4",
             "--prefix", str(iq_prefix), "--seed", "42", "--redo"],
            capture_output=True, text=True, timeout=300,
        )
        if result.returncode != 0:
            log(f"[{fi+1:3d}] {fam_id} n={n} — IQ-TREE failed")
            continue

    # Compare IQ-TREE tree to Compara reference
    try:
        ref_tree = _parse_newick_simple(ref_tree_path.read_text().strip())
        iq_tree = _parse_newick_simple(iq_treefile.read_text().strip())

        if ref_tree.leaf_count != iq_tree.leaf_count:
            log(f"[{fi+1:3d}] {fam_id} — leaf count mismatch (ref={ref_tree.leaf_count}, iq={iq_tree.leaf_count})")
            continue

        nrf = rf_distance(ref_tree, iq_tree, normalize=True)
    except Exception as e:
        log(f"[{fi+1:3d}] {fam_id} — parse/compare error: {e}")
        continue

    dt = time.time() - t0
    results.append({
        "family_id": fam_id, "n_seqs": n, "mean_identity": mean_id,
        "nrf_iqtree_vs_compara": nrf,
        "gene_names": meta.get("gene_names", [])[:3],
    })

    status = "GOOD" if nrf < 0.3 else "FAIR" if nrf < 0.6 else "POOR"
    log(f"[{fi+1:3d}] {fam_id} n={n:>3} id={mean_id:.0%} nRF={nrf:.3f} {status} ({dt:.1f}s)")

# Summary
import pandas as pd
df = pd.DataFrame(results)
log(f"\n{'='*60}")
log(f"VALIDATION SUMMARY: {len(df)} families")
log(f"{'='*60}")
log(f"nRF(IQ-TREE vs Compara) < 0.3 (GOOD): {(df.nrf_iqtree_vs_compara < 0.3).sum()}")
log(f"nRF 0.3-0.6 (FAIR): {((df.nrf_iqtree_vs_compara >= 0.3) & (df.nrf_iqtree_vs_compara < 0.6)).sum()}")
log(f"nRF > 0.6 (POOR): {(df.nrf_iqtree_vs_compara >= 0.6).sum()}")
log(f"\nMean pairwise identity distribution:")
for lo, hi, label in [(0.8, 1.01, ">80%"), (0.6, 0.8, "60-80%"), (0.4, 0.6, "40-60%"), (0.2, 0.4, "20-40%"), (0, 0.2, "<20%")]:
    sub = df[(df.mean_identity >= lo) & (df.mean_identity < hi)]
    if len(sub) > 0:
        log(f"  {label}: {len(sub)} families, mean nRF={sub.nrf_iqtree_vs_compara.mean():.3f}")

df.to_csv("data/ensembl_compara/validation_results.csv", index=False)
log(f"\nSaved to data/ensembl_compara/validation_results.csv")
log(f"Time: {time.time()-T0:.0f}s")
