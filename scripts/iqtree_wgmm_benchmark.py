#!/usr/bin/env python3
"""Benchmark: Std vs C20 vs ESM-20 vs weighted-GMM.

Reuses cached C20/ESM-20 treefiles. Only runs the weighted GMM IQ-TREE jobs.

Usage:
    PYTHONPATH=src python scripts/iqtree_wgmm_benchmark.py
"""
import csv
import glob
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

T0 = time.time()
def log(msg): print(f"[{time.time()-T0:6.1f}s] {msg}", flush=True)


def find_iqtree():
    for pattern in [os.path.expanduser("~/.pyenv/versions/*/envs/iqtree_env/bin/iqtree3")]:
        for m in sorted(glob.glob(pattern)):
            if "shims" not in m and os.access(m, os.X_OK):
                return m
    return None


def compute_nrf(tree1_path, tree2_path):
    from ete3 import Tree
    t1 = Tree(Path(tree1_path).read_text().strip())
    t2 = Tree(Path(tree2_path).read_text().strip())
    rf, max_rf, _, _, _, _, _ = t1.robinson_foulds(t2, unrooted_trees=True)
    return rf / max_rf if max_rf > 0 else 0.0


def run_iqtree(exe, aln, prefix, model, extra_args=None, threads=8):
    treefile = Path(prefix + ".treefile")
    if treefile.exists():
        return True, 0.0
    cmd = [exe, "-s", str(aln), "-m", model, "-B", "1000", "-T", str(threads),
           "--seed", "42", "--prefix", str(prefix), "--redo"]
    if extra_args:
        cmd.extend(extra_args)
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    rt = time.time() - t0
    if proc.returncode != 0:
        for line in proc.stderr.strip().split("\n")[-3:]:
            if line.strip():
                log(f"    ERR: {line.strip()[:120]}")
        return False, rt
    return True, rt


def main():
    iqtree_exe = find_iqtree()
    if not iqtree_exe:
        log("ERROR: IQ-TREE not found"); return 1
    log(f"IQ-TREE: {iqtree_exe}")

    families_dir = Path("data/ensembl_compara/families")

    ready = []
    for d in sorted(families_dir.iterdir()):
        if not d.is_dir():
            continue
        needed = ["mafft_aligned.faa", "iqtree.treefile", "esm_wgmm.nex", "metadata.json"]
        if not all((d / f).exists() for f in needed):
            continue
        meta = json.loads((d / "metadata.json").read_text())
        n = meta.get("n_seqs", 0)
        ref = d / "ref_tree.nwk"
        if not ref.exists():
            ref = d / "iqtree.treefile"
        ready.append((d.name, n, d, ref))

    ready.sort(key=lambda x: x[1])
    log(f"Found {len(ready)} families with weighted GMM models")

    results = []

    for fi, (fam_id, n_taxa, fam_dir, ref_path) in enumerate(ready):
        aln = fam_dir / "mafft_aligned.faa"
        threads = 12 if n_taxa > 50 else 8

        # Read GMM k
        wgmm_nex = fam_dir / "esm_wgmm.nex"
        gmm_k = wgmm_nex.read_text().count("frequency ")

        row = {"family": fam_id, "n": n_taxa, "wgmm_k": gmm_k}

        # Standard (cached)
        std_tree = fam_dir / "iqtree.treefile"
        nrf_std = 0.0 if ref_path == std_tree else compute_nrf(std_tree, ref_path)
        row["nrf_std"] = nrf_std

        # C20 (cached)
        c20_tree = fam_dir / "iqtree_c20.treefile"
        if c20_tree.exists():
            row["nrf_c20"] = compute_nrf(c20_tree, ref_path)
        else:
            row["nrf_c20"] = float("nan")

        # ESM-20 (cached)
        esm_tree = fam_dir / "iqtree_esm20.treefile"
        if esm_tree.exists():
            row["nrf_esm20"] = compute_nrf(esm_tree, ref_path)
        else:
            row["nrf_esm20"] = float("nan")

        # Weighted GMM — this is the new run
        wgmm_prefix = str(fam_dir / "iqtree_esmwgmm")
        ok, rt = run_iqtree(iqtree_exe, aln, wgmm_prefix, "LG+ESMW+G4",
                            extra_args=["--mdef", str(wgmm_nex)], threads=threads)
        if ok:
            row["nrf_wgmm"] = compute_nrf(wgmm_prefix + ".treefile", ref_path)
            log(f"[{fi+1:3d}/{len(ready)}] {fam_id} n={n_taxa} k={gmm_k}: "
                f"Std={nrf_std:.3f} C20={row.get('nrf_c20','?'):.3f} "
                f"ESM20={row.get('nrf_esm20','?'):.3f} WGMM={row['nrf_wgmm']:.3f} ({rt:.0f}s)")
        else:
            row["nrf_wgmm"] = float("nan")
            log(f"[{fi+1:3d}/{len(ready)}] {fam_id} WGMM FAILED ({rt:.0f}s)")

        results.append(row)

    # Write CSV
    out_path = Path("data/ensembl_compara/wgmm_benchmark.csv")
    if results:
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)

    # Summary
    valid = [r for r in results if not np.isnan(r.get("nrf_wgmm", float("nan")))]
    if valid:
        log(f"\n{'='*70}")
        log(f"RESULTS ({len(valid)} families)")
        log(f"{'='*70}")

        for a, b in [("nrf_wgmm", "nrf_std"), ("nrf_wgmm", "nrf_c20"),
                      ("nrf_wgmm", "nrf_esm20"), ("nrf_esm20", "nrf_std")]:
            sub = [r for r in valid if not np.isnan(r.get(b, float("nan")))]
            w = sum(1 for r in sub if r[a] < r[b])
            t = sum(1 for r in sub if r[a] == r[b])
            l = sum(1 for r in sub if r[a] > r[b])
            log(f"  {a:12s} vs {b:12s}: {w}W / {t}T / {l}L")

        for key in ["nrf_std", "nrf_c20", "nrf_esm20", "nrf_wgmm"]:
            vals = [r[key] for r in valid if not np.isnan(r.get(key, float("nan")))]
            if vals:
                log(f"  Mean {key:12s}: {np.mean(vals):.3f}")

        ks = [r["wgmm_k"] for r in valid]
        log(f"  WGMM k: min={min(ks)}, max={max(ks)}, median={np.median(ks):.0f}")

        # By size
        for lo, hi, label in [(1,15,"≤15"), (16,30,"16-30"), (31,50,"31-50"), (51,100,"51-100")]:
            sub = [r for r in valid if lo <= r["n"] <= hi]
            if not sub: continue
            w = sum(1 for r in sub if r["nrf_wgmm"] < r["nrf_std"])
            t = sum(1 for r in sub if r["nrf_wgmm"] == r["nrf_std"])
            l = sum(1 for r in sub if r["nrf_wgmm"] > r["nrf_std"])
            wgmm_mean = np.mean([r["nrf_wgmm"] for r in sub])
            std_mean = np.mean([r["nrf_std"] for r in sub])
            log(f"  Size {label:>7}: Std={std_mean:.3f} WGMM={wgmm_mean:.3f} {w}W/{t}T/{l}L")

    log(f"\nDone. Total time: {time.time()-T0:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
