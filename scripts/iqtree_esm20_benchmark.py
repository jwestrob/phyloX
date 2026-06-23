#!/usr/bin/env python3
"""Run IQ-TREE with ESM-20 mixture model on benchmark families.

Usage:
    PYTHONPATH=src python scripts/iqtree_esm20_benchmark.py [--families F1 F2 ...] [--top-n 7]
"""
import argparse
import csv
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

T0 = time.time()
def log(msg): print(f"[{time.time()-T0:6.1f}s] {msg}", flush=True)


def find_iqtree():
    for pattern in [
        os.path.expanduser("~/.pyenv/versions/*/envs/iqtree_env/bin/iqtree3"),
    ]:
        matches = sorted(glob.glob(pattern))
        for m in matches:
            if "shims" not in m and os.access(m, os.X_OK):
                return m
    return None


def compute_nrf(tree1_path, tree2_path):
    from ete3 import Tree
    t1 = Tree(Path(tree1_path).read_text().strip())
    t2 = Tree(Path(tree2_path).read_text().strip())
    rf, max_rf, _, _, _, _, _ = t1.robinson_foulds(t2, unrooted_trees=True)
    return rf / max_rf if max_rf > 0 else 0.0


def parse_ll_bic(iqtree_path):
    if not Path(iqtree_path).exists():
        return float("nan"), float("nan")
    text = Path(iqtree_path).read_text()
    ll = re.search(r"Log-likelihood of the tree: ([-\d.]+)", text)
    bic = re.search(r"Bayesian information criterion.*?: ([\d.]+)", text)
    return (float(ll.group(1)) if ll else float("nan"),
            float(bic.group(1)) if bic else float("nan"))


def get_top_families(n=7):
    csv_path = Path("data/ensembl_compara/ou_20d_results.csv")
    if not csv_path.exists():
        return []
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: (-float(r["pctl"]), -float(r["gap"])))
    return [r["family"] for r in rows[:n]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--families", nargs="*")
    parser.add_argument("--top-n", type=int, default=7)
    args = parser.parse_args()

    iqtree_exe = find_iqtree()
    if not iqtree_exe:
        log("ERROR: IQ-TREE not found"); return 1
    log(f"IQ-TREE: {iqtree_exe}")

    mdef = Path("data/ensembl_compara/esm_mixture.nex")
    if not mdef.exists():
        log("ERROR: Run build_esm2_mixture.py first"); return 1

    families_dir = Path("data/ensembl_compara/families")
    family_ids = args.families or get_top_families(args.top_n)

    id_map = {}
    csv_path = Path("data/ensembl_compara/ou_20d_results.csv")
    if csv_path.exists():
        with open(csv_path) as f:
            for r in csv.DictReader(f):
                id_map[r["family"]] = float(r["mean_id"])

    log(f"Families: {family_ids}")
    results = []

    for fi, fam_id in enumerate(family_ids):
        fam_dir = families_dir / fam_id
        aln_path = fam_dir / "mafft_aligned.faa"
        ref_path = fam_dir / "ref_tree.nwk"

        if not aln_path.exists() or not ref_path.exists():
            log(f"[{fi+1}/{len(family_ids)}] {fam_id} — skip")
            continue

        log(f"\n[{fi+1}/{len(family_ids)}] {fam_id}")

        # Standard baseline
        std_ll, std_bic = parse_ll_bic(str(fam_dir / "iqtree.iqtree"))
        nrf_std = compute_nrf(fam_dir / "iqtree.treefile", ref_path)
        log(f"  Standard: nRF={nrf_std:.3f}, LL={std_ll:.1f}")

        # ESM-20 mixture
        prefix = str(fam_dir / "iqtree_esm20")
        cmd = [
            iqtree_exe,
            "-s", str(aln_path),
            "-m", "LG+ESM20+G4",
            "--mdef", str(mdef),
            "-B", "1000", "-T", "4", "--seed", "42",
            "--prefix", prefix, "--redo",
        ]
        t0 = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        rt = time.time() - t0

        if proc.returncode != 0:
            log(f"  ESM20: FAILED ({rt:.0f}s)")
            log(f"  {proc.stderr[-200:]}")
            continue

        esm20_ll, esm20_bic = parse_ll_bic(prefix + ".iqtree")
        nrf_esm20 = compute_nrf(prefix + ".treefile", ref_path)
        log(f"  ESM20:    nRF={nrf_esm20:.3f}, LL={esm20_ll:.1f}, BIC={esm20_bic:.1f} ({rt:.0f}s)")

        better = "✓" if nrf_esm20 < nrf_std else ("=" if nrf_esm20 == nrf_std else "✗")
        results.append({
            "family": fam_id, "mean_id": id_map.get(fam_id, 0),
            "nrf_std": nrf_std, "nrf_esm20": nrf_esm20, "better": better,
            "ll_std": std_ll, "ll_esm20": esm20_ll,
            "bic_std": std_bic, "bic_esm20": esm20_bic,
            "runtime_s": round(rt, 1),
        })

    # Summary
    log(f"\n{'='*85}")
    log(f"{'Family':<12} {'mean_id':>7} {'Std nRF':>8} {'ESM20 nRF':>10} {'':>2} {'ΔLL':>8} {'ΔBIC':>10}")
    log("-" * 85)
    for r in results:
        dll = r["ll_esm20"] - r["ll_std"]
        dbic = r["bic_esm20"] - r["bic_std"]
        log(f"{r['family']:<12} {r['mean_id']:>7.2f} {r['nrf_std']:>8.3f} {r['nrf_esm20']:>10.3f} {r['better']:>2} {dll:>+8.0f} {dbic:>+10.0f}")

    wins = sum(1 for r in results if r["better"] == "✓")
    ties = sum(1 for r in results if r["better"] == "=")
    losses = sum(1 for r in results if r["better"] == "✗")
    log(f"\nESM-20 mixture: {wins} wins, {ties} ties, {losses} losses vs standard LG+G4")

    # Write CSV
    out_path = Path("data/ensembl_compara/iqtree_esm20_results.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    log(f"Results: {out_path}")
    log(f"\nDone. Total time: {time.time()-T0:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
