#!/usr/bin/env python3
"""Benchmark: Standard vs C20 vs global ESM-20 vs per-family GMM.

Runs on all families that have marginals + alignment + reference tree + esm_gmm.nex.

Usage:
    PYTHONPATH=src python scripts/iqtree_gmm_benchmark.py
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


def run_iqtree(exe, aln, prefix, model, extra_args=None, threads=8):
    treefile = Path(prefix + ".treefile")
    if treefile.exists():
        return True, 0.0
    cmd = [exe, "-s", str(aln), "-m", model,
           "-B", "1000", "-T", str(threads), "--seed", "42",
           "--prefix", str(prefix), "--redo"]
    if extra_args:
        cmd.extend(extra_args)
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    rt = time.time() - t0
    if proc.returncode != 0:
        err = proc.stderr.strip().split("\n")
        for line in err[-3:]:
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
    global_mdef = Path("data/ensembl_compara/esm_mixture.nex")

    # Find all families ready for benchmark
    ready = []
    for d in sorted(families_dir.iterdir()):
        if not d.is_dir():
            continue
        needed = ["mafft_aligned.faa", "marginals.npz", "seqs.faa", "esm_gmm.nex"]
        if not all((d / f).exists() for f in needed):
            continue
        if not (d / "iqtree.treefile").exists():
            continue
        meta_path = d / "metadata.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        n = meta.get("n_seqs", 0)
        mid = meta.get("mean_pairwise_identity", 0)
        ready.append((d.name, n, mid, d))

    ready.sort(key=lambda x: x[1])
    log(f"Found {len(ready)} families with per-family GMM models")

    results = []

    for fi, (fam_id, n_taxa, mean_id, fam_dir) in enumerate(ready):
        aln = fam_dir / "mafft_aligned.faa"
        ref = fam_dir / "ref_tree.nwk"
        if not ref.exists():
            ref = fam_dir / "iqtree.treefile"

        threads = 12 if n_taxa > 50 else 8

        # Read GMM k from the model file
        gmm_nex = fam_dir / "esm_gmm.nex"
        gmm_k = gmm_nex.read_text().count("frequency ")

        log(f"\n[{fi+1:3d}/{len(ready)}] {fam_id} (n={n_taxa}, id={mean_id:.2f}, gmm_k={gmm_k})")

        row = {"family": fam_id, "n": n_taxa, "mean_id": mean_id, "gmm_k": gmm_k}

        # ── Standard ──
        std_tree = fam_dir / "iqtree.treefile"
        std_ll, std_bic = parse_ll_bic(str(fam_dir / "iqtree.iqtree"))
        nrf_std = 0.0 if ref == std_tree else compute_nrf(std_tree, ref)
        row["nrf_std"] = nrf_std
        row["ll_std"] = std_ll
        log(f"  LG+G4:      nRF={nrf_std:.3f}")

        # ── C20 ──
        c20_prefix = str(fam_dir / "iqtree_c20")
        ok, rt = run_iqtree(iqtree_exe, aln, c20_prefix, "LG+C20+G4", threads=threads)
        if ok:
            c20_ll, c20_bic = parse_ll_bic(c20_prefix + ".iqtree")
            nrf_c20 = compute_nrf(c20_prefix + ".treefile", ref)
            row["nrf_c20"] = nrf_c20
            row["ll_c20"] = c20_ll
            log(f"  LG+C20+G4:  nRF={nrf_c20:.3f} ({rt:.0f}s)")
        else:
            row["nrf_c20"] = row["ll_c20"] = float("nan")
            log(f"  LG+C20+G4:  FAILED ({rt:.0f}s)")

        # ── Global ESM-20 ──
        if global_mdef.exists():
            esm_prefix = str(fam_dir / "iqtree_esm20")
            ok, rt = run_iqtree(iqtree_exe, aln, esm_prefix, "LG+ESM20+G4",
                                extra_args=["--mdef", str(global_mdef)], threads=threads)
            if ok:
                esm_ll, esm_bic = parse_ll_bic(esm_prefix + ".iqtree")
                nrf_esm = compute_nrf(esm_prefix + ".treefile", ref)
                row["nrf_esm20"] = nrf_esm
                row["ll_esm20"] = esm_ll
                log(f"  LG+ESM20:   nRF={nrf_esm:.3f} ({rt:.0f}s)")
            else:
                row["nrf_esm20"] = row["ll_esm20"] = float("nan")
                log(f"  LG+ESM20:   FAILED ({rt:.0f}s)")

        # ── Per-family GMM ──
        gmm_prefix = str(fam_dir / "iqtree_esmgmm")
        ok, rt = run_iqtree(iqtree_exe, aln, gmm_prefix, "LG+ESMG+G4",
                            extra_args=["--mdef", str(gmm_nex)], threads=threads)
        if ok:
            gmm_ll, gmm_bic = parse_ll_bic(gmm_prefix + ".iqtree")
            nrf_gmm = compute_nrf(gmm_prefix + ".treefile", ref)
            row["nrf_gmm"] = nrf_gmm
            row["ll_gmm"] = gmm_ll
            row["bic_gmm"] = gmm_bic
            log(f"  LG+ESMG+G4: nRF={nrf_gmm:.3f} k={gmm_k} ({rt:.0f}s)")
        else:
            row["nrf_gmm"] = row["ll_gmm"] = row["bic_gmm"] = float("nan")
            log(f"  LG+ESMG+G4: FAILED ({rt:.0f}s)")

        results.append(row)

    # ── Write CSV ──
    out_path = Path("data/ensembl_compara/gmm_benchmark.csv")
    if results:
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        log(f"\nResults: {out_path}")

    # ── Summary ──
    valid = [r for r in results if not any(
        np.isnan(r.get(k, float("nan"))) for k in ["nrf_c20", "nrf_gmm"])]

    if valid:
        log(f"\n{'='*80}")
        log(f"OVERALL ({len(valid)} families)")

        for label, key in [("GMM vs Std", ("nrf_gmm", "nrf_std")),
                           ("GMM vs C20", ("nrf_gmm", "nrf_c20")),
                           ("GMM vs ESM20", ("nrf_gmm", "nrf_esm20")),
                           ("ESM20 vs Std", ("nrf_esm20", "nrf_std")),
                           ("C20 vs Std", ("nrf_c20", "nrf_std"))]:
            a_key, b_key = key
            sub = [r for r in valid if not np.isnan(r.get(a_key, float("nan")))]
            w = sum(1 for r in sub if r[a_key] < r[b_key])
            t = sum(1 for r in sub if r[a_key] == r[b_key])
            l = sum(1 for r in sub if r[a_key] > r[b_key])
            log(f"  {label:16s}: {w}W / {t}T / {l}L")

        log(f"\nMean nRF:")
        for label, key in [("Std", "nrf_std"), ("C20", "nrf_c20"),
                           ("ESM20", "nrf_esm20"), ("GMM", "nrf_gmm")]:
            vals = [r[key] for r in valid if not np.isnan(r.get(key, float("nan")))]
            if vals:
                log(f"  {label:8s}: {np.mean(vals):.3f} (n={len(vals)})")

        # By size
        bins = [(1, 15, "≤15"), (16, 30, "16-30"), (31, 50, "31-50"),
                (51, 100, "51-100")]
        for lo, hi, label in bins:
            sub = [r for r in valid if lo <= r["n"] <= hi]
            if not sub:
                continue
            gw = sum(1 for r in sub if r["nrf_gmm"] < r["nrf_std"])
            gt = sum(1 for r in sub if r["nrf_gmm"] == r["nrf_std"])
            gl = sum(1 for r in sub if r["nrf_gmm"] > r["nrf_std"])
            g_nrf = np.mean([r["nrf_gmm"] for r in sub])
            s_nrf = np.mean([r["nrf_std"] for r in sub])
            log(f"\n  Size {label} (n={len(sub)}):")
            log(f"    Std={s_nrf:.3f}  GMM={g_nrf:.3f}  GMM vs Std: {gw}W/{gt}T/{gl}L")

        # K distribution
        ks = [r["gmm_k"] for r in valid]
        log(f"\nGMM k distribution: min={min(ks)}, max={max(ks)}, "
            f"median={np.median(ks):.0f}, mean={np.mean(ks):.1f}")

    log(f"\nDone. Total time: {time.time()-T0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
