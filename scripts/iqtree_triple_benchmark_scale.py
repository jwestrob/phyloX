#!/usr/bin/env python3
"""Triple benchmark at scale: Std vs C20 vs ESM-20 across size bins.

Runs on all families that have alignment + marginals + reference tree.
Uses 12 threads for families with >50 taxa, 8 for smaller.

Usage:
    PYTHONPATH=src python scripts/iqtree_triple_benchmark_scale.py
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

sys.path.insert(0, str(Path(__file__).parent))
from marginals_to_sitefreq import marginals_to_sitefreq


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

    mdef = Path("data/ensembl_compara/esm_mixture.nex")
    if not mdef.exists():
        log("ERROR: esm_mixture.nex not found"); return 1

    families_dir = Path("data/ensembl_compara/families")

    # Find all families ready for benchmark
    ready = []
    for d in sorted(families_dir.iterdir()):
        if not d.is_dir():
            continue
        if not all((d / f).exists() for f in
                   ["mafft_aligned.faa", "marginals.npz", "seqs.faa"]):
            continue
        # Need either iqtree.treefile or ref_tree.nwk as reference
        has_ref = (d / "iqtree.treefile").exists()
        if not has_ref:
            continue
        meta_path = d / "metadata.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        n = meta.get("n_seqs", 0)
        mid = meta.get("mean_pairwise_identity", 0)
        ready.append((d.name, n, mid, d))

    log(f"Found {len(ready)} families ready for benchmark")

    # Sort by size for better progress reporting
    ready.sort(key=lambda x: x[1])

    # Size bins for reporting
    bins = [(1, 15, "≤15"), (16, 30, "16-30"), (31, 50, "31-50"),
            (51, 100, "51-100"), (101, 9999, "100+")]
    for lo, hi, label in bins:
        n_in_bin = sum(1 for _, n, _, _ in ready if lo <= n <= hi)
        log(f"  {label}: {n_in_bin} families")

    results = []

    for fi, (fam_id, n_taxa, mean_id, fam_dir) in enumerate(ready):
        aln = fam_dir / "mafft_aligned.faa"

        # Use ref_tree.nwk if it exists, else use iqtree.treefile as reference
        ref = fam_dir / "ref_tree.nwk"
        if not ref.exists():
            ref = fam_dir / "iqtree.treefile"

        # Thread count: 12 for >50 taxa, 8 otherwise
        threads = 12 if n_taxa > 50 else 8

        log(f"\n[{fi+1:3d}/{len(ready)}] {fam_id} (n={n_taxa}, id={mean_id:.2f}, threads={threads})")

        row = {
            "family": fam_id, "n": n_taxa, "mean_id": mean_id,
        }

        # ── Standard LG+G4 ──
        std_tree = fam_dir / "iqtree.treefile"
        std_ll, std_bic = parse_ll_bic(str(fam_dir / "iqtree.iqtree"))
        # If ref IS the iqtree tree, nrf_std is 0 by definition
        if ref == std_tree:
            nrf_std = 0.0
        else:
            nrf_std = compute_nrf(std_tree, ref)
        row["nrf_std"] = nrf_std
        row["ll_std"] = std_ll
        log(f"  LG+G4:     nRF={nrf_std:.3f}")

        # ── C20+G4 ──
        c20_prefix = str(fam_dir / "iqtree_c20")
        ok, rt = run_iqtree(iqtree_exe, aln, c20_prefix, "LG+C20+G4",
                            threads=threads)
        if ok:
            c20_ll, c20_bic = parse_ll_bic(c20_prefix + ".iqtree")
            nrf_c20 = compute_nrf(c20_prefix + ".treefile", ref)
            row["nrf_c20"] = nrf_c20
            row["ll_c20"] = c20_ll
            log(f"  LG+C20+G4: nRF={nrf_c20:.3f} ({rt:.0f}s)")
        else:
            row["nrf_c20"] = row["ll_c20"] = float("nan")
            log(f"  LG+C20+G4: FAILED ({rt:.0f}s)")

        # ── ESM-20+G4 ──
        esm_prefix = str(fam_dir / "iqtree_esm20")
        ok, rt = run_iqtree(iqtree_exe, aln, esm_prefix, "LG+ESM20+G4",
                            extra_args=["--mdef", str(mdef)],
                            threads=threads)
        if ok:
            esm_ll, esm_bic = parse_ll_bic(esm_prefix + ".iqtree")
            nrf_esm = compute_nrf(esm_prefix + ".treefile", ref)
            row["nrf_esm20"] = nrf_esm
            row["ll_esm20"] = esm_ll
            log(f"  LG+ESM20:  nRF={nrf_esm:.3f} ({rt:.0f}s)")
        else:
            row["nrf_esm20"] = row["ll_esm20"] = float("nan")
            log(f"  LG+ESM20:  FAILED ({rt:.0f}s)")

        results.append(row)

    # ── Write CSV ──
    out_path = Path("data/ensembl_compara/scale_benchmark.csv")
    fieldnames = ["family", "n", "mean_id",
                  "nrf_std", "nrf_c20", "nrf_esm20",
                  "ll_std", "ll_c20", "ll_esm20"]
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    log(f"\nResults: {out_path}")

    # ── Summary ──
    valid = [r for r in results
             if not np.isnan(r.get("nrf_c20", float("nan")))
             and not np.isnan(r.get("nrf_esm20", float("nan")))]

    if not valid:
        log("No valid results"); return 0

    # Overall
    esm_v_std = {"W": 0, "T": 0, "L": 0}
    esm_v_c20 = {"W": 0, "T": 0, "L": 0}
    c20_v_std = {"W": 0, "T": 0, "L": 0}
    for r in valid:
        ns, nc, ne = r["nrf_std"], r["nrf_c20"], r["nrf_esm20"]
        if ne < ns: esm_v_std["W"] += 1
        elif ne > ns: esm_v_std["L"] += 1
        else: esm_v_std["T"] += 1
        if ne < nc: esm_v_c20["W"] += 1
        elif ne > nc: esm_v_c20["L"] += 1
        else: esm_v_c20["T"] += 1
        if nc < ns: c20_v_std["W"] += 1
        elif nc > ns: c20_v_std["L"] += 1
        else: c20_v_std["T"] += 1

    log(f"\n{'='*70}")
    log(f"OVERALL ({len(valid)} families)")
    log(f"  ESM-20 vs Std:  {esm_v_std['W']}W / {esm_v_std['T']}T / {esm_v_std['L']}L")
    log(f"  ESM-20 vs C20:  {esm_v_c20['W']}W / {esm_v_c20['T']}T / {esm_v_c20['L']}L")
    log(f"  C20 vs Std:     {c20_v_std['W']}W / {c20_v_std['T']}T / {c20_v_std['L']}L")
    log(f"  Mean nRF: Std={np.mean([r['nrf_std'] for r in valid]):.3f}  "
        f"C20={np.mean([r['nrf_c20'] for r in valid]):.3f}  "
        f"ESM20={np.mean([r['nrf_esm20'] for r in valid]):.3f}")

    # By size bin
    for lo, hi, label in bins:
        subset = [r for r in valid if lo <= r["n"] <= hi]
        if not subset:
            continue
        ew = sum(1 for r in subset if r["nrf_esm20"] < r["nrf_std"])
        et = sum(1 for r in subset if r["nrf_esm20"] == r["nrf_std"])
        el = sum(1 for r in subset if r["nrf_esm20"] > r["nrf_std"])
        ecw = sum(1 for r in subset if r["nrf_esm20"] < r["nrf_c20"])
        ect = sum(1 for r in subset if r["nrf_esm20"] == r["nrf_c20"])
        ecl = sum(1 for r in subset if r["nrf_esm20"] > r["nrf_c20"])
        s_nrf = np.mean([r["nrf_std"] for r in subset])
        c_nrf = np.mean([r["nrf_c20"] for r in subset])
        e_nrf = np.mean([r["nrf_esm20"] for r in subset])
        log(f"\n  Size {label} (n={len(subset)}):")
        log(f"    Mean nRF: Std={s_nrf:.3f}  C20={c_nrf:.3f}  ESM20={e_nrf:.3f}")
        log(f"    ESM vs Std: {ew}W/{et}T/{el}L    ESM vs C20: {ecw}W/{ect}T/{ecl}L")

    # By divergence
    div_bins = [(0, 0.4, "Low (<0.4)"), (0.4, 0.7, "Mid (0.4-0.7)"), (0.7, 1.0, "High (≥0.7)")]
    for lo, hi, label in div_bins:
        subset = [r for r in valid if lo <= r["mean_id"] < hi]
        if not subset:
            continue
        ew = sum(1 for r in subset if r["nrf_esm20"] < r["nrf_std"])
        et = sum(1 for r in subset if r["nrf_esm20"] == r["nrf_std"])
        el = sum(1 for r in subset if r["nrf_esm20"] > r["nrf_std"])
        s_nrf = np.mean([r["nrf_std"] for r in subset])
        c_nrf = np.mean([r["nrf_c20"] for r in subset])
        e_nrf = np.mean([r["nrf_esm20"] for r in subset])
        log(f"\n  Div {label} (n={len(subset)}):")
        log(f"    Mean nRF: Std={s_nrf:.3f}  C20={c_nrf:.3f}  ESM20={e_nrf:.3f}")
        log(f"    ESM vs Std: {ew}W/{et}T/{el}L")

    # By size × divergence
    log(f"\n{'='*70}")
    log("SIZE × DIVERGENCE MATRIX")
    for slo, shi, slabel in bins:
        for dlo, dhi, dlabel in div_bins:
            subset = [r for r in valid if slo <= r["n"] <= shi and dlo <= r["mean_id"] < dhi]
            if not subset:
                continue
            ew = sum(1 for r in subset if r["nrf_esm20"] < r["nrf_std"])
            et = sum(1 for r in subset if r["nrf_esm20"] == r["nrf_std"])
            el = sum(1 for r in subset if r["nrf_esm20"] > r["nrf_std"])
            e_nrf = np.mean([r["nrf_esm20"] for r in subset])
            s_nrf = np.mean([r["nrf_std"] for r in subset])
            log(f"  {slabel:>7} × {dlabel:>12}: n={len(subset):2d}  "
                f"Std={s_nrf:.3f}  ESM={e_nrf:.3f}  {ew}W/{et}T/{el}L")

    log(f"\nDone. Total time: {time.time()-T0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
