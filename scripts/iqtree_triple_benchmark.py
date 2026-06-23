#!/usr/bin/env python3
"""Head-to-head: Standard LG+G4 vs C20+G4 vs ESM-20+G4 on all 50 Compara families.

Three IQ-TREE runs per family, all compared to the Compara reconciled reference tree.

Usage:
    PYTHONPATH=src python scripts/iqtree_triple_benchmark.py [--n 50]
"""
import argparse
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


def run_iqtree(exe, aln, prefix, model, extra_args=None, threads=4):
    """Run IQ-TREE. Returns (success, runtime_s)."""
    # Skip if treefile already exists and is recent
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
        for line in err[-5:]:
            if line.strip():
                log(f"    ERR: {line.strip()[:120]}")
        return False, rt
    return True, rt


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=50, help="Number of families")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--output", default="data/ensembl_compara/triple_benchmark.csv")
    args = parser.parse_args()

    iqtree_exe = find_iqtree()
    if not iqtree_exe:
        log("ERROR: IQ-TREE not found"); return 1
    log(f"IQ-TREE: {iqtree_exe}")

    mdef = Path("data/ensembl_compara/esm_mixture.nex")
    if not mdef.exists():
        log("ERROR: esm_mixture.nex not found — run build_esm2_mixture.py first"); return 1

    families_dir = Path("data/ensembl_compara/families")

    # Get all families with marginals + alignment + reference tree + IQ-TREE baseline
    csv_path = Path("data/ensembl_compara/ou_20d_results.csv")
    id_map = {}
    pctl_map = {}
    family_ids = []
    if csv_path.exists():
        with open(csv_path) as f:
            for r in csv.DictReader(f):
                fam = r["family"]
                fam_dir = families_dir / fam
                if (fam_dir / "mafft_aligned.faa").exists() and \
                   (fam_dir / "ref_tree.nwk").exists() and \
                   (fam_dir / "iqtree.treefile").exists():
                    family_ids.append(fam)
                    id_map[fam] = float(r["mean_id"])
                    pctl_map[fam] = float(r["pctl"])
        family_ids = family_ids[:args.n]

    log(f"Running triple benchmark on {len(family_ids)} families")
    log(f"Models: LG+G4 (std), LG+C20+G4, LG+ESM20+G4")

    results = []

    for fi, fam_id in enumerate(family_ids):
        fam_dir = families_dir / fam_id
        aln = fam_dir / "mafft_aligned.faa"
        ref = fam_dir / "ref_tree.nwk"

        log(f"\n[{fi+1:2d}/{len(family_ids)}] {fam_id} (id={id_map.get(fam_id,0):.2f}, OU pctl={pctl_map.get(fam_id,0):.0f})")

        row = {
            "family": fam_id,
            "n": len([1 for line in open(aln) if line.startswith(">")]),
            "mean_id": id_map.get(fam_id, 0),
            "ou_pctl": pctl_map.get(fam_id, 0),
        }

        # ── 1. Standard LG+G4 (use existing) ──
        std_tree = fam_dir / "iqtree.treefile"
        std_ll, std_bic = parse_ll_bic(str(fam_dir / "iqtree.iqtree"))
        nrf_std = compute_nrf(std_tree, ref)
        row["nrf_std"] = nrf_std
        row["ll_std"] = std_ll
        row["bic_std"] = std_bic
        log(f"  LG+G4:     nRF={nrf_std:.3f}")

        # ── 2. LG+C20+G4 ──
        # C20 in IQ-TREE needs a guide tree first, then PMSF
        # But we can also run it directly as a mixture: LG+C20+G4
        c20_prefix = str(fam_dir / "iqtree_c20")
        ok, rt = run_iqtree(iqtree_exe, aln, c20_prefix, "LG+C20+G4",
                            threads=args.threads)
        if ok:
            c20_ll, c20_bic = parse_ll_bic(c20_prefix + ".iqtree")
            nrf_c20 = compute_nrf(c20_prefix + ".treefile", ref)
            row["nrf_c20"] = nrf_c20
            row["ll_c20"] = c20_ll
            row["bic_c20"] = c20_bic
            log(f"  LG+C20+G4: nRF={nrf_c20:.3f} ({rt:.0f}s)")
        else:
            row["nrf_c20"] = row["ll_c20"] = row["bic_c20"] = float("nan")
            log(f"  LG+C20+G4: FAILED ({rt:.0f}s)")

        # ── 3. LG+ESM20+G4 ──
        esm_prefix = str(fam_dir / "iqtree_esm20")
        ok, rt = run_iqtree(iqtree_exe, aln, esm_prefix, "LG+ESM20+G4",
                            extra_args=["--mdef", str(mdef)],
                            threads=args.threads)
        if ok:
            esm_ll, esm_bic = parse_ll_bic(esm_prefix + ".iqtree")
            nrf_esm = compute_nrf(esm_prefix + ".treefile", ref)
            row["nrf_esm20"] = nrf_esm
            row["ll_esm20"] = esm_ll
            row["bic_esm20"] = esm_bic
            log(f"  LG+ESM20:  nRF={nrf_esm:.3f} ({rt:.0f}s)")
        else:
            row["nrf_esm20"] = row["ll_esm20"] = row["bic_esm20"] = float("nan")
            log(f"  LG+ESM20:  FAILED ({rt:.0f}s)")

        results.append(row)

    # ── Write CSV ──
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["family", "n", "mean_id", "ou_pctl",
                  "nrf_std", "nrf_c20", "nrf_esm20",
                  "ll_std", "ll_c20", "ll_esm20",
                  "bic_std", "bic_c20", "bic_esm20"]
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

    log(f"\n{'='*95}")
    log(f"{'Family':<12} {'id':>5} {'pctl':>5} | {'Std':>6} {'C20':>6} {'ESM20':>6} | {'best':>6}")
    log("-" * 95)

    std_wins = c20_wins = esm_wins = ties = 0
    esm_vs_std_wins = esm_vs_std_losses = esm_vs_std_ties = 0
    esm_vs_c20_wins = esm_vs_c20_losses = esm_vs_c20_ties = 0

    for r in valid:
        ns = r["nrf_std"]
        nc = r["nrf_c20"]
        ne = r["nrf_esm20"]
        best_val = min(ns, nc, ne)
        best = []
        if ns == best_val: best.append("Std")
        if nc == best_val: best.append("C20")
        if ne == best_val: best.append("ESM")
        best_str = "/".join(best)

        if ne < ns: esm_vs_std_wins += 1
        elif ne > ns: esm_vs_std_losses += 1
        else: esm_vs_std_ties += 1

        if ne < nc: esm_vs_c20_wins += 1
        elif ne > nc: esm_vs_c20_losses += 1
        else: esm_vs_c20_ties += 1

        log(f"{r['family']:<12} {r['mean_id']:>5.2f} {r['ou_pctl']:>5.0f} | "
            f"{ns:>6.3f} {nc:>6.3f} {ne:>6.3f} | {best_str}")

    log(f"\n{'='*60}")
    log(f"ESM-20 vs Standard: {esm_vs_std_wins}W / {esm_vs_std_ties}T / {esm_vs_std_losses}L")
    log(f"ESM-20 vs C20:      {esm_vs_c20_wins}W / {esm_vs_c20_ties}T / {esm_vs_c20_losses}L")

    nrfs_std = [r["nrf_std"] for r in valid]
    nrfs_c20 = [r["nrf_c20"] for r in valid]
    nrfs_esm = [r["nrf_esm20"] for r in valid]
    log(f"\nMean nRF:  Std={np.mean(nrfs_std):.3f}  C20={np.mean(nrfs_c20):.3f}  ESM20={np.mean(nrfs_esm):.3f}")
    log(f"Median:    Std={np.median(nrfs_std):.3f}  C20={np.median(nrfs_c20):.3f}  ESM20={np.median(nrfs_esm):.3f}")

    # Stratify by divergence
    low_div = [r for r in valid if r["mean_id"] < 0.4]
    mid_div = [r for r in valid if 0.4 <= r["mean_id"] < 0.7]
    high_div = [r for r in valid if r["mean_id"] >= 0.7]

    for label, subset in [("Low div (<0.4)", low_div),
                          ("Mid div (0.4-0.7)", mid_div),
                          ("High div (≥0.7)", high_div)]:
        if not subset:
            continue
        s_nrf = np.mean([r["nrf_std"] for r in subset])
        c_nrf = np.mean([r["nrf_c20"] for r in subset])
        e_nrf = np.mean([r["nrf_esm20"] for r in subset])
        ew = sum(1 for r in subset if r["nrf_esm20"] < r["nrf_std"])
        el = sum(1 for r in subset if r["nrf_esm20"] > r["nrf_std"])
        log(f"  {label:20s} n={len(subset):2d}  Std={s_nrf:.3f} C20={c_nrf:.3f} ESM20={e_nrf:.3f}  "
            f"ESM vs Std: {ew}W/{len(subset)-ew-el}T/{el}L")

    log(f"\nDone. Total time: {time.time()-T0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
