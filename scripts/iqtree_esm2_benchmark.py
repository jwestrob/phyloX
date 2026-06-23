#!/usr/bin/env python3
"""IQ-TREE benchmark: standard LG+G4 vs ESM-2 site frequencies.

For each family:
  1. Generate .sitefreq from ESM-2 pseudo-LL marginals
  2. Run IQ-TREE LG+G4 (standard baseline — skip if iqtree.treefile exists)
  3. Run IQ-TREE LG+G4 -fs esm2.sitefreq (our method)
  4. Compare trees to each other and to existing IQ-TREE reference

Usage:
    PYTHONPATH=src python scripts/iqtree_esm2_benchmark.py [--families F1 F2 ...] [--top-n 7]
"""
import argparse
import csv
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from marginals_to_sitefreq import marginals_to_sitefreq

T0 = time.time()
def log(msg): print(f"[{time.time()-T0:6.1f}s] {msg}", flush=True)


def find_iqtree():
    """Find IQ-TREE executable (real binary, not pyenv shim)."""
    # Check conda envs first (most reliable)
    for pattern in [
        os.path.expanduser("~/.pyenv/versions/*/envs/iqtree_env/bin/iqtree3"),
        os.path.expanduser("~/.pyenv/versions/*/envs/iqtree_env/bin/iqtree2"),
        os.path.expanduser("~/.pyenv/versions/*/envs/iqtree_env/bin/iqtree"),
        os.path.expanduser("~/.pyenv/versions/*/envs/*/bin/iqtree3"),
        os.path.expanduser("~/miniconda3/envs/*/bin/iqtree*"),
    ]:
        matches = sorted(glob.glob(pattern))
        for m in matches:
            # Skip pyenv shims, require real binary
            if "shims" not in m and os.access(m, os.X_OK):
                return m
    # Fallback to PATH but skip pyenv shims
    for name in ["iqtree3", "iqtree2", "iqtree"]:
        path = shutil.which(name)
        if path and "shims" not in path:
            return path
    return None


def parse_fasta(path):
    records = []
    name, seq = "", ""
    for line in open(path):
        if line.startswith(">"):
            if name: records.append((name, seq))
            name = line[1:].strip().split()[0]; seq = ""
        else: seq += line.strip()
    if name: records.append((name, seq))
    return records


def compute_nrf(tree1_path, tree2_path):
    """Compute normalized RF distance between two Newick tree files."""
    try:
        from ete3 import Tree
        t1 = Tree(Path(tree1_path).read_text().strip())
        t2 = Tree(Path(tree2_path).read_text().strip())
        rf, max_rf, _, _, _, _, _ = t1.robinson_foulds(t2, unrooted_trees=True)
        if max_rf == 0:
            return 0.0
        return rf / max_rf
    except Exception as e:
        log(f"    nRF error: {e}")
        return float("nan")


def parse_iqtree_log(log_path):
    """Extract key stats from IQ-TREE .iqtree log file."""
    stats = {}
    if not Path(log_path).exists():
        return stats
    text = Path(log_path).read_text()
    for line in text.split("\n"):
        if "Log-likelihood of the tree:" in line:
            try:
                stats["loglik"] = float(line.split(":")[1].strip().split()[0])
            except (ValueError, IndexError):
                pass
        if "Bayesian information criterion" in line:
            try:
                stats["bic"] = float(line.split(":")[1].strip())
            except (ValueError, IndexError):
                pass
        if "Akaike information criterion" in line and "corrected" not in line.lower():
            try:
                stats["aic"] = float(line.split(":")[1].strip())
            except (ValueError, IndexError):
                pass
        if "Total wall-clock time" in line:
            try:
                stats["wall_time_s"] = float(line.split(":")[1].strip().split()[0])
            except (ValueError, IndexError):
                pass
    return stats


def run_iqtree(iqtree_exe, alignment, prefix, model="LG+G4", sitefreq=None,
               bootstrap=1000, threads=4, seed=42, extra_args=None):
    """Run IQ-TREE. Returns (success, runtime_seconds).

    Detects IQ-TREE version and uses appropriate flags:
      v3: --prefix, --seed, -B, -T, --site-freq
      v2: -pre, -seed, -bb, -nt, -fs
    """
    # Detect version
    try:
        ver_out = subprocess.run([iqtree_exe, "--version"], capture_output=True, text=True, timeout=10)
        is_v3 = "version 3" in ver_out.stdout.lower() or "iqtree3" in iqtree_exe.lower()
    except Exception:
        is_v3 = False

    if is_v3:
        cmd = [
            iqtree_exe,
            "-s", str(alignment),
            "-m", model,
            "-B", str(bootstrap),
            "-T", str(threads),
            "--seed", str(seed),
            "--prefix", str(prefix),
            "--redo",
        ]
    else:
        cmd = [
            iqtree_exe,
            "-s", str(alignment),
            "-m", model,
            "-bb", str(bootstrap),
            "-nt", str(threads),
            "-seed", str(seed),
            "-pre", str(prefix),
            "--redo",
        ]
    # -fs works in both v2 and v3 for supplying site frequency file
    if sitefreq:
        cmd.extend(["-fs", str(sitefreq)])
    if extra_args:
        cmd.extend(extra_args)

    t0 = time.time()
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        runtime = time.time() - t0
        if result.returncode != 0:
            log(f"    IQ-TREE failed: {result.stderr[-300:]}")
            return False, runtime
        return True, runtime
    except subprocess.TimeoutExpired:
        return False, time.time() - t0


def benchmark_family(fam_dir, iqtree_exe, skip_baseline=True):
    """Run IQ-TREE with and without ESM-2 site frequencies on one family.

    Returns list of result dicts (one per model configuration).
    """
    fam_dir = Path(fam_dir)
    fam_id = fam_dir.name
    aln_path = fam_dir / "mafft_aligned.faa"
    results = []

    if not aln_path.exists():
        log(f"  No alignment for {fam_id}")
        return results

    # Get family metadata
    meta = {}
    meta_path = fam_dir / "metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
    n_taxa = len(parse_fasta(str(aln_path)))
    mean_id = meta.get("mean_pairwise_identity", 0.0)

    # Reference tree (existing IQ-TREE LG+G4 run)
    ref_tree_path = fam_dir / "iqtree.treefile"

    # ── Config 1: Standard LG+G4 (use existing if available) ──
    if ref_tree_path.exists() and skip_baseline:
        log(f"  LG+G4: using existing {ref_tree_path.name}")
        std_stats = parse_iqtree_log(str(fam_dir / "iqtree.iqtree"))
        results.append({
            "family": fam_id, "n": n_taxa, "mean_id": mean_id,
            "config": "LG+G4_standard",
            "loglik": std_stats.get("loglik", float("nan")),
            "bic": std_stats.get("bic", float("nan")),
            "nrf_vs_ref": 0.0,  # it IS the reference
            "wall_time_s": std_stats.get("wall_time_s", float("nan")),
        })
    else:
        prefix = str(fam_dir / "iqtree_std")
        log(f"  Running LG+G4 standard...")
        ok, rt = run_iqtree(iqtree_exe, aln_path, prefix)
        if ok:
            std_stats = parse_iqtree_log(prefix + ".iqtree")
            std_tree = prefix + ".treefile"
            nrf = compute_nrf(std_tree, ref_tree_path) if ref_tree_path.exists() else float("nan")
            results.append({
                "family": fam_id, "n": n_taxa, "mean_id": mean_id,
                "config": "LG+G4_standard",
                "loglik": std_stats.get("loglik", float("nan")),
                "bic": std_stats.get("bic", float("nan")),
                "nrf_vs_ref": nrf,
                "wall_time_s": rt,
            })

    # ── Generate .sitefreq from ESM-2 marginals ──
    log(f"  Generating ESM-2 site frequencies...")
    try:
        sitefreq_path = marginals_to_sitefreq(fam_dir)
    except Exception as e:
        log(f"  ERROR generating sitefreq: {e}")
        return results

    # ── Config 2: LG+G4 with ESM-2 site frequencies ──
    prefix_esm2 = str(fam_dir / "iqtree_esm2")
    log(f"  Running LG+G4 + ESM-2 sitefreq...")
    ok, rt = run_iqtree(iqtree_exe, aln_path, prefix_esm2, model="LG+G4",
                        sitefreq=sitefreq_path)
    if ok:
        esm2_stats = parse_iqtree_log(prefix_esm2 + ".iqtree")
        esm2_tree = prefix_esm2 + ".treefile"
        nrf_vs_ref = compute_nrf(esm2_tree, ref_tree_path) if ref_tree_path.exists() else float("nan")
        results.append({
            "family": fam_id, "n": n_taxa, "mean_id": mean_id,
            "config": "LG+G4+ESM2freq",
            "loglik": esm2_stats.get("loglik", float("nan")),
            "bic": esm2_stats.get("bic", float("nan")),
            "nrf_vs_ref": nrf_vs_ref,
            "wall_time_s": rt,
        })
        log(f"    LL={esm2_stats.get('loglik','?')}, BIC={esm2_stats.get('bic','?')}, nRF={nrf_vs_ref:.3f}")
    else:
        log(f"  IQ-TREE ESM-2 run failed for {fam_id}")

    # ── Config 3: LG+I+G4 with ESM-2 site frequencies ──
    prefix_esm2_ig = str(fam_dir / "iqtree_esm2_ig")
    log(f"  Running LG+I+G4 + ESM-2 sitefreq...")
    ok, rt = run_iqtree(iqtree_exe, aln_path, prefix_esm2_ig, model="LG+I+G4",
                        sitefreq=sitefreq_path)
    if ok:
        ig_stats = parse_iqtree_log(prefix_esm2_ig + ".iqtree")
        ig_tree = prefix_esm2_ig + ".treefile"
        nrf_vs_ref = compute_nrf(ig_tree, ref_tree_path) if ref_tree_path.exists() else float("nan")
        results.append({
            "family": fam_id, "n": n_taxa, "mean_id": mean_id,
            "config": "LG+I+G4+ESM2freq",
            "loglik": ig_stats.get("loglik", float("nan")),
            "bic": ig_stats.get("bic", float("nan")),
            "nrf_vs_ref": nrf_vs_ref,
            "wall_time_s": rt,
        })
        log(f"    LL={ig_stats.get('loglik','?')}, BIC={ig_stats.get('bic','?')}, nRF={nrf_vs_ref:.3f}")

    return results


def get_top_families(n=7):
    """Get top N families by OU percentile from ou_20d_results.csv."""
    csv_path = Path("data/ensembl_compara/ou_20d_results.csv")
    if not csv_path.exists():
        return []
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: (-float(r["pctl"]), -float(r["gap"])))
    return [r["family"] for r in rows[:n]]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--families", nargs="*", help="Family IDs (default: top N by OU percentile)")
    parser.add_argument("--top-n", type=int, default=7, help="Number of top families if --families not given")
    parser.add_argument("--output", type=str, default="data/ensembl_compara/iqtree_esm2_results.csv")
    args = parser.parse_args()

    iqtree_exe = find_iqtree()
    if not iqtree_exe:
        log("ERROR: IQ-TREE not found. Install with: conda install -c bioconda iqtree")
        return 1
    log(f"IQ-TREE: {iqtree_exe}")

    families_dir = Path("data/ensembl_compara/families")
    if args.families:
        family_ids = args.families
    else:
        family_ids = get_top_families(args.top_n)

    log(f"Benchmarking {len(family_ids)} families: {family_ids}")

    all_results = []
    for fi, fam_id in enumerate(family_ids):
        fam_dir = families_dir / fam_id
        if not fam_dir.exists():
            log(f"[{fi+1}/{len(family_ids)}] {fam_id} — not found, skip")
            continue

        log(f"\n[{fi+1}/{len(family_ids)}] {fam_id}")
        results = benchmark_family(fam_dir, iqtree_exe)
        all_results.extend(results)

    # Write CSV
    if all_results:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
            writer.writeheader()
            writer.writerows(all_results)
        log(f"\nResults written to {out_path}")

    # Summary
    log(f"\n{'='*75}")
    log(f"{'Family':<12} {'Config':<22} {'LogLik':>12} {'BIC':>12} {'nRF':>8}")
    log("-" * 75)
    for r in all_results:
        ll = f"{r['loglik']:.1f}" if not np.isnan(r.get('loglik', float('nan'))) else "N/A"
        bic = f"{r['bic']:.1f}" if not np.isnan(r.get('bic', float('nan'))) else "N/A"
        nrf = f"{r['nrf_vs_ref']:.3f}" if not np.isnan(r.get('nrf_vs_ref', float('nan'))) else "N/A"
        log(f"{r['family']:<12} {r['config']:<22} {ll:>12} {bic:>12} {nrf:>8}")

    # Compare ESM2 vs standard
    esm2_results = [r for r in all_results if r["config"] == "LG+G4+ESM2freq"]
    if esm2_results:
        nrfs = [r["nrf_vs_ref"] for r in esm2_results if not np.isnan(r["nrf_vs_ref"])]
        if nrfs:
            log(f"\nESM-2 site freq results ({len(nrfs)} families):")
            log(f"  Mean nRF vs IQ-TREE reference: {np.mean(nrfs):.3f}")
            log(f"  Families with nRF=0 (identical tree): {sum(1 for x in nrfs if x == 0.0)}/{len(nrfs)}")
            log(f"  Families with nRF<0.25: {sum(1 for x in nrfs if x < 0.25)}/{len(nrfs)}")

    log(f"\nDone. Total time: {time.time()-T0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
