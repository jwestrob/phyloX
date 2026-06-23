#!/usr/bin/env python3
"""Master benchmark script: run RevBayes tree inference on ESM-2 marginal data
and compare inferred trees to IQ-TREE reference trees.

Pipeline per family:
  1. Convert marginals to Nexus (marginals_to_revbayes.py)
  2. Run RevBayes with each model (mvBM, mvBM_gamma, mvOU)
  3. Parse outputs, compute ESS, RF distances
  4. Write summary CSV

Usage:
    python run_revbayes_benchmark.py [--families EC018179 EC018188 ...]
                                     [--models mvBM mvBM_gamma mvOU]
                                     [--top-n 3]
                                     [--use-true-marginals]
                                     [--dry-run]

If --families is not given, uses the top N families from ou_20d_results.csv
(ranked by percentile, then by gap score).
"""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
FAMILIES_DIR = REPO_ROOT / "data" / "ensembl_compara" / "families"
RESULTS_CSV = REPO_ROOT / "data" / "ensembl_compara" / "ou_20d_results.csv"
SCRIPTS_DIR = REPO_ROOT / "scripts"
REVBAYES_DIR = SCRIPTS_DIR / "revbayes"

# RevBayes script paths
REV_SCRIPTS = {
    "mvBM": REVBAYES_DIR / "mvBM_tree_inference.Rev",
    "mvBM_gamma": REVBAYES_DIR / "mvBM_site_rates.Rev",
    "mvOU": REVBAYES_DIR / "mvOU_tree_inference.Rev",
}

T0 = time.time()


def log(msg):
    print(f"[{time.time()-T0:7.1f}s] {msg}", flush=True)


def get_top_families(n=3):
    """Read ou_20d_results.csv and return top N families by percentile."""
    if not RESULTS_CSV.exists():
        log(f"WARNING: {RESULTS_CSV} not found, cannot auto-select families")
        return []

    with open(RESULTS_CSV) as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    # Sort by percentile (desc), then by gap score (desc)
    rows.sort(key=lambda r: (-float(r["pctl"]), -float(r["gap"])))

    families = []
    for r in rows[:n]:
        fam_id = r["family"]
        fam_dir = FAMILIES_DIR / fam_id
        if fam_dir.exists():
            families.append(fam_id)
        else:
            log(f"WARNING: family dir not found for {fam_id}")

    return families


def run_marginals_conversion(family_id, use_true_marginals=False):
    """Convert marginals to Nexus format. Returns True on success."""
    fam_dir = FAMILIES_DIR / family_id

    cmd = [
        sys.executable,
        str(SCRIPTS_DIR / "marginals_to_revbayes.py"),
        str(fam_dir),
    ]
    if use_true_marginals:
        cmd.append("--use-true-marginals")

    log(f"  Converting marginals for {family_id}...")
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)

    if result.returncode != 0:
        log(f"  ERROR converting {family_id}: {result.stderr}")
        return False

    # Verify output exists
    nexus_path = fam_dir / "revbayes" / f"{family_id}_marginals.nex"
    if not nexus_path.exists():
        log(f"  ERROR: Nexus file not created: {nexus_path}")
        return False

    log(f"  Nexus file created: {nexus_path}")
    return True


def find_revbayes():
    """Find the RevBayes executable."""
    # Check common locations
    for name in ["rb", "RevBayes", "revbayes"]:
        path = shutil.which(name)
        if path:
            return path

    # Check conda environments
    conda_prefix = os.environ.get("CONDA_PREFIX", "")
    if conda_prefix:
        rb_path = Path(conda_prefix) / "bin" / "rb"
        if rb_path.exists():
            return str(rb_path)

    # Check known conda env locations for revbayes_env
    import glob
    for pattern in [
        os.path.expanduser("~/.pyenv/versions/*/envs/revbayes_env/bin/rb"),
        os.path.expanduser("~/miniforge3/envs/revbayes_env/bin/rb"),
        os.path.expanduser("~/miniconda3/envs/revbayes_env/bin/rb"),
        os.path.expanduser("~/anaconda3/envs/revbayes_env/bin/rb"),
    ]:
        matches = glob.glob(pattern)
        if matches:
            return matches[0]

    return None


def run_revbayes(family_id, model, rb_exe, timeout_s=3600):
    """Run RevBayes for one family+model. Returns (success, runtime_s)."""
    fam_dir = FAMILIES_DIR / family_id
    rev_dir = fam_dir / "revbayes"
    nexus_path = rev_dir / f"{family_id}_marginals.nex"
    tree_path = rev_dir / f"{family_id}_tree.nwk"
    output_dir = rev_dir

    rev_script = REV_SCRIPTS.get(model)
    if not rev_script or not rev_script.exists():
        log(f"  ERROR: Rev script not found for model {model}")
        return False, 0.0

    # Build RevBayes command with variable assignments
    # RevBayes reads variables set before the source command
    rb_commands = f"""
nexus_file <- "{nexus_path}"
tree_file <- "{tree_path}"
output_dir <- "{output_dir}"
family_id <- "{family_id}"
source("{rev_script}")
"""
    log(f"  Running RevBayes {model} for {family_id}...")
    t0 = time.time()

    try:
        result = subprocess.run(
            [rb_exe],
            input=rb_commands,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            cwd=str(REPO_ROOT),
        )
        runtime = time.time() - t0

        if result.returncode != 0:
            log(f"  RevBayes {model} failed (exit {result.returncode})")
            log(f"  STDERR: {result.stderr[:500]}")
            log(f"  STDOUT (last 500): {result.stdout[-500:]}")
            return False, runtime

        log(f"  RevBayes {model} completed in {runtime:.1f}s")
        return True, runtime

    except subprocess.TimeoutExpired:
        runtime = time.time() - t0
        log(f"  RevBayes {model} TIMED OUT after {runtime:.1f}s")
        return False, runtime


def compute_nrf(tree1_nwk, tree2_nwk):
    """Compute normalized Robinson-Foulds distance."""
    try:
        from ete3 import Tree

        t1 = Tree(tree1_nwk)
        t2 = Tree(tree2_nwk)
        rf, max_rf, _, _, _, _, _ = t1.robinson_foulds(t2, unrooted_trees=True)
        if max_rf == 0:
            return 0.0
        return rf / max_rf
    except Exception:
        pass

    try:
        import dendropy

        tns = dendropy.TaxonNamespace()
        t1 = dendropy.Tree.get(data=tree1_nwk, schema="newick", taxon_namespace=tns)
        t2 = dendropy.Tree.get(data=tree2_nwk, schema="newick", taxon_namespace=tns)
        rf = dendropy.calculate.treecompare.symmetric_difference(t1, t2)
        n = len(tns)
        max_rf = 2 * (n - 3)
        if max_rf == 0:
            return 0.0
        return rf / max_rf
    except Exception:
        return float("nan")


def parse_results(family_id, model):
    """Parse RevBayes output and compute metrics."""
    # Import the parser
    sys.path.insert(0, str(REVBAYES_DIR))
    from parse_revbayes_output import analyze_output, parse_newick_from_nexus

    fam_dir = FAMILIES_DIR / family_id
    rev_dir = fam_dir / "revbayes"

    # Get reference tree
    ref_tree_path = fam_dir / "iqtree.treefile"
    if not ref_tree_path.exists():
        ref_tree_path = fam_dir / "ref_tree.nwk"
    ref_nwk = ref_tree_path.read_text().strip() if ref_tree_path.exists() else None

    results = analyze_output(rev_dir, family_id, model, ref_nwk)
    return results


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--families",
        nargs="+",
        default=None,
        help="Family IDs to benchmark (default: top N from ou_20d_results.csv)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["mvBM", "mvBM_gamma", "mvOU"],
        choices=["mvBM", "mvBM_gamma", "mvOU"],
        help="Models to run (default: all three)",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=3,
        help="Number of top families to use if --families not given (default: 3)",
    )
    parser.add_argument(
        "--use-true-marginals",
        action="store_true",
        help="Use true_marginals.npz where available",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=3600,
        help="Timeout per RevBayes run in seconds (default: 3600)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "data" / "ensembl_compara" / "revbayes_benchmark.csv",
        help="Output CSV path",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only convert marginals, don't run RevBayes",
    )
    parser.add_argument(
        "--skip-conversion",
        action="store_true",
        help="Skip marginals-to-Nexus conversion (assume already done)",
    )
    args = parser.parse_args()

    # ---- Determine families ----
    if args.families:
        families = args.families
    else:
        families = get_top_families(args.top_n)
        if not families:
            log("ERROR: No families found. Specify --families or ensure ou_20d_results.csv exists.")
            return 1

    log(f"Benchmark families ({len(families)}): {families}")
    log(f"Models: {args.models}")

    # ---- Check RevBayes ----
    rb_exe = find_revbayes()
    if rb_exe:
        log(f"RevBayes found: {rb_exe}")
    else:
        log("WARNING: RevBayes (rb) not found on PATH.")
        log("  Install with: conda install -c bioconda revbayes")
        log("  Or:          brew install revbayes")
        if not args.dry_run:
            log("  Proceeding in dry-run mode (conversion only).")
            args.dry_run = True

    # ---- Run pipeline ----
    all_results = []

    for fi, family_id in enumerate(families):
        log(f"\n{'='*60}")
        log(f"Family {fi+1}/{len(families)}: {family_id}")
        log(f"{'='*60}")

        fam_dir = FAMILIES_DIR / family_id
        if not fam_dir.exists():
            log(f"  SKIP: directory not found: {fam_dir}")
            continue

        # Step 1: Convert marginals to Nexus
        if not args.skip_conversion:
            ok = run_marginals_conversion(family_id, args.use_true_marginals)
            if not ok:
                log(f"  SKIP: conversion failed for {family_id}")
                continue
        else:
            nexus_path = fam_dir / "revbayes" / f"{family_id}_marginals.nex"
            if not nexus_path.exists():
                log(f"  SKIP: Nexus file not found (and --skip-conversion set)")
                continue

        if args.dry_run:
            log(f"  DRY RUN: skipping RevBayes execution for {family_id}")
            continue

        # Step 2: Run each model
        for model in args.models:
            log(f"\n  --- Model: {model} ---")

            success, runtime = run_revbayes(family_id, model, rb_exe, args.timeout)

            if success:
                # Step 3: Parse results
                try:
                    results = parse_results(family_id, model)
                    results["runtime_s"] = round(runtime, 1)
                    results["success"] = True
                except Exception as e:
                    log(f"  ERROR parsing results: {e}")
                    results = {
                        "family_id": family_id,
                        "model": model,
                        "runtime_s": round(runtime, 1),
                        "success": False,
                        "warnings": f"Parse error: {e}",
                    }
            else:
                results = {
                    "family_id": family_id,
                    "model": model,
                    "runtime_s": round(runtime, 1),
                    "success": False,
                    "warnings": "RevBayes run failed",
                }

            all_results.append(results)

            # Print summary
            log(f"  Results for {family_id}/{model}:")
            for k, v in results.items():
                if k in ("map_tree", "mcc_tree"):
                    continue
                log(f"    {k}: {v}")

    # ---- Write summary CSV ----
    if all_results:
        # Determine all columns
        all_keys = set()
        for r in all_results:
            all_keys.update(r.keys())
        # Remove tree strings from CSV
        all_keys.discard("map_tree")
        all_keys.discard("mcc_tree")

        # Order columns
        priority = [
            "family_id", "model", "success", "runtime_s",
            "nrf_map", "nrf_mcc",
            "ess_likelihood", "ess_posterior", "ess_sigma",
            "ess_alpha", "ess_alpha_gamma", "ess_theta",
            "mean_sigma", "mean_alpha", "mean_theta",
            "n_samples", "n_trees", "warnings",
        ]
        columns = [c for c in priority if c in all_keys]
        columns += sorted(all_keys - set(columns))

        log(f"\nWriting results to {args.output}")
        with open(args.output, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            for r in all_results:
                writer.writerow(r)

        log(f"\nBenchmark complete. {len(all_results)} runs recorded.")
    elif not args.dry_run:
        log("\nNo results to write.")
    else:
        log(f"\nDry run complete. Converted {len(families)} families.")

    # ---- Print summary table ----
    if all_results:
        log(f"\n{'='*80}")
        log("SUMMARY")
        log(f"{'='*80}")
        log(f"{'Family':<12} {'Model':<14} {'nRF_MAP':>8} {'nRF_MCC':>8} "
            f"{'ESS_lik':>8} {'ESS_sig':>8} {'Time(s)':>8}")
        log("-" * 80)
        for r in all_results:
            nrf_map = r.get("nrf_map", "N/A")
            nrf_mcc = r.get("nrf_mcc", "N/A")
            ess_lik = r.get("ess_likelihood", "N/A")
            ess_sig = r.get("ess_sigma", "N/A")
            if isinstance(nrf_map, float):
                nrf_map = f"{nrf_map:.4f}"
            if isinstance(nrf_mcc, float):
                nrf_mcc = f"{nrf_mcc:.4f}"
            if isinstance(ess_lik, float):
                ess_lik = f"{ess_lik:.1f}"
            if isinstance(ess_sig, float):
                ess_sig = f"{ess_sig:.1f}"

            log(f"{r['family_id']:<12} {r['model']:<14} {nrf_map:>8} {nrf_mcc:>8} "
                f"{ess_lik:>8} {ess_sig:>8} {r.get('runtime_s', 'N/A'):>8}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
