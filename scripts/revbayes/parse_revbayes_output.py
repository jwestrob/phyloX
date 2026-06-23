#!/usr/bin/env python3
"""Parse RevBayes MCMC output: tree traces, parameter logs, ESS, convergence.

Usage:
    python parse_revbayes_output.py <output_dir> <family_id> <model>

Where model is one of: mvBM, mvBM_gamma, mvOU
"""

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np


def parse_log_file(log_path):
    """Parse a RevBayes .log file into a dict of parameter traces.

    Returns dict: param_name -> np.array of sampled values.
    """
    if not log_path.exists():
        print(f"WARNING: log file not found: {log_path}", flush=True)
        return {}

    with open(log_path) as f:
        lines = [l.strip() for l in f if l.strip() and not l.startswith("#")]

    if len(lines) < 2:
        print(f"WARNING: log file has < 2 lines: {log_path}", flush=True)
        return {}

    header = lines[0].split("\t")
    traces = {h: [] for h in header}

    for line in lines[1:]:
        vals = line.split("\t")
        if len(vals) != len(header):
            continue
        for h, v in zip(header, vals):
            try:
                traces[h].append(float(v))
            except ValueError:
                traces[h].append(np.nan)

    return {h: np.array(v) for h, v in traces.items()}


def compute_ess(trace, max_lag=None):
    """Compute effective sample size using batch means method.

    Uses the initial positive sequence estimator (Geyer 1992), which is
    more robust than simple autocorrelation-based ESS.
    """
    n = len(trace)
    if n < 10:
        return 0.0

    # Remove NaN
    trace = trace[~np.isnan(trace)]
    n = len(trace)
    if n < 10:
        return 0.0

    # Center
    mean = np.mean(trace)
    centered = trace - mean
    var = np.var(centered, ddof=1)

    if var < 1e-15:
        return float(n)

    # Compute autocorrelations
    if max_lag is None:
        max_lag = min(n // 2, 1000)

    # Fast autocorrelation via FFT
    padded = np.zeros(2 * n)
    padded[:n] = centered
    fft_x = np.fft.rfft(padded)
    acf_full = np.fft.irfft(fft_x * np.conj(fft_x))[:n]
    acf = acf_full / acf_full[0]  # normalize

    # Initial positive sequence estimator:
    # Sum consecutive pairs of autocorrelations, stop when pair sum goes negative
    tau = 1.0
    for k in range(1, max_lag - 1, 2):
        pair_sum = acf[k] + acf[k + 1]
        if pair_sum < 0:
            break
        tau += 2.0 * pair_sum

    ess = n / tau
    return max(1.0, ess)


def parse_newick_from_nexus(nexus_path):
    """Extract the first Newick tree string from a Nexus tree file.

    Handles RevBayes annotated trees like:
      tree TREE1 = [&U]((A:0.1,...):0.0);
    Strips [&...] annotations so downstream parsers get clean Newick.
    """
    if not nexus_path.exists():
        return None

    text = nexus_path.read_text()

    # Look for tree string in Nexus format
    # Pattern: tree <name> = [optional annotations] (newick);
    match = re.search(r"tree\s+\w+\s*=\s*(?:\[&[^\]]*\]\s*)?(\([^;]+;)", text, re.IGNORECASE)
    if match:
        nwk = match.group(1).strip()
        # Strip RevBayes annotations like [&index=1] [&posterior=0.9,brlen_95%...]
        nwk = re.sub(r"\[&[^\]]*\]", "", nwk)
        return nwk

    # Maybe it's just a plain Newick file
    for line in text.strip().split("\n"):
        line = line.strip()
        if line.startswith("(") and line.endswith(";"):
            return re.sub(r"\[&[^\]]*\]", "", line)

    return None


def parse_tree_trace(trees_path):
    """Parse a RevBayes .trees file and return list of Newick strings.

    Handles two formats:
    1. Nexus trees block: 'tree rep.1 = [&U]((A:0.1,...):0.0);'
    2. Tab-delimited trace: 'Iteration\\tPosterior\\t...\\tpsi' with tree in last column
    """
    if not trees_path.exists():
        print(f"WARNING: trees file not found: {trees_path}", flush=True)
        return []

    trees = []

    with open(trees_path) as f:
        first_line = f.readline().strip()

        # Check if it's a tab-delimited trace file (has a header with 'Iteration')
        if "\t" in first_line and "Iteration" in first_line:
            # Tab-delimited format: tree is typically in the last column
            # Header: Iteration\tPosterior\tLikelihood\tPrior\tpsi
            cols = first_line.split("\t")
            # Find the column that contains tree data (usually named 'psi')
            tree_col = None
            for i, c in enumerate(cols):
                if c.strip().lower() in ("psi", "phylogeny", "tree"):
                    tree_col = i
                    break
            if tree_col is None:
                tree_col = len(cols) - 1  # default to last column

            for line in f:
                parts = line.strip().split("\t")
                if len(parts) > tree_col:
                    nwk = parts[tree_col].strip()
                    # Strip annotations
                    nwk = re.sub(r"\[&[^\]]*\]", "", nwk)
                    if nwk.startswith("("):
                        if not nwk.endswith(";"):
                            nwk += ";"
                        trees.append(nwk)
        else:
            # Try Nexus trees block format
            f.seek(0)
            in_trees_block = False
            for line in f:
                line = line.strip()
                if line.lower().startswith("begin trees"):
                    in_trees_block = True
                    continue
                if in_trees_block and line.lower() == "end;":
                    in_trees_block = False
                    continue
                if in_trees_block and "=" in line:
                    newick = line.split("=", 1)[1].strip()
                    newick = re.sub(r"^\s*\[&[^\]]*\]\s*", "", newick)
                    if newick.endswith(";"):
                        newick = newick[:-1].strip()
                    newick = re.sub(r"\[&[^\]]*\]", "", newick)
                    if newick.startswith("("):
                        trees.append(newick + ";")

    # If nothing found, try plain Newick per line
    if not trees:
        with open(trees_path) as f:
            for line in f:
                line = line.strip()
                if line.startswith("(") and ";" in line:
                    nwk = re.sub(r"\[&[^\]]*\]", "", line)
                    trees.append(nwk)

    return trees


def compute_nrf(tree1_nwk, tree2_nwk):
    """Compute normalized Robinson-Foulds distance between two Newick trees.

    Uses ete3 if available, otherwise dendropy.
    Returns float in [0, 1] where 0 = identical topology, 1 = maximally different.
    """
    try:
        from ete3 import Tree

        t1 = Tree(tree1_nwk)
        t2 = Tree(tree2_nwk)
        rf, max_rf, _, _, _, _, _ = t1.robinson_foulds(t2, unrooted_trees=True)
        if max_rf == 0:
            return 0.0
        return rf / max_rf
    except ImportError:
        pass

    try:
        import dendropy

        tns = dendropy.TaxonNamespace()
        t1 = dendropy.Tree.get(data=tree1_nwk, schema="newick", taxon_namespace=tns)
        t2 = dendropy.Tree.get(data=tree2_nwk, schema="newick", taxon_namespace=tns)
        rf = dendropy.calculate.treecompare.symmetric_difference(t1, t2)
        # Max RF for unrooted binary trees = 2*(n-3) where n = number of taxa
        n = len(tns)
        max_rf = 2 * (n - 3)
        if max_rf == 0:
            return 0.0
        return rf / max_rf
    except ImportError:
        print("WARNING: neither ete3 nor dendropy available for RF computation",
              flush=True)
        return np.nan


def analyze_output(output_dir, family_id, model, ref_tree_nwk=None):
    """Full analysis of a RevBayes run.

    Returns a dict with:
      - ess_* for each parameter
      - nrf_map, nrf_mcc vs reference tree
      - n_trees in trace
      - convergence warnings
    """
    output_dir = Path(output_dir)
    results = {"family_id": family_id, "model": model}

    # --- Parse parameter log ---
    log_path = output_dir / f"{family_id}_{model}.log"
    traces = parse_log_file(log_path)

    if traces:
        results["n_samples"] = len(next(iter(traces.values())))
        # Compute ESS for key parameters
        for param in ["Posterior", "Likelihood", "Prior", "sigma", "alpha",
                       "alpha_gamma", "theta", "root_state"]:
            if param in traces:
                ess = compute_ess(traces[param])
                results[f"ess_{param.lower()}"] = round(ess, 1)
                results[f"mean_{param.lower()}"] = round(float(np.mean(traces[param])), 6)

        # Check for low ESS warnings
        warnings = []
        for key, val in results.items():
            if key.startswith("ess_") and isinstance(val, (int, float)) and val < 200:
                warnings.append(f"Low ESS: {key}={val}")
        results["warnings"] = "; ".join(warnings) if warnings else ""
    else:
        results["n_samples"] = 0
        results["warnings"] = "No log file or empty log"

    # --- Parse summary trees ---
    map_path = output_dir / f"{family_id}_{model}_MAP.tre"
    mcc_path = output_dir / f"{family_id}_{model}_MCC.tre"

    map_nwk = parse_newick_from_nexus(map_path)
    mcc_nwk = parse_newick_from_nexus(mcc_path)

    results["map_tree"] = map_nwk or ""
    results["mcc_tree"] = mcc_nwk or ""

    # --- RF distances to reference ---
    if ref_tree_nwk:
        if map_nwk:
            results["nrf_map"] = round(compute_nrf(map_nwk, ref_tree_nwk), 4)
        else:
            results["nrf_map"] = np.nan
        if mcc_nwk:
            results["nrf_mcc"] = round(compute_nrf(mcc_nwk, ref_tree_nwk), 4)
        else:
            results["nrf_mcc"] = np.nan

    # --- Tree trace stats ---
    trees_path = output_dir / f"{family_id}_{model}.trees"
    tree_trace = parse_tree_trace(trees_path)
    results["n_trees"] = len(tree_trace)

    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output_dir", type=Path, help="RevBayes output directory")
    parser.add_argument("family_id", help="Family identifier")
    parser.add_argument("model", choices=["mvBM", "mvBM_gamma", "mvOU"],
                        help="Model name")
    parser.add_argument("--ref-tree", type=Path, default=None,
                        help="Reference tree (Newick) for RF comparison")
    parser.add_argument("--json", action="store_true",
                        help="Output results as JSON")
    args = parser.parse_args()

    ref_nwk = None
    if args.ref_tree and args.ref_tree.exists():
        ref_nwk = args.ref_tree.read_text().strip()

    results = analyze_output(args.output_dir, args.family_id, args.model, ref_nwk)

    if args.json:
        import json
        # Remove non-serializable items
        clean = {k: v for k, v in results.items()
                 if not isinstance(v, (np.floating, np.integer))}
        clean.update({k: float(v) for k, v in results.items()
                      if isinstance(v, (np.floating, np.integer))})
        print(json.dumps(clean, indent=2), flush=True)
    else:
        print(f"\n{'='*60}", flush=True)
        print(f"RevBayes Output Analysis: {args.family_id} / {args.model}", flush=True)
        print(f"{'='*60}", flush=True)
        for k, v in results.items():
            if k in ("map_tree", "mcc_tree"):
                # Truncate long tree strings
                v_str = str(v)[:80] + "..." if len(str(v)) > 80 else str(v)
                print(f"  {k:25s}: {v_str}", flush=True)
            else:
                print(f"  {k:25s}: {v}", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
