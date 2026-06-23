#!/usr/bin/env python3
"""Information geometry analysis: per-dimension OU fits on reference trees.

For each family:
  1. Load 20D marginal profiles at aligned positions
  2. Fit univariate OU process on each of the 20 AA dimensions independently
  3. Compute Fisher information for the drift parameter (α) per dimension
  4. Identify high-drift (phylogenetic) vs high-constraint (functional) dimensions

The output is a (n_families, 20) matrix of α values and Fisher information,
plus cross-family consistency analysis.

Usage:
    PYTHONPATH=src python scripts/info_geometry_ou_analysis.py
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0, "src")

T0 = time.time()
def log(msg): print(f"[{time.time()-T0:5.1f}s] {msg}", flush=True)

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
VALID_AA = set(AA_ORDER)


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


def build_gap_map(raw_seq, aligned_seq):
    raw_to_clean = {}
    clean_idx = 0
    for i, c in enumerate(raw_seq):
        if c in VALID_AA:
            raw_to_clean[i] = clean_idx
            clean_idx += 1
    aln_to_clean = []
    raw_idx = 0
    for c in aligned_seq:
        if c == '-' or c == '.':
            aln_to_clean.append(None)
        else:
            aln_to_clean.append(raw_to_clean.get(raw_idx))
            raw_idx += 1
    return aln_to_clean


def parse_newick_to_tree(newick_str):
    """Parse newick into parent array, branch lengths, leaf names, and topology."""
    from ete3 import Tree as EteTree
    nwk = newick_str.strip()
    if not nwk.endswith(";"):
        nwk += ";"
    return EteTree(nwk, format=1)


def ou_log_likelihood_1d(alpha, sigma2, tree, tip_values, tip_names):
    """Compute OU log-likelihood for one dimension on a known tree.

    Uses Felsenstein pruning (canonical Gaussian message passing).
    Model: x_child | x_parent ~ N(exp(-α*t) * x_parent, (1 - exp(-2α*t)) * σ²/2α)
    Stationary distribution: N(0, σ²/2α)
    """
    if alpha <= 0 or sigma2 <= 0:
        return -np.inf

    # Build node arrays from ete3 tree
    nodes = []
    for node in tree.traverse("postorder"):
        node._idx = len(nodes)
        nodes.append(node)

    n_nodes = len(nodes)
    name_to_tip_idx = {name: i for i, name in enumerate(tip_names)}

    # Canonical Gaussian sufficient statistics
    J = np.zeros(n_nodes)
    h = np.zeros(n_nodes)
    c = np.zeros(n_nodes)

    # Initialize leaves
    stat_var = sigma2 / (2.0 * alpha)  # stationary variance
    obs_var = 0.01 * stat_var  # small observation noise

    for node in nodes:
        if node.is_leaf():
            idx = node._idx
            if node.name in name_to_tip_idx:
                tip_idx = name_to_tip_idx[node.name]
                y = tip_values[tip_idx]
                J[idx] = 1.0 / obs_var
                h[idx] = y / obs_var
                c[idx] = -0.5 * (y * y / obs_var + np.log(2 * np.pi * obs_var))

    # Postorder traversal
    for node in nodes:
        if node.is_root():
            continue
        idx = node._idx
        parent = node.up
        pidx = parent._idx
        t = max(node.dist, 1e-10)

        a = np.exp(-alpha * t)
        q = stat_var * (1.0 - a * a)
        if q <= 0:
            q = 1e-15

        Jc, hc, cc = J[idx], h[idx], c[idx]
        denom = 1.0 + q * Jc
        if denom <= 0:
            denom = 1e-15

        Jmsg = a * a * Jc / denom
        hmsg = a * hc / denom
        cmsg = cc - 0.5 * np.log(denom) + 0.5 * hc * hc * q / denom

        J[pidx] += Jmsg
        h[pidx] += hmsg
        c[pidx] += cmsg

    # Root integration with stationary prior N(0, stat_var)
    root_idx = tree._idx
    Jr, hr, cr = J[root_idx], h[root_idx], c[root_idx]
    prior_J = 1.0 / stat_var
    total_J = Jr + prior_J
    if total_J <= 0:
        return -np.inf

    ll = cr - 0.5 * np.log(total_J / prior_J) + 0.5 * hr * hr / total_J

    return float(ll)


def fit_ou_1d(tree, tip_values, tip_names):
    """Fit OU process to one dimension. Returns (alpha, sigma2, ll, fisher_info)."""
    # Fix sigma2 = variance of tip values, optimize alpha
    tip_var = np.var(tip_values)
    if tip_var < 1e-15:
        return 0.0, 0.0, 0.0, 0.0

    sigma2 = tip_var * 2.0  # rough initial scale

    def neg_ll(log_alpha):
        alpha = np.exp(log_alpha)
        return -ou_log_likelihood_1d(alpha, sigma2, tree, tip_values, tip_names)

    # Grid search for initial point
    best_ll = -np.inf
    best_log_alpha = 0.0
    for la in np.linspace(-4, 4, 20):
        ll = -neg_ll(la)
        if ll > best_ll:
            best_ll = ll
            best_log_alpha = la

    # Refine
    try:
        result = minimize_scalar(neg_ll, bounds=(best_log_alpha - 2, best_log_alpha + 2),
                                 method='bounded')
        opt_alpha = np.exp(result.x)
        opt_ll = -result.fun
    except Exception:
        opt_alpha = np.exp(best_log_alpha)
        opt_ll = best_ll

    # Fisher information: numerical second derivative of LL w.r.t. log(alpha)
    eps = 0.01
    ll_plus = ou_log_likelihood_1d(opt_alpha * np.exp(eps), sigma2, tree, tip_values, tip_names)
    ll_minus = ou_log_likelihood_1d(opt_alpha * np.exp(-eps), sigma2, tree, tip_values, tip_names)
    ll_center = ou_log_likelihood_1d(opt_alpha, sigma2, tree, tip_values, tip_names)
    fisher = -(ll_plus - 2 * ll_center + ll_minus) / (eps * eps)
    fisher = max(0.0, fisher)

    return opt_alpha, sigma2, opt_ll, fisher


def get_aligned_marginals(fam_dir):
    """Get per-taxon, per-column marginal profiles aligned to the tree.

    Returns (values, mask, taxa_names) where:
      values: (n_taxa, n_cols, 20) — marginal probs at aligned positions
      mask: (n_taxa, n_cols) — True where observed
      taxa_names: list of taxon names matching tree tips
    """
    marg_data = np.load(fam_dir / "marginals.npz", allow_pickle=True)
    marginals_list = list(marg_data["marginals"])

    raw_records = parse_fasta(str(fam_dir / "seqs.faa"))
    aln_records = parse_fasta(str(fam_dir / "mafft_aligned.faa"))
    raw_name_to_idx = {r[0]: i for i, r in enumerate(raw_records)}

    aln_len = len(aln_records[0][1])
    n_taxa = len(aln_records)

    gap_maps = {}
    for aln_name, aln_seq in aln_records:
        raw_idx = raw_name_to_idx[aln_name]
        gap_maps[aln_name] = build_gap_map(raw_records[raw_idx][1], aln_seq)

    taxa_names = [r[0] for r in aln_records]

    # Build aligned values
    values = np.zeros((n_taxa, aln_len, 20))
    mask = np.zeros((n_taxa, aln_len), dtype=bool)

    for ti, (aln_name, _) in enumerate(aln_records):
        raw_idx = raw_name_to_idx[aln_name]
        marg = marginals_list[raw_idx]
        gmap = gap_maps[aln_name]
        for col in range(aln_len):
            clean_pos = gmap[col]
            if clean_pos is not None and clean_pos < marg.shape[0]:
                values[ti, col] = np.exp(marg[clean_pos])  # log-prob -> prob
                mask[ti, col] = True

    # Filter to columns with >= 80% occupancy
    occupancy = mask.sum(axis=0) / n_taxa
    kept = occupancy >= 0.8
    values = values[:, kept, :]
    mask = mask[:, kept]

    return values, mask, taxa_names


def main():
    families_dir = Path("data/ensembl_compara/families")

    # Find families with marginals + reference tree
    ready = []
    for d in sorted(families_dir.iterdir()):
        if not d.is_dir():
            continue
        if not all((d / f).exists() for f in ["marginals.npz", "mafft_aligned.faa", "iqtree.treefile", "seqs.faa"]):
            continue
        meta_path = d / "metadata.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            n = meta.get("n_seqs", 0)
        else:
            n = 0
        ready.append((d.name, n, d))

    log(f"Running info geometry OU analysis on {len(ready)} families")

    all_alphas = []  # (n_families, 20)
    all_fishers = []
    family_ids = []

    for fi, (fam_id, n_taxa, fam_dir) in enumerate(ready):
        # Load tree
        tree_nwk = (fam_dir / "iqtree.treefile").read_text().strip()
        tree = parse_newick_to_tree(tree_nwk)

        # Load aligned marginals
        values, mask, taxa_names = get_aligned_marginals(fam_dir)
        n_cols = values.shape[1]

        if n_cols < 10:
            log(f"[{fi+1}/{len(ready)}] {fam_id} — too few columns ({n_cols}), skip")
            continue

        # For each AA dimension, collect mean value per taxon across columns
        # This gives a single value per taxon per dimension
        # (average marginal probability of AA_i across all aligned positions)
        dim_alphas = np.zeros(20)
        dim_fishers = np.zeros(20)

        tip_names = [l.name for l in tree.get_leaves()]

        for dim in range(20):
            # Per-taxon mean of this AA's probability across all columns
            col_vals = values[:, :, dim]  # (n_taxa, n_cols)
            col_mask = mask  # (n_taxa, n_cols)

            # Mean per taxon (only observed positions)
            taxon_means = np.zeros(len(taxa_names))
            for ti in range(len(taxa_names)):
                obs = col_vals[ti, col_mask[ti]]
                if len(obs) > 0:
                    taxon_means[ti] = obs.mean()

            # Map to tree tip order
            name_to_idx = {name: i for i, name in enumerate(taxa_names)}
            tip_vals = np.array([taxon_means[name_to_idx[tn]] for tn in tip_names
                                 if tn in name_to_idx])
            tip_ns = [tn for tn in tip_names if tn in name_to_idx]

            if len(tip_vals) < 4:
                continue

            # Center and scale
            tip_vals = (tip_vals - tip_vals.mean()) / max(tip_vals.std(), 1e-10)

            alpha, sigma2, ll, fisher = fit_ou_1d(tree, tip_vals, tip_ns)
            dim_alphas[dim] = alpha
            dim_fishers[dim] = fisher

        all_alphas.append(dim_alphas)
        all_fishers.append(dim_fishers)
        family_ids.append(fam_id)

        if (fi + 1) % 20 == 0 or fi == len(ready) - 1:
            log(f"[{fi+1}/{len(ready)}] {fam_id} done")

    all_alphas = np.array(all_alphas)  # (n_families, 20)
    all_fishers = np.array(all_fishers)

    log(f"\nAnalysis complete: {len(family_ids)} families × 20 AA dimensions")

    # ── Cross-family consistency ──
    log(f"\n{'='*70}")
    log("CROSS-FAMILY DIMENSION ANALYSIS")
    log(f"{'='*70}")
    log(f"{'AA':>3} {'Mean α':>8} {'Std α':>8} {'Med α':>8} {'Mean Fisher':>12} {'Signal':>8}")
    log("-" * 60)

    mean_alphas = all_alphas.mean(axis=0)
    std_alphas = all_alphas.std(axis=0)
    med_alphas = np.median(all_alphas, axis=0)
    mean_fishers = all_fishers.mean(axis=0)

    # Sort by alpha (low alpha = high drift = more phylogenetic signal)
    order = np.argsort(mean_alphas)
    for idx in order:
        aa = AA_ORDER[idx]
        signal = "PHYLO" if mean_alphas[idx] < np.median(mean_alphas) else "CONSTR"
        log(f"{aa:>3} {mean_alphas[idx]:>8.3f} {std_alphas[idx]:>8.3f} {med_alphas[idx]:>8.3f} "
            f"{mean_fishers[idx]:>12.1f} {signal:>8}")

    # Consistency: coefficient of variation across families
    cv = std_alphas / (mean_alphas + 1e-10)
    log(f"\nDimension consistency (low CV = consistent across families):")
    order_cv = np.argsort(cv)
    for idx in order_cv[:5]:
        log(f"  Most consistent: {AA_ORDER[idx]} (CV={cv[idx]:.2f}, α={mean_alphas[idx]:.3f})")
    for idx in order_cv[-5:]:
        log(f"  Most variable:   {AA_ORDER[idx]} (CV={cv[idx]:.2f}, α={mean_alphas[idx]:.3f})")

    # ── Save results ──
    out_path = Path("data/ensembl_compara/info_geometry_ou.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        header = ["family"] + [f"alpha_{aa}" for aa in AA_ORDER] + [f"fisher_{aa}" for aa in AA_ORDER]
        writer.writerow(header)
        for i, fam_id in enumerate(family_ids):
            row = [fam_id] + list(all_alphas[i]) + list(all_fishers[i])
            writer.writerow(row)
    log(f"\nPer-family results: {out_path}")

    # Summary matrix
    summary_path = Path("data/ensembl_compara/info_geometry_summary.csv")
    with open(summary_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["aa", "mean_alpha", "std_alpha", "median_alpha", "mean_fisher", "cv"])
        for i in range(20):
            writer.writerow([AA_ORDER[i], mean_alphas[i], std_alphas[i], med_alphas[i],
                             mean_fishers[i], cv[i]])
    log(f"Summary: {summary_path}")

    log(f"\nDone. Total time: {time.time()-T0:.0f}s")


if __name__ == "__main__":
    main()
