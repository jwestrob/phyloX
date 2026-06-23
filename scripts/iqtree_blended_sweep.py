#!/usr/bin/env python3
"""Sweep blended ESM-2 + column frequency profiles through IQ-TREE.

freq_blended = alpha * freq_esm2 + (1 - alpha) * freq_column

alpha=1.0 → pure ESM-2 (already shown to make trees worse)
alpha=0.0 → pure column frequencies (≈ IQ-TREE with +F)

Usage:
    PYTHONPATH=src python scripts/iqtree_blended_sweep.py [--families F1 F2 ...] [--top-n 7]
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

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
VALID_AA = set(AA_ORDER)
IQTREE_ORDER = "ARNDCQEGHILKMFPSTWYV"
REORDER = [AA_ORDER.index(aa) for aa in IQTREE_ORDER]


def find_iqtree():
    for pattern in [
        os.path.expanduser("~/.pyenv/versions/*/envs/iqtree_env/bin/iqtree3"),
        os.path.expanduser("~/.pyenv/versions/*/envs/iqtree_env/bin/iqtree2"),
        os.path.expanduser("~/.pyenv/versions/*/envs/*/bin/iqtree3"),
    ]:
        matches = sorted(glob.glob(pattern))
        for m in matches:
            if "shims" not in m and os.access(m, os.X_OK):
                return m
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
    from ete3 import Tree
    t1 = Tree(Path(tree1_path).read_text().strip())
    t2 = Tree(Path(tree2_path).read_text().strip())
    rf, max_rf, _, _, _, _, _ = t1.robinson_foulds(t2, unrooted_trees=True)
    return rf / max_rf if max_rf > 0 else 0.0


def parse_ll_from_iqtree(iqtree_path):
    if not Path(iqtree_path).exists():
        return float("nan"), float("nan")
    text = Path(iqtree_path).read_text()
    ll = re.search(r"Log-likelihood of the tree: ([-\d.]+)", text)
    bic = re.search(r"Bayesian information criterion.*?: ([\d.]+)", text)
    return (float(ll.group(1)) if ll else float("nan"),
            float(bic.group(1)) if bic else float("nan"))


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


def compute_column_frequencies(aln_records):
    """Compute empirical AA frequencies per alignment column.

    Returns (n_cols, 20) array in AA_ORDER, with pseudocount.
    """
    aln_len = len(aln_records[0][1])
    aa_to_idx = {aa: i for i, aa in enumerate(AA_ORDER)}

    counts = np.zeros((aln_len, 20), dtype=np.float64)
    for _, seq in aln_records:
        for col, ch in enumerate(seq):
            ch_upper = ch.upper()
            if ch_upper in aa_to_idx:
                counts[col, aa_to_idx[ch_upper]] += 1

    # Add pseudocount and normalize
    counts += 1e-3  # small pseudocount
    freqs = counts / counts.sum(axis=1, keepdims=True)
    return freqs


def compute_esm2_column_profiles(fam_dir):
    """Compute per-column ESM-2 profiles (averaged across taxa).

    Returns (n_cols, 20) array in AA_ORDER.
    """
    marg_data = np.load(fam_dir / "marginals.npz", allow_pickle=True)
    marginals_list = list(marg_data["marginals"])

    raw_records = parse_fasta(str(fam_dir / "seqs.faa"))
    aln_records = parse_fasta(str(fam_dir / "mafft_aligned.faa"))
    raw_name_to_idx = {r[0]: i for i, r in enumerate(raw_records)}

    aln_len = len(aln_records[0][1])

    # Build gap maps
    gap_maps = {}
    for aln_name, aln_seq in aln_records:
        raw_idx = raw_name_to_idx[aln_name]
        gap_maps[aln_name] = build_gap_map(raw_records[raw_idx][1], aln_seq)

    # Compute average ESM-2 profile per column
    esm2_profiles = np.zeros((aln_len, 20), dtype=np.float64)
    esm2_counts = np.zeros(aln_len, dtype=np.float64)

    for aln_name, _ in aln_records:
        raw_idx = raw_name_to_idx[aln_name]
        marg = marginals_list[raw_idx]
        gmap = gap_maps[aln_name]
        for col in range(aln_len):
            clean_pos = gmap[col]
            if clean_pos is not None and clean_pos < marg.shape[0]:
                esm2_profiles[col] += np.exp(marg[clean_pos])  # log-prob → prob
                esm2_counts[col] += 1

    # Normalize (handle all-gap columns)
    for col in range(aln_len):
        if esm2_counts[col] > 0:
            esm2_profiles[col] /= esm2_counts[col]
        else:
            esm2_profiles[col] = 1.0 / 20.0

    return esm2_profiles


def write_blended_sitefreq(col_freqs, esm2_freqs, alpha, output_path, pseudocount=1e-6):
    """Write blended .sitefreq file.

    freq = alpha * esm2 + (1-alpha) * column_counts
    """
    n_cols = col_freqs.shape[0]
    blended = alpha * esm2_freqs + (1.0 - alpha) * col_freqs

    with open(output_path, "w") as f:
        for col in range(n_cols):
            freq = blended[col]
            # Reorder to IQ-TREE order
            freq_iq = freq[REORDER]
            freq_iq = freq_iq + pseudocount
            freq_iq = freq_iq / freq_iq.sum()
            freq_str = " ".join(f"{x:.6f}" for x in freq_iq)
            f.write(f"{col + 1} {freq_str}\n")


def run_iqtree(iqtree_exe, alignment, prefix, sitefreq, threads=4, seed=42):
    cmd = [
        iqtree_exe,
        "-s", str(alignment),
        "-m", "LG+G4",
        "-fs", str(sitefreq),
        "-B", "1000",
        "-T", str(threads),
        "--seed", str(seed),
        "--prefix", str(prefix),
        "--redo",
    ]
    t0 = time.time()
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        rt = time.time() - t0
        if result.returncode != 0:
            return False, rt
        return True, rt
    except subprocess.TimeoutExpired:
        return False, time.time() - t0


def get_top_families(n=7):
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
    parser.add_argument("--families", nargs="*")
    parser.add_argument("--top-n", type=int, default=7)
    parser.add_argument("--alphas", nargs="*", type=float,
                        default=[0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0])
    parser.add_argument("--output", type=str, default="data/ensembl_compara/iqtree_blend_sweep.csv")
    args = parser.parse_args()

    iqtree_exe = find_iqtree()
    if not iqtree_exe:
        log("ERROR: IQ-TREE not found")
        return 1
    log(f"IQ-TREE: {iqtree_exe}")

    families_dir = Path("data/ensembl_compara/families")
    family_ids = args.families or get_top_families(args.top_n)

    # Also get mean_id from ou_20d_results.csv
    id_map = {}
    csv_path = Path("data/ensembl_compara/ou_20d_results.csv")
    if csv_path.exists():
        with open(csv_path) as f:
            for r in csv.DictReader(f):
                id_map[r["family"]] = float(r["mean_id"])

    log(f"Families: {family_ids}")
    log(f"Alphas: {args.alphas}")

    all_results = []

    for fi, fam_id in enumerate(family_ids):
        fam_dir = families_dir / fam_id
        aln_path = fam_dir / "mafft_aligned.faa"
        ref_tree_path = fam_dir / "ref_tree.nwk"

        if not aln_path.exists() or not ref_tree_path.exists():
            log(f"[{fi+1}/{len(family_ids)}] {fam_id} — missing files, skip")
            continue

        log(f"\n[{fi+1}/{len(family_ids)}] {fam_id}")

        # Compute column frequencies and ESM-2 profiles
        aln_records = parse_fasta(str(aln_path))
        col_freqs = compute_column_frequencies(aln_records)
        esm2_freqs = compute_esm2_column_profiles(fam_dir)

        # Also get standard IQ-TREE nRF as baseline
        std_tree = fam_dir / "iqtree.treefile"
        std_ll, std_bic = parse_ll_from_iqtree(str(fam_dir / "iqtree.iqtree"))
        nrf_std = compute_nrf(std_tree, ref_tree_path) if std_tree.exists() else float("nan")
        log(f"  Standard LG+G4: nRF={nrf_std:.3f}, LL={std_ll:.1f}")

        all_results.append({
            "family": fam_id, "mean_id": id_map.get(fam_id, 0),
            "alpha": "std", "nrf_vs_ref": nrf_std,
            "loglik": std_ll, "bic": std_bic,
        })

        for alpha in args.alphas:
            # Write blended sitefreq
            sf_path = fam_dir / f"blend_a{alpha:.1f}.sitefreq"
            write_blended_sitefreq(col_freqs, esm2_freqs, alpha, sf_path)

            prefix = str(fam_dir / f"iqtree_blend_a{alpha:.1f}")
            ok, rt = run_iqtree(iqtree_exe, aln_path, prefix, sf_path)

            if ok:
                tree_path = prefix + ".treefile"
                nrf = compute_nrf(tree_path, ref_tree_path)
                ll, bic = parse_ll_from_iqtree(prefix + ".iqtree")
                log(f"  α={alpha:.1f}: nRF={nrf:.3f}, LL={ll:.1f}, BIC={bic:.1f} ({rt:.0f}s)")
            else:
                nrf = ll = bic = float("nan")
                log(f"  α={alpha:.1f}: FAILED ({rt:.0f}s)")

            all_results.append({
                "family": fam_id, "mean_id": id_map.get(fam_id, 0),
                "alpha": alpha, "nrf_vs_ref": nrf,
                "loglik": ll, "bic": bic,
            })

    # Write CSV
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["family", "mean_id", "alpha", "nrf_vs_ref", "loglik", "bic"])
        writer.writeheader()
        writer.writerows(all_results)
    log(f"\nResults written to {out_path}")

    # Summary table
    log(f"\n{'Family':<12} {'mean_id':>7} | {'std':>6} | " +
        " | ".join(f"α={a:.1f}" for a in args.alphas))
    log("-" * (30 + 9 * len(args.alphas)))
    for fam_id in family_ids:
        fam_results = {str(r["alpha"]): r["nrf_vs_ref"]
                       for r in all_results if r["family"] == fam_id}
        mid = id_map.get(fam_id, 0)
        std_val = fam_results.get("std", float("nan"))
        vals = [fam_results.get(str(a), float("nan")) for a in args.alphas]
        best = min([std_val] + [v for v in vals if not np.isnan(v)])
        row = f"{fam_id:<12} {mid:>7.2f} | {std_val:>5.3f}{'*' if std_val == best else ' '} | "
        row += " | ".join(f"{v:>5.3f}{'*' if v == best else ' '}" for v in vals)
        log(row)

    log("\n* = best nRF for that family")
    log(f"\nDone. Total time: {time.time()-T0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
