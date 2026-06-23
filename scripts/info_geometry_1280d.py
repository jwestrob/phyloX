#!/usr/bin/env python3
"""Information geometry: per-dimension OU on 1280D per-residue embeddings.

For each family:
  1. Forward pass ESM-2 to get (L, 1280) per-residue embeddings per taxon
  2. Map through MAFFT alignment to get positional correspondence
  3. At each aligned column, fit univariate OU on each of 1280 dimensions
  4. Save (n_columns, 1280) alpha matrix per family

Then aggregate across columns and families to find consistent phylogenetic
dimensions in embedding space.

Streams embeddings — never holds more than one family in memory.

Usage:
    PYTHONPATH=src python scripts/info_geometry_1280d.py
"""
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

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


def fit_ou_batch(col_vecs, patristic_dists):
    """Fit OU alpha for all 1280 dimensions at once using grid search.

    Args:
        col_vecs: (n_taxa, 1280) embedding vectors at one aligned column
        patristic_dists: (n_taxa, n_taxa) patristic distance matrix

    Returns:
        (1280,) array of best alpha per dimension
    """
    n_taxa, n_dims = col_vecs.shape

    # Center each dimension
    vecs = col_vecs - col_vecs.mean(axis=0, keepdims=True)

    # Grid of alpha values to evaluate
    log_alphas = np.linspace(-3, 5, 40)
    alphas = np.exp(log_alphas)

    best_alpha = np.ones(n_dims)
    best_ll = np.full(n_dims, -np.inf)

    for alpha in alphas:
        stat_var = 1.0 / (2.0 * alpha)
        cov = stat_var * np.exp(-alpha * patristic_dists)
        cov += np.eye(n_taxa) * 1e-6

        try:
            L = np.linalg.cholesky(cov)
            log_det = 2.0 * np.sum(np.log(np.diag(L)))

            # Solve L @ z = vecs for all dimensions at once: (n_taxa, n_dims)
            z = np.linalg.solve(L, vecs)
            # Quadratic form per dimension: sum of z^2 along taxa axis
            quad = np.sum(z * z, axis=0)  # (n_dims,)

            ll = -0.5 * (n_taxa * np.log(2 * np.pi) + log_det + quad)

            improved = ll > best_ll
            best_ll = np.where(improved, ll, best_ll)
            best_alpha = np.where(improved, alpha, best_alpha)
        except np.linalg.LinAlgError:
            continue

    return best_alpha


def get_patristic_distances(tree):
    """Compute all-pairs patristic distance matrix for tree tips."""
    leaves = tree.get_leaves()
    n = len(leaves)
    names = [l.name for l in leaves]
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = leaves[i].get_distance(leaves[j])
            D[i, j] = d
            D[j, i] = d
    return D, names


def main():
    import torch
    from ete3 import Tree as EteTree

    families_dir = Path("data/ensembl_compara/families")

    # Find families ready
    ready = []
    for d in sorted(families_dir.iterdir()):
        if not d.is_dir():
            continue
        if not all((d / f).exists() for f in ["seqs.faa", "mafft_aligned.faa", "iqtree.treefile"]):
            continue
        meta_path = d / "metadata.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            n = meta.get("n_seqs", 0)
        else:
            n = 0
        # Skip huge families to keep memory manageable
        if n > 100:
            continue
        ready.append((d.name, n, d))

    log(f"Info geometry 1280D analysis on {len(ready)} families")

    # Load ESM-2
    log("Loading ESM-2 650M...")
    model, alphabet = torch.hub.load("facebookresearch/esm:main", "esm2_t33_650M_UR50D")
    batch_converter = alphabet.get_batch_converter()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = model.eval().to(device)
    log(f"Model loaded on {device}")

    # Aggregate stats across all families
    # For each of 1280 dimensions: collect alpha values across all (family, column) pairs
    dim_alphas_all = [[] for _ in range(1280)]  # dim -> list of alpha values

    out_dir = Path("data/ensembl_compara/info_geometry_1280d")
    out_dir.mkdir(exist_ok=True)

    for fi, (fam_id, n_taxa, fam_dir) in enumerate(ready):
        cache_path = out_dir / f"{fam_id}_alphas.npz"
        if cache_path.exists():
            # Load cached
            cached = np.load(cache_path)
            alpha_matrix = cached["alphas"]  # (n_cols, 1280)
            for col in range(alpha_matrix.shape[0]):
                for dim in range(1280):
                    a = alpha_matrix[col, dim]
                    if 0 < a < 1000:
                        dim_alphas_all[dim].append(a)
            if (fi + 1) % 20 == 0:
                log(f"[{fi+1}/{len(ready)}] {fam_id} cached ({alpha_matrix.shape[0]} cols)")
            continue

        # Load tree and compute patristic distances
        tree_nwk = (fam_dir / "iqtree.treefile").read_text().strip()
        if not tree_nwk.endswith(";"):
            tree_nwk += ";"
        tree = EteTree(tree_nwk, format=1)
        pat_dists, tip_names = get_patristic_distances(tree)
        tip_name_to_idx = {n: i for i, n in enumerate(tip_names)}

        # Load alignment info
        raw_records = parse_fasta(str(fam_dir / "seqs.faa"))
        aln_records = parse_fasta(str(fam_dir / "mafft_aligned.faa"))
        raw_name_to_idx = {r[0]: i for i, r in enumerate(raw_records)}
        aln_len = len(aln_records[0][1])

        # Build gap maps
        gap_maps = {}
        for aln_name, aln_seq in aln_records:
            raw_idx = raw_name_to_idx[aln_name]
            gap_maps[aln_name] = build_gap_map(raw_records[raw_idx][1], aln_seq)

        # Compute per-residue embeddings one sequence at a time
        # Store as dict: taxon_name -> (L_clean, 1280)
        embeddings = {}
        for name, seq in raw_records:
            seq_clean = "".join(c for c in seq if c in VALID_AA)
            if len(seq_clean) == 0:
                continue
            seq_trunc = seq_clean[:1022]
            _, _, tokens = batch_converter([("seq", seq_trunc)])
            tokens = tokens.to(device)
            with torch.no_grad():
                result = model(tokens, repr_layers=[33])
                emb = result["representations"][33][0, 1:-1, :].cpu().numpy()  # (L, 1280)
            embeddings[name] = emb.astype(np.float32)
            del tokens, result
            if device == "mps":
                torch.mps.empty_cache()

        # Find high-occupancy columns
        taxa_in_tree = set(tip_names)
        kept_cols = []
        for col in range(aln_len):
            n_present = 0
            for aln_name, _ in aln_records:
                if aln_name in taxa_in_tree and gap_maps[aln_name][col] is not None:
                    n_present += 1
            if n_present >= max(4, len(taxa_in_tree) * 0.8):
                kept_cols.append(col)

        if len(kept_cols) < 5:
            log(f"[{fi+1}/{len(ready)}] {fam_id} — too few columns ({len(kept_cols)}), skip")
            continue

        # For each kept column, collect 1280D vectors for taxa in tree order
        # Then fit OU on each dimension
        alpha_matrix = np.zeros((len(kept_cols), 1280), dtype=np.float32)

        for ci, col in enumerate(kept_cols):
            # Collect embedding vectors at this column for each taxon
            col_vecs = []
            col_taxa_idx = []  # indices into patristic distance matrix
            for aln_name, _ in aln_records:
                if aln_name not in taxa_in_tree:
                    continue
                if aln_name not in embeddings:
                    continue
                clean_pos = gap_maps[aln_name][col]
                if clean_pos is not None and clean_pos < embeddings[aln_name].shape[0]:
                    col_vecs.append(embeddings[aln_name][clean_pos])
                    col_taxa_idx.append(tip_name_to_idx[aln_name])

            if len(col_vecs) < 4:
                alpha_matrix[ci, :] = 0.0
                continue

            col_vecs = np.array(col_vecs)  # (n_present, 1280)
            col_taxa_idx = np.array(col_taxa_idx)

            # Subset patristic distances to present taxa
            sub_dists = pat_dists[np.ix_(col_taxa_idx, col_taxa_idx)]

            # Fit OU on all 1280 dimensions at once
            alpha_matrix[ci] = fit_ou_batch(col_vecs, sub_dists)

        # Save per-family
        np.savez_compressed(cache_path, alphas=alpha_matrix, columns=np.array(kept_cols))

        # Accumulate
        for col in range(alpha_matrix.shape[0]):
            for dim in range(1280):
                a = alpha_matrix[col, dim]
                if 0 < a < 1000:
                    dim_alphas_all[dim].append(a)

        # Free memory
        del embeddings
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()

        log(f"[{fi+1}/{len(ready)}] {fam_id} n={n_taxa} cols={len(kept_cols)} ({time.time()-T0:.0f}s)")

    # ── Aggregate analysis ──
    log(f"\n{'='*70}")
    log("CROSS-FAMILY 1280D DIMENSION ANALYSIS")
    log(f"{'='*70}")

    mean_alphas = np.zeros(1280)
    std_alphas = np.zeros(1280)
    n_obs = np.zeros(1280)
    for dim in range(1280):
        vals = np.array(dim_alphas_all[dim])
        if len(vals) > 0:
            mean_alphas[dim] = np.median(vals)  # median more robust
            std_alphas[dim] = np.std(vals)
            n_obs[dim] = len(vals)

    # Sort dimensions by median alpha
    order = np.argsort(mean_alphas)

    log(f"\nTop 20 PHYLOGENETIC dimensions (lowest α = most drift):")
    for rank, idx in enumerate(order[:20]):
        log(f"  dim {idx:4d}: median α={mean_alphas[idx]:.4f}, std={std_alphas[idx]:.4f}, n={int(n_obs[idx])}")

    log(f"\nTop 20 CONSTRAINED dimensions (highest α = most constrained):")
    for rank, idx in enumerate(order[-20:][::-1]):
        log(f"  dim {idx:4d}: median α={mean_alphas[idx]:.4f}, std={std_alphas[idx]:.4f}, n={int(n_obs[idx])}")

    # Save summary
    summary_path = out_dir / "dimension_summary.npz"
    np.savez(summary_path,
             mean_alpha=mean_alphas,
             std_alpha=std_alphas,
             n_obs=n_obs,
             sorted_dims=order)
    log(f"\nSummary saved: {summary_path}")

    # Distribution stats
    log(f"\nAlpha distribution across 1280 dimensions:")
    log(f"  Min median α: {mean_alphas[order[0]]:.4f} (dim {order[0]})")
    log(f"  Max median α: {mean_alphas[order[-1]]:.4f} (dim {order[-1]})")
    log(f"  Overall median: {np.median(mean_alphas):.4f}")
    log(f"  Spread (90th - 10th pctl): {np.percentile(mean_alphas, 90) - np.percentile(mean_alphas, 10):.4f}")

    # Is there a bimodal structure?
    q25 = np.percentile(mean_alphas, 25)
    q75 = np.percentile(mean_alphas, 75)
    low_alpha = (mean_alphas < q25).sum()
    high_alpha = (mean_alphas > q75).sum()
    log(f"  Dims with α < 25th pctl ({q25:.4f}): {low_alpha}")
    log(f"  Dims with α > 75th pctl ({q75:.4f}): {high_alpha}")

    log(f"\nDone. Total time: {time.time()-T0:.0f}s")


if __name__ == "__main__":
    main()
