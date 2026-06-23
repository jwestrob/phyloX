#!/usr/bin/env python3
"""Phase 2: Fisher-weighted NJ trees from ESM-2 embeddings.

Uses the per-dimension alpha values from info_geometry_1280d.py to:
  1. Select/weight embedding dimensions by phylogenetic signal
  2. Compute pairwise distances in the weighted subspace
  3. Run Neighbor Joining
  4. Compare to IQ-TREE reference trees

Tests multiple strategies:
  - Top-K phylogenetic dims only (K = 50, 100, 200, 320, 640)
  - Alpha-inverse weighted distances (all dims, weight = 1/alpha)
  - Constrained dims only (control — should produce bad trees)

Usage:
    PYTHONPATH=src python scripts/info_geometry_weighted_nj.py
"""
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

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


def compute_nrf(tree1_nwk, tree2_nwk):
    from ete3 import Tree
    t1 = Tree(tree1_nwk)
    t2 = Tree(tree2_nwk)
    rf, max_rf, _, _, _, _, _ = t1.robinson_foulds(t2, unrooted_trees=True)
    return rf / max_rf if max_rf > 0 else 0.0


def neighbor_joining(D):
    """Simple NJ implementation. Returns Newick string with leaf names as indices."""
    n = D.shape[0]
    if n < 3:
        return None

    # Work with copies
    D = D.copy()
    active = list(range(n))
    subtrees = {i: str(i) for i in range(n)}
    next_node = n

    while len(active) > 2:
        m = len(active)
        # Compute Q matrix
        row_sums = np.zeros(m)
        for i in range(m):
            for j in range(m):
                if i != j:
                    row_sums[i] += D[active[i], active[j]]

        best_q = np.inf
        best_i, best_j = 0, 1
        for i in range(m):
            for j in range(i + 1, m):
                q = (m - 2) * D[active[i], active[j]] - row_sums[i] - row_sums[j]
                if q < best_q:
                    best_q = q
                    best_i, best_j = i, j

        ai, aj = active[best_i], active[best_j]
        d_ij = D[ai, aj]

        # Branch lengths
        if m > 2:
            delta = (row_sums[best_i] - row_sums[best_j]) / (m - 2)
        else:
            delta = 0
        li = max(0.5 * (d_ij + delta), 0)
        lj = max(0.5 * (d_ij - delta), 0)

        # New node
        new = next_node
        next_node += 1

        # Expand distance matrix
        old_size = D.shape[0]
        new_D = np.zeros((old_size + 1, old_size + 1))
        new_D[:old_size, :old_size] = D
        for k_idx in range(m):
            ak = active[k_idx]
            if ak != ai and ak != aj:
                d_new = 0.5 * (D[ai, ak] + D[aj, ak] - d_ij)
                new_D[new, ak] = max(d_new, 0)
                new_D[ak, new] = max(d_new, 0)
        D = new_D

        subtrees[new] = f"({subtrees[ai]}:{li:.6f},{subtrees[aj]}:{lj:.6f})"
        active.remove(ai)
        active.remove(aj)
        active.append(new)

    # Final two
    if len(active) == 2:
        ai, aj = active
        d = D[ai, aj]
        return f"({subtrees[ai]}:{d/2:.6f},{subtrees[aj]}:{d/2:.6f});"
    return subtrees[active[0]] + ";"


def main():
    import torch

    families_dir = Path("data/ensembl_compara/families")
    geom_dir = Path("data/ensembl_compara/info_geometry_1280d")

    # Load dimension summary
    summary = np.load(geom_dir / "dimension_summary.npz")
    mean_alpha = summary["mean_alpha"]  # (1280,)
    sorted_dims = summary["sorted_dims"]  # sorted by alpha ascending

    log(f"Loaded dimension summary: min α={mean_alpha.min():.2f}, max α={mean_alpha.max():.2f}")

    # Define strategies
    strategies = {
        "top50": sorted_dims[:50],
        "top100": sorted_dims[:100],
        "top200": sorted_dims[:200],
        "top320": sorted_dims[:320],
        "top640": sorted_dims[:640],
        "all_unweighted": np.arange(1280),
        "bottom100": sorted_dims[-100:],  # most constrained — control
    }
    # Alpha-inverse weights for weighted distance
    inv_alpha_weights = 1.0 / (mean_alpha + 1e-6)
    inv_alpha_weights = inv_alpha_weights / inv_alpha_weights.sum() * 1280  # normalize

    # Find families
    ready = []
    for d in sorted(families_dir.iterdir()):
        if not d.is_dir():
            continue
        if not all((d / f).exists() for f in ["seqs.faa", "iqtree.treefile", "metadata.json"]):
            continue
        meta = json.loads((d / "metadata.json").read_text())
        n = meta.get("n_seqs", 0)
        if n > 100:
            continue
        ref = d / "ref_tree.nwk"
        if not ref.exists():
            ref = d / "iqtree.treefile"
        ready.append((d.name, n, d, ref))

    log(f"Testing on {len(ready)} families")

    # Load ESM-2
    log("Loading ESM-2 650M...")
    model, alphabet = torch.hub.load("facebookresearch/esm:main", "esm2_t33_650M_UR50D")
    batch_converter = alphabet.get_batch_converter()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = model.eval().to(device)
    log(f"Model loaded on {device}")

    # Results
    results = {s: [] for s in strategies}
    results["alpha_weighted"] = []

    for fi, (fam_id, n_taxa, fam_dir, ref_path) in enumerate(ready):
        # Get reference tree
        ref_nwk = ref_path.read_text().strip()

        # Get leaf names from reference tree
        from ete3 import Tree as EteTree
        ref_tree = EteTree(ref_nwk if ref_nwk.endswith(";") else ref_nwk + ";", format=1)
        ref_leaf_names = [l.name for l in ref_tree.get_leaves()]

        # Compute mean-pooled 1280D embeddings per protein
        raw_records = parse_fasta(str(fam_dir / "seqs.faa"))
        name_to_emb = {}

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
            name_to_emb[name] = emb.mean(axis=0)  # mean-pool to (1280,)
            del tokens, result

        if device == "mps":
            torch.mps.empty_cache()

        # Build embedding matrix in tree leaf order
        leaf_embs = []
        valid_leaves = []
        for name in ref_leaf_names:
            if name in name_to_emb:
                leaf_embs.append(name_to_emb[name])
                valid_leaves.append(name)

        if len(leaf_embs) < 4:
            continue

        emb_matrix = np.array(leaf_embs)  # (n_taxa, 1280)

        # Test each strategy
        for strat_name, dim_indices in strategies.items():
            sub = emb_matrix[:, dim_indices]
            # Euclidean distance matrix
            D = np.sqrt(np.sum((sub[:, None, :] - sub[None, :, :]) ** 2, axis=2))
            np.fill_diagonal(D, 0)

            nwk = neighbor_joining(D)
            if nwk is None:
                results[strat_name].append(float("nan"))
                continue

            # Replace leaf indices with names
            for i, name in enumerate(valid_leaves):
                nwk = nwk.replace(f"({i}:", f"({name}:")
                nwk = nwk.replace(f",{i}:", f",{name}:")

            try:
                nrf = compute_nrf(nwk, ref_nwk)
                results[strat_name].append(nrf)
            except Exception:
                results[strat_name].append(float("nan"))

        # Alpha-weighted distance
        weighted_emb = emb_matrix * np.sqrt(inv_alpha_weights)[None, :]
        D = np.sqrt(np.sum((weighted_emb[:, None, :] - weighted_emb[None, :, :]) ** 2, axis=2))
        np.fill_diagonal(D, 0)
        nwk = neighbor_joining(D)
        if nwk:
            for i, name in enumerate(valid_leaves):
                nwk = nwk.replace(f"({i}:", f"({name}:")
                nwk = nwk.replace(f",{i}:", f",{name}:")
            try:
                nrf = compute_nrf(nwk, ref_nwk)
                results["alpha_weighted"].append(nrf)
            except Exception:
                results["alpha_weighted"].append(float("nan"))
        else:
            results["alpha_weighted"].append(float("nan"))

        del name_to_emb, emb_matrix
        gc.collect()

        if (fi + 1) % 20 == 0 or fi == len(ready) - 1:
            log(f"[{fi+1}/{len(ready)}] done")

    # ── Summary ──
    log(f"\n{'='*70}")
    log("RESULTS: Fisher-weighted NJ from ESM-2 1280D embeddings")
    log(f"{'='*70}")
    log(f"{'Strategy':<20} {'Mean nRF':>10} {'Median':>10} {'n':>5}")
    log("-" * 50)

    all_strats = list(strategies.keys()) + ["alpha_weighted"]
    for strat in all_strats:
        vals = [v for v in results[strat] if not np.isnan(v)]
        if vals:
            log(f"{strat:<20} {np.mean(vals):>10.3f} {np.median(vals):>10.3f} {len(vals):>5}")

    # Compare to IQ-TREE standard (nRF=0 since ref IS iqtree for most)
    # Actually compute vs ref_tree.nwk where available
    log(f"\nFor reference: IQ-TREE LG+G4 mean nRF from scale benchmark = 0.371")

    log(f"\nDone. Total time: {time.time()-T0:.0f}s")


if __name__ == "__main__":
    main()
