"""OU 20D topology discrimination on Ensembl Compara families.

For each family:
  1. Load MAFFT alignment + marginals (pseudo-LL or true masked)
  2. Map 20D marginal vectors through alignment → aligned columns
  3. Score IQ-TREE reference tree vs N random trees under OU(α=1, σ²=0.1)
  4. Report percentile rank, LL gap, nRF of NJ baseline

Usage:
  PYTHONPATH=src python scripts/ou_20d_benchmark_compara.py [--true] [--families F1 F2 ...]
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")

from khopesh.cli import _parse_newick_simple, _ete_to_phylotree
from khopesh.distance import neighbor_joining, repair_infinite_distances
from khopesh.gpu import build_torch_score_bundle, resolve_torch_device
from khopesh.metrics import rf_distance
from khopesh.optimize import OUModelParameters
from khopesh.tree import PhyloTree

T0 = time.time()
def log(msg): print(f"[{time.time()-T0:6.1f}s] {msg}", flush=True)

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
valid_aa = set(AA_ORDER)


# ── Alignment utilities ──────────────────────────────────────────────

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


def alignment_to_columns(aln_records, marginals_by_name, min_occupancy=0.5):
    """Map 20D marginals through MAFFT alignment to get aligned columns.

    Args:
        aln_records: list of (name, aligned_seq) from MAFFT output
        marginals_by_name: dict name -> (L_unaligned, 20) array
        min_occupancy: minimum fraction of taxa with non-gap at a column

    Returns:
        embeddings: (n_taxa, n_kept_cols * 20) float64
        mask: (n_taxa, n_kept_cols * 20) bool
        dim_to_partition: (n_kept_cols * 20,) int64
        taxa_names: list of taxon names in order
        n_kept_cols: number of alignment columns kept
    """
    taxa_names = [name for name, _ in aln_records]
    n_taxa = len(taxa_names)
    aln_len = len(aln_records[0][1])

    # Build gap map: for each taxon, aligned_pos -> unaligned_pos (or -1 if gap)
    gap_maps = []
    for name, aln_seq in aln_records:
        gmap = np.full(aln_len, -1, dtype=np.int64)
        # Track position in the cleaned sequence (matching marginals)
        clean_pos = 0
        for col_i, ch in enumerate(aln_seq):
            if ch == '-' or ch == '.':
                continue
            if ch.upper() in valid_aa:
                gmap[col_i] = clean_pos
                clean_pos += 1
            else:
                # Non-standard AA (X, etc.) — was stripped from marginals
                # Skip it (don't increment clean_pos since marginals don't have it)
                pass
        gap_maps.append(gmap)

    # Compute occupancy per column
    occupancy = np.zeros(aln_len, dtype=np.float64)
    for gmap in gap_maps:
        occupancy += (gmap >= 0).astype(np.float64)
    occupancy /= n_taxa

    kept_cols = np.flatnonzero(occupancy >= min_occupancy)
    n_kept = len(kept_cols)

    if n_kept == 0:
        return (np.zeros((n_taxa, 0)), np.zeros((n_taxa, 0), dtype=bool),
                np.zeros(0, dtype=np.int64), taxa_names, 0)

    # Fill in values
    d_total = n_kept * 20
    embeddings = np.zeros((n_taxa, d_total), dtype=np.float64)
    mask = np.zeros((n_taxa, d_total), dtype=bool)

    for ti, (name, _) in enumerate(aln_records):
        marg = marginals_by_name[name]  # (L_clean, 20)
        gmap = gap_maps[ti]
        for ci, col_idx in enumerate(kept_cols):
            unaln_pos = gmap[col_idx]
            if unaln_pos >= 0 and unaln_pos < marg.shape[0]:
                start = ci * 20
                embeddings[ti, start:start+20] = marg[unaln_pos]
                mask[ti, start:start+20] = True

    # One partition per column (same as extract_aligned_columns)
    dim_to_partition = np.repeat(np.arange(n_kept, dtype=np.int64), 20)

    return embeddings, mask, dim_to_partition, taxa_names, n_kept


def parse_tree_with_name_mapping(newick_path, taxa_order):
    """Parse a Newick tree and reindex leaves to match taxa_order."""
    from ete3 import Tree as EteTree

    nwk = Path(newick_path).read_text().strip()
    if not nwk.endswith(";"):
        nwk += ";"

    ete = EteTree(nwk, format=1)
    leaf_names = [l.name for l in ete.get_leaves()]

    # Build name -> desired index mapping
    name_to_idx = {name: i for i, name in enumerate(taxa_order)}

    # Check all leaves are in taxa_order
    missing = [n for n in leaf_names if n not in name_to_idx]
    if missing:
        raise ValueError(f"Tree leaves not in taxa: {missing[:3]}...")

    # Rebuild with correct leaf indices
    node_list = []
    for node in ete.traverse("preorder"):
        node._tmp_id = len(node_list)
        node_list.append(node)

    leaf_count = len(leaf_names)
    internal_idx = leaf_count

    id_map = {}
    for node in node_list:
        if node.is_leaf():
            id_map[node._tmp_id] = name_to_idx[node.name]
        else:
            id_map[node._tmp_id] = internal_idx
            internal_idx += 1

    edges = []
    for node in node_list:
        if node.up is not None:
            u = id_map[node._tmp_id]
            v = id_map[node.up._tmp_id]
            blen = max(node.dist, 0.0) if node.dist else 1e-6
            edges.append((u, v, blen))

    return PhyloTree(num_nodes=len(node_list), edges=edges, leaf_count=leaf_count)


def random_tree_with_ref_blens(ref_tree, rng):
    """Random topology with branch lengths from ref tree's distribution."""
    n_taxa = ref_tree.leaf_count
    ref_blens = np.array([t for _, _, t in ref_tree.edges])
    mean_blen = ref_blens.mean()
    std_blen = ref_blens.std()

    D = rng.uniform(0.1, 2.0, (n_taxa, n_taxa))
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0)
    tree = neighbor_joining(D).tree

    new_edges = []
    for u, v, _ in tree.edges:
        blen = max(1e-6, rng.normal(mean_blen, max(std_blen, 1e-6)))
        new_edges.append((u, v, blen))
    return PhyloTree(num_nodes=tree.num_nodes, edges=new_edges, leaf_count=tree.leaf_count)


# ── Main benchmark ───────────────────────────────────────────────────

def benchmark_family(fam_dir, use_true_marginals=False, n_random=20, alpha=1.0, sigma2=0.1):
    """Run OU 20D topology discrimination on one family.

    Returns dict with: family, n, mean_id, pctl, gap, rank, n_cols, ll_ref, ll_random_mean
    """
    fam_id = fam_dir.name

    # Load marginals
    if use_true_marginals:
        marg_path = fam_dir / "true_marginals.npz"
        if not marg_path.exists():
            return None
    else:
        marg_path = fam_dir / "marginals.npz"
        if not marg_path.exists():
            return None

    marg_data = np.load(marg_path, allow_pickle=True)
    marginals_list = list(marg_data["marginals"])

    # Load alignment
    aln_path = fam_dir / "mafft_aligned.faa"
    if not aln_path.exists():
        return None
    aln_records = parse_fasta(str(aln_path))

    # Load raw sequences to match marginals ordering
    seq_records = parse_fasta(str(fam_dir / "seqs.faa"))
    seq_names = [name for name, _ in seq_records]

    # Build marginals dict keyed by sequence name
    marginals_by_name = {}
    for i, (name, _) in enumerate(seq_records):
        marginals_by_name[name] = marginals_list[i]

    # Map through alignment
    embeddings, mask, d2p, taxa_names, n_cols = alignment_to_columns(
        aln_records, marginals_by_name, min_occupancy=0.5
    )

    if n_cols == 0:
        log(f"  {fam_id}: no columns after filtering")
        return None

    n_taxa = len(taxa_names)
    n_part = int(d2p.max()) + 1

    # Load IQ-TREE reference tree
    tree_path = fam_dir / "iqtree.treefile"
    if not tree_path.exists():
        tree_path = fam_dir / "ref_tree.nwk"
    ref_tree = parse_tree_with_name_mapping(str(tree_path), taxa_names)

    # Build OU scorer
    params = OUModelParameters(
        alpha_by_partition=np.full(n_part, alpha),
        sigma2_by_partition=np.full(n_part, sigma2),
    )
    device = resolve_torch_device("auto")
    bundle = build_torch_score_bundle(embeddings, mask, d2p, params, device=device, dtype="float32")
    score = bundle.score_fn

    # Score reference tree
    ll_ref = score(ref_tree)

    # Score random trees
    rng = np.random.default_rng(42)
    random_lls = np.array([score(random_tree_with_ref_blens(ref_tree, rng)) for _ in range(n_random)])

    rank = int((random_lls >= ll_ref).sum())
    pctl = 100.0 * (1.0 - rank / n_random)
    gap = ll_ref - np.sort(random_lls)[-1]  # gap to best random tree

    # Load metadata for mean identity
    meta_path = fam_dir / "metadata.json"
    mean_id = 0.0
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        mean_id = meta.get("mean_pairwise_identity", 0.0)

    return {
        "family": fam_id,
        "n": n_taxa,
        "mean_id": mean_id,
        "pctl": pctl,
        "gap": gap,
        "rank": rank,
        "n_cols": n_cols,
        "ll_ref": ll_ref,
        "ll_random_mean": float(random_lls.mean()),
        "marginal_type": "true" if use_true_marginals else "pseudo",
    }


def main():
    parser = argparse.ArgumentParser(description="OU 20D topology discrimination benchmark")
    parser.add_argument("--true", action="store_true", help="Use true masked marginals")
    parser.add_argument("--families", nargs="*", help="Specific family IDs (default: all with marginals)")
    parser.add_argument("--n-random", type=int, default=20, help="Number of random trees per family")
    parser.add_argument("--alpha", type=float, default=1.0, help="OU alpha parameter")
    parser.add_argument("--sigma2", type=float, default=0.1, help="OU sigma^2 parameter")
    parser.add_argument("--output", type=str, default=None, help="Output CSV path")
    args = parser.parse_args()

    families_dir = Path("data/ensembl_compara/families")

    # Determine which families to run
    if args.families:
        fam_dirs = [families_dir / f for f in args.families]
    else:
        # All families that have the required marginals
        fam_dirs = []
        for d in sorted(families_dir.iterdir()):
            if not d.is_dir():
                continue
            marg_file = "true_marginals.npz" if args.true else "marginals.npz"
            if (d / marg_file).exists() and (d / "mafft_aligned.faa").exists():
                fam_dirs.append(d)

    marg_type = "true" if args.true else "pseudo"
    log(f"Benchmark: {len(fam_dirs)} families, {marg_type} marginals, "
        f"α={args.alpha}, σ²={args.sigma2}, {args.n_random} random trees each")

    # Output path
    if args.output:
        out_path = Path(args.output)
    else:
        out_path = Path(f"data/ensembl_compara/ou_20d_{marg_type}_results.csv")

    results = []
    for fi, fam_dir in enumerate(fam_dirs):
        fam_id = fam_dir.name
        log(f"[{fi+1:3d}/{len(fam_dirs)}] {fam_id}...")

        try:
            result = benchmark_family(
                fam_dir, use_true_marginals=args.true,
                n_random=args.n_random, alpha=args.alpha, sigma2=args.sigma2,
            )
        except Exception as e:
            log(f"  ERROR: {e}")
            continue

        if result is None:
            log(f"  skipped (missing data)")
            continue

        results.append(result)
        log(f"  pctl={result['pctl']:.0f}%, gap={result['gap']:+.0f}, "
            f"cols={result['n_cols']}, LL(ref)={result['ll_ref']:.0f}")

    # Write results
    if results:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        log(f"\nResults written to {out_path}")

    # Summary
    if results:
        pctls = [r["pctl"] for r in results]
        n_100 = sum(1 for p in pctls if p >= 100.0)
        n_80 = sum(1 for p in pctls if p >= 80.0)
        n_50 = sum(1 for p in pctls if p >= 50.0)
        mean_gap = np.mean([r["gap"] for r in results])
        log(f"\n=== SUMMARY ({marg_type} marginals, {len(results)} families) ===")
        log(f"  100th percentile: {n_100}/{len(results)} ({100*n_100/len(results):.0f}%)")
        log(f"  >80th percentile: {n_80}/{len(results)} ({100*n_80/len(results):.0f}%)")
        log(f"  >50th percentile: {n_50}/{len(results)} ({100*n_50/len(results):.0f}%)")
        log(f"  Mean LL gap: {mean_gap:+.0f} nats")

    log(f"\nDone. Total time: {time.time()-T0:.0f}s")


if __name__ == "__main__":
    main()
