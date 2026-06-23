"""Command-line interface for Khopesh.

Subcommands:
    khopesh infer          -- infer a tree (ML by default, distance-only optional)
    khopesh benchmark      -- run benchmark suite
    khopesh estimate-rates -- estimate embedding evolutionary rate model
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# Newick parser
# ---------------------------------------------------------------------------

def _parse_newick_simple(newick_str: str) -> "PhyloTree":
    """Parse a Newick string into a PhyloTree. Tries ete3, then fallback."""
    from .tree import PhyloTree

    newick_str = newick_str.strip()
    if newick_str.endswith(";"):
        newick_str = newick_str[:-1]

    try:
        from ete3 import Tree as EteTree
        t = EteTree(newick_str + ";", format=1)
        return _ete_to_phylotree(t)
    except Exception:
        pass

    return _recursive_descent_parse(newick_str)


def _ete_to_phylotree(ete_tree) -> "PhyloTree":
    from .tree import PhyloTree

    node_list = []
    leaf_names = []
    for node in ete_tree.traverse("preorder"):
        node._tmp_id = len(node_list)
        node_list.append(node)
        if node.is_leaf():
            leaf_names.append(node.name)

    leaf_count = len(leaf_names)
    leaf_idx = 0
    internal_idx = leaf_count
    id_map = {}
    for node in node_list:
        if node.is_leaf():
            id_map[node._tmp_id] = leaf_idx
            leaf_idx += 1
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


class _Tokenizer:
    def __init__(self, s: str) -> None:
        self._s = s
        self._pos = 0

    def peek(self) -> str | None:
        self._skip_ws()
        return self._s[self._pos] if self._pos < len(self._s) else None

    def consume(self, expected: str | None = None) -> str:
        self._skip_ws()
        if self._pos >= len(self._s):
            raise ValueError("Unexpected end of Newick string")
        ch = self._s[self._pos]
        if expected is not None and ch != expected:
            raise ValueError(f"Expected '{expected}' at {self._pos}, got '{ch}'")
        self._pos += 1
        return ch

    def read_label(self) -> str:
        self._skip_ws()
        start = self._pos
        while self._pos < len(self._s) and self._s[self._pos] not in ":,();  \t\n\r":
            self._pos += 1
        return self._s[start:self._pos]

    def read_branch_length(self) -> float:
        self._skip_ws()
        start = self._pos
        while self._pos < len(self._s) and self._s[self._pos] not in ",();  \t\n\r":
            self._pos += 1
        val = self._s[start:self._pos].strip()
        try:
            return float(val) if val else 0.0
        except ValueError:
            return 0.0

    def _skip_ws(self) -> None:
        while self._pos < len(self._s) and self._s[self._pos] in " \t\n\r":
            self._pos += 1


def _recursive_descent_parse(newick_str: str) -> "PhyloTree":
    from .tree import PhyloTree

    tok = _Tokenizer(newick_str)
    nodes = []
    edges = []
    leaf_names = []

    def new_node(name="", is_leaf=False):
        nid = len(nodes)
        nodes.append({"id": nid, "name": name, "is_leaf": is_leaf})
        if is_leaf:
            leaf_names.append(name)
        return nid

    def parse_subtree():
        if tok.peek() == "(":
            tok.consume("(")
            children = [parse_subtree()]
            while tok.peek() == ",":
                tok.consume(",")
                children.append(parse_subtree())
            tok.consume(")")
            label = ""
            if tok.peek() not in (None, ":", ",", ")", ";", "("):
                label = tok.read_label()
            blen = 1e-6
            if tok.peek() == ":":
                tok.consume(":")
                blen = max(tok.read_branch_length(), 0.0)
            nid = new_node(name=label, is_leaf=False)
            for child_id, child_blen in children:
                edges.append((nid, child_id, max(child_blen, 1e-8)))
            return nid, blen
        else:
            name = tok.read_label()
            blen = 1e-6
            if tok.peek() == ":":
                tok.consume(":")
                blen = max(tok.read_branch_length(), 0.0)
            return new_node(name=name, is_leaf=True), blen

    parse_subtree()

    leaf_count = len(leaf_names)
    old_to_new = {}
    li, ii = 0, leaf_count
    for n in nodes:
        if n["is_leaf"]:
            old_to_new[n["id"]] = li
            li += 1
        else:
            old_to_new[n["id"]] = ii
            ii += 1

    remapped = [(old_to_new[u], old_to_new[v], b) for u, v, b in edges]
    return PhyloTree(num_nodes=len(nodes), edges=remapped, leaf_count=leaf_count)


# ---------------------------------------------------------------------------
# NPZ loader
# ---------------------------------------------------------------------------

def _load_npz(path: str) -> dict:
    data = np.load(path, allow_pickle=True)
    out = {}
    for key in data.files:
        val = data[key]
        out[key] = val.item() if val.ndim == 0 else val
    return out


# ---------------------------------------------------------------------------
# Subcommand: infer
# ---------------------------------------------------------------------------

def _cmd_infer(args: argparse.Namespace) -> None:
    from .pipeline import KhopeshConfig, infer_tree
    from .tree import to_newick

    data = _load_npz(args.embeddings)
    pooled = data.get("embeddings")
    labels = list(data["labels"]) if "labels" in data else None
    if args.labels:
        labels = args.labels.split(",")

    per_residue = None
    if "per_residue_embeddings" in data:
        raw = data["per_residue_embeddings"]
        per_residue = list(raw) if isinstance(raw, np.ndarray) and raw.dtype == object else [raw]

    config = KhopeshConfig(
        init_method=args.init_method,
        distance_metric=args.distance_metric or "angular",
        geodesic_k=args.geodesic_k,
        nw_gap_open=args.nw_gap_open,
        nw_gap_extend=args.nw_gap_extend,
        distance_only=args.distance_only,
        rate_model_path=args.rate_model,
        use_gpu=args.gpu,
    )

    result = infer_tree(
        pooled_embeddings=pooled,
        per_residue_embeddings=per_residue,
        labels=labels,
        config=config,
    )

    newick = to_newick(result.tree, taxon_labels=labels)

    if args.out_newick:
        Path(args.out_newick).write_text(newick + "\n")
        print(f"Tree written to {args.out_newick}")
    else:
        print(newick)

    print(f"Method: {result.method}", file=sys.stderr)
    if result.log_likelihood is not None:
        print(f"Log-likelihood: {result.log_likelihood:.2f}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Subcommand: benchmark
# ---------------------------------------------------------------------------

def _cmd_benchmark(args: argparse.Namespace) -> None:
    from .benchmark import run_benchmark_suite

    input_dir = Path(args.input_dir)
    npz_files = sorted(input_dir.glob("*.npz"))
    if not npz_files:
        print(f"No .npz files in {input_dir}", file=sys.stderr)
        sys.exit(1)

    k_values = [int(x) for x in args.k_values.split(",")] if args.k_values else None
    distance_metrics = args.distance_metric.split(",") if args.distance_metric else None

    nw_gap_params = None
    if args.nw_gap_params:
        nw_gap_params = []
        for pair in args.nw_gap_params.split(","):
            parts = pair.split(":")
            nw_gap_params.append((float(parts[0]), float(parts[1])))

    families = []
    for npz_path in npz_files:
        data = _load_npz(str(npz_path))
        embeddings = data.get("embeddings")
        if embeddings is None:
            continue

        ref_newick = data.get("reference_tree_newick") or data.get("reference_newick")
        if ref_newick is None:
            continue
        if isinstance(ref_newick, np.ndarray):
            ref_newick = str(ref_newick)
        reference_tree = _parse_newick_simple(str(ref_newick))

        labels = list(data["labels"]) if "labels" in data else None

        per_residue = None
        if "per_residue_embeddings" in data:
            raw = data["per_residue_embeddings"]
            if isinstance(raw, np.ndarray) and raw.dtype == object:
                per_residue = list(raw)

        precomputed = data.get("precomputed_distances")

        families.append({
            "embeddings": embeddings,
            "reference_tree": reference_tree,
            "labels": labels,
            "per_residue_embeddings": per_residue,
            "precomputed_distances": precomputed,
            "family_id": npz_path.stem,
            "mean_pairwise_identity": data.get("mean_pairwise_identity"),
            "min_pairwise_identity": data.get("min_pairwise_identity"),
            "max_pairwise_identity": data.get("max_pairwise_identity"),
        })

    if not families:
        print("No valid families.", file=sys.stderr)
        sys.exit(1)

    print(f"Benchmarking {len(families)} families...", file=sys.stderr)

    suite = run_benchmark_suite(
        families, n_workers=args.n_workers,
        k_values=k_values, distance_metrics=distance_metrics,
        nw_gap_params=nw_gap_params,
        run_geodesic=args.run_geodesic, run_nw=args.run_nw,
        n_quartet_samples=args.n_quartet_samples,
        symmetrize=args.symmetrize,
    )

    output_dir = args.output_dir or "benchmark_results"
    suite.save(output_dir)
    print(f"Results saved to {output_dir}", file=sys.stderr)
    print(json.dumps(suite.summary(), indent=2, default=lambda o: float(o) if isinstance(o, np.floating) else o))


# ---------------------------------------------------------------------------
# Subcommand: estimate-rates
# ---------------------------------------------------------------------------

def _cmd_estimate_rates(args: argparse.Namespace) -> None:
    print("Rate estimation requires columns + rate_estimation modules")


# ---------------------------------------------------------------------------
# Subcommand: rerank
# ---------------------------------------------------------------------------

def _cmd_rerank(args: argparse.Namespace) -> None:
    from .optimize import OUModelParameters
    from .rerank import rerank_families, write_rerank_csv, write_rerank_json

    params = OUModelParameters(
        alpha_by_partition=np.array([args.alpha], dtype=np.float64),
        sigma2_by_partition=np.array([args.sigma2], dtype=np.float64),
    )
    rows = rerank_families(
        families_root=args.families_root,
        embedding_artifacts_dir=args.embedding_artifacts_dir,
        params=params,
        embedding_weight=args.embedding_weight,
    )
    if args.out_csv:
        write_rerank_csv(rows, args.out_csv)
    if args.out_json:
        write_rerank_json(rows, args.out_json)
    print(json.dumps({"rows": len(rows)}, indent=2), file=sys.stderr)


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="khopesh",
        description="Alignment-free phylogenetic inference from protein language model embeddings",
    )
    sub = parser.add_subparsers(dest="command")

    # ---- infer (ML-first) ----
    ip = sub.add_parser("infer", help="Infer a tree from embeddings")
    ip.add_argument("--embeddings", required=True, help="Path to .npz")
    ip.add_argument("--out-newick", default=None, help="Output Newick path")
    ip.add_argument("--init-method", default="angular",
                     choices=["cosine", "angular", "euclidean", "geodesic", "nw"],
                     help="Initialization method for NJ starting tree (default: angular)")
    ip.add_argument("--distance-only", action="store_true",
                     help="Skip ML refinement, return NJ tree directly")
    ip.add_argument("--distance-metric", default=None, help="Base metric for geodesic init")
    ip.add_argument("--geodesic-k", type=int, default=None)
    ip.add_argument("--nw-gap-open", type=float, default=-50.0)
    ip.add_argument("--nw-gap-extend", type=float, default=-25.0)
    ip.add_argument("--rate-model", default=None, help="Path to pre-estimated rate model .npz")
    ip.add_argument("--gpu", action="store_true", help="Use GPU for ML optimization")
    ip.add_argument("--labels", default=None, help="Comma-separated taxon labels")
    ip.set_defaults(func=_cmd_infer)

    # ---- benchmark ----
    bp = sub.add_parser("benchmark", help="Run benchmark suite")
    bp.add_argument("--input-dir", required=True)
    bp.add_argument("--output-dir", default=None)
    bp.add_argument("--k-values", default=None, help="Comma-separated K values")
    bp.add_argument("--distance-metric", default=None, help="Comma-separated metrics")
    bp.add_argument("--nw-gap-params", default=None, help="open1:extend1,open2:extend2")
    bp.add_argument("--run-geodesic", action="store_true", default=True)
    bp.add_argument("--no-geodesic", dest="run_geodesic", action="store_false")
    bp.add_argument("--run-nw", action="store_true", default=True)
    bp.add_argument("--no-nw", dest="run_nw", action="store_false")
    bp.add_argument("--n-workers", type=int, default=1)
    bp.add_argument("--n-quartet-samples", type=int, default=10000)
    bp.add_argument("--symmetrize", default="union", choices=["union", "mutual"])
    bp.set_defaults(func=_cmd_benchmark)

    # ---- estimate-rates ----
    rp = sub.add_parser("estimate-rates", help="Estimate embedding evolutionary rates")
    rp.set_defaults(func=_cmd_estimate_rates)

    # ---- rerank ----
    jp = sub.add_parser("rerank", help="Rerank candidate trees with sequence + embedding likelihoods")
    jp.add_argument("--families-root", required=True, help="Directory containing family subdirectories")
    jp.add_argument("--embedding-artifacts-dir", required=True, help="Directory containing <family_id>.npz hidden-state artifacts")
    jp.add_argument("--out-csv", default=None, help="Output CSV path")
    jp.add_argument("--out-json", default=None, help="Output JSON path")
    jp.add_argument("--alpha", type=float, default=1.0, help="Single-partition OU alpha")
    jp.add_argument("--sigma2", type=float, default=0.1, help="Single-partition observation variance")
    jp.add_argument("--embedding-weight", type=float, default=1.0)
    jp.set_defaults(func=_cmd_rerank)

    return parser


def main() -> None:
    parser = _build_parser()
    if len(sys.argv) < 2:
        parser.print_help()
        sys.exit(1)
    args = parser.parse_args()
    if not hasattr(args, "func"):
        parser.print_help()
        sys.exit(1)
    args.func(args)


if __name__ == "__main__":
    main()
