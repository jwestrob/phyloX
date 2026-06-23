"""Embed with ESM-2/ESM-C and compute NW embedding-alignment distance matrices."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from khopesh.goldtree_registry import get_goldtree_dataset, list_goldtree_datasets
from khopesh.tools.embed_goldtrees import (
    parse_fasta, is_protein, has_nontrivial_branch_lengths,
    extract_residue_embeddings, save_npz,
)
from khopesh.embedding_align import pairwise_nw_distances


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed + NW alignment distance matrices")
    parser.add_argument("--processed-root", type=str, default="data/goldtrees/processed")
    parser.add_argument("--out-dir", type=str, default="data/benchmark_nw")
    parser.add_argument("--source", type=str, default="treefam")
    parser.add_argument("--model", type=str, default="esm2_t33_650M_UR50D")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max-families", type=int, default=0)
    parser.add_argument("--proj-dim", type=int, default=64,
                        help="Project embeddings to this dim before NW (0 = full dim)")
    parser.add_argument("--gap-open", type=float, default=-0.5)
    parser.add_argument("--gap-extend", type=float, default=-0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    print(f"Device: {device}")

    print(f"Loading {args.model}...")
    model, alphabet = torch.hub.load("facebookresearch/esm:main", args.model)
    batch_converter = alphabet.get_batch_converter()
    repr_layer = model.num_layers
    embed_dim = model.embed_dim
    model = model.eval().to(device)
    print(f"Model: {embed_dim}D, {repr_layer} layers")

    # Random projection matrix (if needed)
    proj = None
    proj_dim = args.proj_dim if args.proj_dim > 0 else embed_dim
    if proj_dim < embed_dim:
        rng = np.random.default_rng(args.seed)
        proj = rng.standard_normal((embed_dim, proj_dim)).astype(np.float32)
        proj /= np.linalg.norm(proj, axis=0, keepdims=True)
        print(f"Projecting {embed_dim}D -> {proj_dim}D before NW")

    dataset_ids = list_goldtree_datasets(args.processed_root, source=args.source)
    if args.max_families > 0:
        dataset_ids = dataset_ids[: args.max_families]
    print(f"Families: {len(dataset_ids)}")

    skipped = 0
    embedded = 0

    for dsid in tqdm(dataset_ids, desc="Embedding+NW"):
        ds = get_goldtree_dataset(args.processed_root, dsid)
        records = parse_fasta(ds.fasta_path)

        if len(records) < 4:
            skipped += 1
            continue

        sample_seqs = [s for _, s in records[:5]]
        if not all(is_protein(s) for s in sample_seqs):
            skipped += 1
            continue

        newick = ds.reference_newick_path.read_text().strip()
        if not has_nontrivial_branch_lengths(newick):
            skipped += 1
            continue

        # Get per-residue embeddings
        clouds = extract_residue_embeddings(
            records, model, alphabet, batch_converter,
            repr_layer, device, batch_size=args.batch_size,
        )

        # Project if needed
        if proj is not None:
            clouds = [c @ proj for c in clouds]

        # Compute NW distance matrix
        nw_dist = pairwise_nw_distances(
            clouds, gap_open=args.gap_open, gap_extend=args.gap_extend,
        )

        labels = [label for label, _ in records]
        safe_id = dsid.replace(":", "_").replace("/", "_")

        # Mean-pool for the dummy embeddings field
        emb_mean = np.array([c.mean(axis=0) for c in clouds], dtype=np.float32)
        save_npz(
            out_dir / f"{safe_id}.npz",
            emb_mean, newick, labels, safe_id,
            swd_distances=nw_dist,  # reuse the precomputed_distances field
        )

        del clouds, nw_dist, emb_mean
        embedded += 1

    print(f"\nDone: {embedded} families, {skipped} skipped")


if __name__ == "__main__":
    main()
