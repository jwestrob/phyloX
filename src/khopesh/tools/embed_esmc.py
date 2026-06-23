"""Embed goldtree protein families with ESM-C and package as .npz for benchmarking."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from khopesh.goldtree_registry import get_goldtree_dataset, list_goldtree_datasets
from khopesh.tools.embed_goldtrees import (
    parse_fasta, is_protein, has_nontrivial_branch_lengths,
    pool_mean_std, pool_quantile, pairwise_swd_matrix, save_npz,
)


def extract_residue_embeddings_esmc(
    records: list[tuple[str, str]],
    client,
    max_seq_len: int = 1022,
) -> list[np.ndarray]:
    """Run ESM-C and return per-residue embeddings for each sequence."""
    from esm.sdk.api import ESMProtein, LogitsConfig

    clouds = []
    for label, seq in records:
        clean = seq.replace("-", "").replace(".", "").replace("*", "")
        if len(clean) > max_seq_len:
            clean = clean[:max_seq_len]

        protein = ESMProtein(sequence=clean)
        protein_tensor = client.encode(protein)
        logits_output = client.logits(
            protein_tensor, LogitsConfig(sequence=True, return_embeddings=True)
        )
        # (1, L+2, D) — includes BOS/EOS tokens; take [1:-1] for residues
        emb = logits_output.embeddings[0].cpu().numpy().astype(np.float32)
        # ESM-C includes BOS+EOS; strip them
        if emb.shape[0] > len(clean):
            emb = emb[1 : 1 + len(clean)]
        clouds.append(emb)

    return clouds


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed goldtree families with ESM-C (multi-strategy)")
    parser.add_argument("--processed-root", type=str, default="data/goldtrees/processed")
    parser.add_argument("--out-dir", type=str, default="data/benchmark_esmc")
    parser.add_argument("--source", type=str, default="treefam")
    parser.add_argument("--model", type=str, default="esmc_300m")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max-families", type=int, default=0)
    parser.add_argument("--n-projections", type=int, default=500)
    args = parser.parse_args()

    from esm.models.esmc import ESMC

    out_base = Path(args.out_dir)
    out_mean_std = out_base / "mean_std"
    out_quantile = out_base / "quantile"
    out_swd = out_base / "swd"
    for d in [out_mean_std, out_quantile, out_swd]:
        d.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        if torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"
    else:
        device = args.device
    print(f"Device: {device}")

    print(f"Loading {args.model}...")
    client = ESMC.from_pretrained(args.model).to(device)
    print("Model loaded")

    dataset_ids = list_goldtree_datasets(args.processed_root, source=args.source)
    if args.max_families > 0:
        dataset_ids = dataset_ids[: args.max_families]
    print(f"Families: {len(dataset_ids)}")

    skipped = 0
    embedded = 0

    for dsid in tqdm(dataset_ids, desc="Embedding"):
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

        clouds = extract_residue_embeddings_esmc(records, client)
        labels = [label for label, _ in records]
        safe_id = dsid.replace(":", "_").replace("/", "_")

        # Strategy 1: mean_std
        emb_ms = pool_mean_std(clouds)
        save_npz(out_mean_std / f"{safe_id}.npz", emb_ms, newick, labels, safe_id)

        # Strategy 2: quantile
        emb_q = pool_quantile(clouds)
        save_npz(out_quantile / f"{safe_id}.npz", emb_q, newick, labels, safe_id)

        # Strategy 3: sliced Wasserstein
        swd_mat = pairwise_swd_matrix(clouds, n_projections=args.n_projections)
        emb_mean = np.array([c.mean(axis=0) for c in clouds], dtype=np.float32)
        save_npz(out_swd / f"{safe_id}.npz", emb_mean, newick, labels, safe_id,
                 swd_distances=swd_mat)

        del clouds, emb_ms, emb_q, swd_mat, emb_mean
        embedded += 1

    print(f"\nDone: {embedded} families × 3 strategies, {skipped} skipped")


if __name__ == "__main__":
    main()
