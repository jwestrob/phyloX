"""Embed goldtree protein families with ESM-2 and package as .npz for benchmarking.

Produces three representation strategies per family in a single GPU pass:
  1. mean_std/  — [mean, std] pooling → (N, 2D)
  2. quantile/  — [p5, p25, p50, p75, p95] per dim → (N, 5D)
  3. swd/       — sliced Wasserstein pairwise distance matrix → (N, N)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from khopesh.goldtree_registry import get_goldtree_dataset, list_goldtree_datasets


def parse_fasta(path: Path) -> list[tuple[str, str]]:
    """Return list of (label, sequence) from a FASTA file."""
    records: list[tuple[str, str]] = []
    label = ""
    parts: list[str] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if label:
                records.append((label, "".join(parts)))
            label = line[1:].split()[0]
            parts = []
        else:
            parts.append(line)
    if label:
        records.append((label, "".join(parts)))
    return records


def is_protein(seq: str, threshold: float = 0.8) -> bool:
    """Heuristic: protein if >threshold of characters are amino acid letters not in {ACGT}."""
    aa_only = set("DEFHIKLMNPQRSVWY")
    upper = seq.upper().replace("-", "").replace("X", "")
    if len(upper) == 0:
        return False
    aa_count = sum(1 for c in upper if c in aa_only)
    return aa_count / len(upper) > (1.0 - threshold)


def has_nontrivial_branch_lengths(newick: str) -> bool:
    """Check if a Newick string contains any non-zero branch length."""
    import re
    lengths = re.findall(r":([0-9.eE+-]+)", newick)
    return any(float(x) > 0 for x in lengths if x)


def pairwise_swd_matrix(
    residue_clouds: list[np.ndarray],
    n_projections: int = 500,
    n_quantiles: int = 100,
    seed: int = 42,
) -> np.ndarray:
    """Compute NxN sliced Wasserstein distance matrix from per-residue embeddings.

    Fully vectorized: projects all clouds onto random directions, evaluates
    empirical quantile functions at fixed points, then computes L1 distances.
    No Python loops over projections or quantile points.
    """
    rng = np.random.default_rng(seed)
    D = residue_clouds[0].shape[1]
    N = len(residue_clouds)

    # Random unit vectors for projection
    projections = rng.standard_normal((n_projections, D)).astype(np.float32)
    projections /= np.linalg.norm(projections, axis=1, keepdims=True)

    q_points = np.linspace(0, 1, n_quantiles)

    # Precompute quantile representations for each cloud: (N, n_quantiles, n_proj)
    quantile_reps = np.empty((N, n_quantiles, n_projections), dtype=np.float32)
    for i in range(N):
        proj = residue_clouds[i] @ projections.T  # (L_i, n_proj)
        quantile_reps[i] = np.quantile(proj, q_points, axis=0)  # (n_quantiles, n_proj)

    # Pairwise L1 distances between quantile representations
    dist = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        # Broadcast: (1, n_quantiles, n_proj) vs (N-i-1, n_quantiles, n_proj)
        diffs = np.abs(quantile_reps[i] - quantile_reps[i + 1 :])  # (N-i-1, n_q, n_proj)
        d = diffs.mean(axis=(1, 2))  # (N-i-1,)
        dist[i, i + 1 :] = d
        dist[i + 1 :, i] = d

    return dist


def extract_residue_embeddings(
    records: list[tuple[str, str]],
    model: torch.nn.Module,
    alphabet: object,
    batch_converter: object,
    repr_layer: int,
    device: torch.device,
    batch_size: int = 4,
    max_seq_len: int = 1022,
) -> list[np.ndarray]:
    """Run ESM-2 and return per-residue embeddings for each sequence.

    Returns list of (L_i, D) arrays, one per sequence, in original order.
    """
    results_list: list[tuple[int, np.ndarray]] = []

    indexed = list(enumerate(records))
    indexed.sort(key=lambda x: len(x[1][1]))

    for batch_start in range(0, len(indexed), batch_size):
        batch_items = indexed[batch_start : batch_start + batch_size]
        batch_data = []
        clean_lens = []
        for _, (label, seq) in batch_items:
            clean = seq.replace("-", "").replace(".", "").replace("*", "")
            if len(clean) > max_seq_len:
                clean = clean[:max_seq_len]
            batch_data.append((label, clean))
            clean_lens.append(len(clean))

        _, _, batch_tokens = batch_converter(batch_data)
        batch_tokens = batch_tokens.to(device)

        with torch.no_grad():
            out = model(batch_tokens, repr_layers=[repr_layer])
        reps = out["representations"][repr_layer]  # (B, L, D)

        for i, (orig_idx, _) in enumerate(batch_items):
            cl = clean_lens[i]
            residue_reps = reps[i, 1 : 1 + cl].cpu().numpy().astype(np.float32)
            results_list.append((orig_idx, residue_reps))

    results_list.sort(key=lambda x: x[0])
    return [r for _, r in results_list]


def pool_mean_std(clouds: list[np.ndarray]) -> np.ndarray:
    """Pool to [mean, std] → (N, 2D)."""
    vecs = []
    for cloud in clouds:
        mean = cloud.mean(axis=0)
        std = cloud.std(axis=0)
        vecs.append(np.concatenate([mean, std]))
    return np.array(vecs, dtype=np.float32)


def pool_quantile(clouds: list[np.ndarray]) -> np.ndarray:
    """Pool to [p5, p25, p50, p75, p95] per dim → (N, 5D)."""
    quantiles = [5, 25, 50, 75, 95]
    vecs = []
    for cloud in clouds:
        parts = [np.percentile(cloud, q, axis=0) for q in quantiles]
        vecs.append(np.concatenate(parts))
    return np.array(vecs, dtype=np.float32)


def save_npz(out_path: Path, embeddings: np.ndarray, newick: str,
             labels: list[str], family_id: str,
             swd_distances: np.ndarray | None = None) -> None:
    data = dict(
        embeddings=embeddings,
        reference_tree_newick=newick,
        labels=np.array(labels),
        family_id=family_id,
    )
    if swd_distances is not None:
        data["precomputed_distances"] = swd_distances
    np.savez(out_path, **data)


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed goldtree families with ESM-2 (multi-strategy)")
    parser.add_argument("--processed-root", type=str, default="data/goldtrees/processed")
    parser.add_argument("--out-dir", type=str, default="data/benchmark_multi")
    parser.add_argument("--source", type=str, default="treefam", help="treefam, treebase, or all")
    parser.add_argument("--model", type=str, default="esm2_t33_650M_UR50D")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max-families", type=int, default=0, help="0 = all")
    parser.add_argument("--n-projections", type=int, default=500)
    args = parser.parse_args()

    out_base = Path(args.out_dir)
    out_mean_std = out_base / "mean_std"
    out_quantile = out_base / "quantile"
    out_swd = out_base / "swd"
    for d in [out_mean_std, out_quantile, out_swd]:
        d.mkdir(parents=True, exist_ok=True)

    # Resolve device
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
    model = model.eval().to(device)
    embed_dim = model.embed_dim
    print(f"Model: {embed_dim}D, {repr_layer} layers")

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

        # One GPU pass → per-residue embeddings
        clouds = extract_residue_embeddings(
            records, model, alphabet, batch_converter,
            repr_layer, device, batch_size=args.batch_size,
        )
        labels = [label for label, _ in records]
        safe_id = dsid.replace(":", "_").replace("/", "_")

        # Strategy 1: mean_std
        emb_ms = pool_mean_std(clouds)
        save_npz(out_mean_std / f"{safe_id}.npz", emb_ms, newick, labels, safe_id)

        # Strategy 2: quantile
        emb_q = pool_quantile(clouds)
        save_npz(out_quantile / f"{safe_id}.npz", emb_q, newick, labels, safe_id)

        # Strategy 3: sliced Wasserstein distances
        swd_mat = pairwise_swd_matrix(clouds, n_projections=args.n_projections)
        # For SWD, embeddings field is a dummy (mean-pool) since distance is precomputed
        emb_mean = np.array([c.mean(axis=0) for c in clouds], dtype=np.float32)
        save_npz(out_swd / f"{safe_id}.npz", emb_mean, newick, labels, safe_id,
                 swd_distances=swd_mat)

        # Free memory
        del clouds, emb_ms, emb_q, swd_mat, emb_mean
        embedded += 1

    print(f"\nDone: {embedded} families × 3 strategies, {skipped} skipped")
    print(f"Output: {out_base}/{{mean_std,quantile,swd}}/")


if __name__ == "__main__":
    main()
