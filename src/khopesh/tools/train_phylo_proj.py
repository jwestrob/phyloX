"""Train a phylogenetic projection on ESM-2/ESM-C embeddings and evaluate."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from khopesh.cli import _parse_newick_simple
from khopesh.tree import pairwise_leaf_distances
from khopesh.embeddings import angular_distance_matrix
from khopesh.distance import neighbor_joining, repair_infinite_distances
from khopesh.metrics import rf_distance, sampled_quartet_agreement
from khopesh.mantel import mantel_test
from khopesh.geodesic import geodesic_distances
from khopesh.phylo_projection import train_phylo_projection


def load_families(input_dir: Path) -> list[dict]:
    """Load all .npz families, parse trees, compute patristic distances."""
    families = []
    for npz_path in sorted(input_dir.glob("*.npz")):
        data = np.load(npz_path, allow_pickle=True)
        embeddings = data["embeddings"].astype(np.float64)
        n_seqs = embeddings.shape[0]

        if "reference_tree_newick" in data:
            newick = str(data["reference_tree_newick"])
        elif "reference_newick" in data:
            newick = str(data["reference_newick"])
        else:
            continue

        ref_tree = _parse_newick_simple(newick, n_seqs)
        if ref_tree is None:
            continue

        patristic = pairwise_leaf_distances(ref_tree)
        families.append({
            "family_id": npz_path.stem,
            "embeddings": embeddings,
            "ref_tree": ref_tree,
            "patristic_dists": patristic,
            "n_seqs": n_seqs,
        })
    return families


def evaluate_projection(model, families, device="cpu", k_geo_values=[5, 10, 20]):
    """Evaluate a trained projection on families."""
    model.eval()
    results = []

    for fam in families:
        emb = fam["embeddings"]
        ref_tree = fam["ref_tree"]
        ref_dists = fam["patristic_dists"]
        n = fam["n_seqs"]

        # Project embeddings
        with torch.no_grad():
            z = model(torch.tensor(emb, dtype=torch.float32).to(device))
            z_np = z.cpu().numpy().astype(np.float64)

        D = angular_distance_matrix(z_np)

        row = {"family_id": fam["family_id"], "n_seqs": n}

        # Raw NJ
        try:
            D_rep = repair_infinite_distances(D) if np.any(~np.isfinite(D)) else D
            nj = neighbor_joining(D_rep)
            row["nrf_projected_nj"] = rf_distance(ref_tree, nj.tree, normalize=True)
            mr, _ = mantel_test(ref_dists, D, method="pearson")
            row["mantel_projected"] = mr
            row["quartet_projected"] = sampled_quartet_agreement(ref_tree, nj.tree, n_samples=5000)
        except Exception:
            row["nrf_projected_nj"] = 1.0
            row["mantel_projected"] = 0.0
            row["quartet_projected"] = 0.333

        # Geodesic NJ
        for k in k_geo_values:
            try:
                geo = geodesic_distances(D, k=k, symmetrize="union")
                if not geo.is_connected:
                    continue
                D_geo = geo.geodesic_distances
                D_geo_rep = repair_infinite_distances(D_geo) if np.any(~np.isfinite(D_geo)) else D_geo
                nj_geo = neighbor_joining(D_geo_rep)
                row[f"nrf_projected_geo_k{k}"] = rf_distance(ref_tree, nj_geo.tree, normalize=True)
            except Exception:
                pass

        results.append(row)

    return results


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=str, default="data/benchmark_input_650m")
    parser.add_argument("--output-dim", type=int, default=64)
    parser.add_argument("--n-quartets", type=int, default=3000)
    parser.add_argument("--n-epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--holdout", type=float, default=0.2)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--sweep-dims", action="store_true", help="Sweep output dimensions")
    args = parser.parse_args()

    print(f"Loading families from {args.input_dir}...")
    families = load_families(Path(args.input_dir))
    print(f"Loaded {len(families)} families")

    input_dim = families[0]["embeddings"].shape[1]

    if args.sweep_dims:
        dims_to_try = [8, 16, 32, 64, 128, 256]
    else:
        dims_to_try = [args.output_dim]

    for output_dim in dims_to_try:
        print(f"\n{'='*70}")
        print(f"Training projection: {input_dim}D -> {output_dim}D")
        print(f"{'='*70}")

        model, history = train_phylo_projection(
            families=families,
            input_dim=input_dim,
            output_dim=output_dim,
            n_quartets_per_family=args.n_quartets,
            holdout_fraction=args.holdout,
            n_epochs=args.n_epochs,
            lr=args.lr,
            device=args.device,
            verbose=True,
        )

        # Identify val families (same split as training)
        rng = np.random.default_rng(42)
        n_val = max(1, int(len(families) * args.holdout))
        indices = rng.permutation(len(families))
        val_idx = set(indices[:n_val].tolist())
        train_idx = set(indices[n_val:].tolist())

        val_families = [families[i] for i in sorted(val_idx)]
        train_families = [families[i] for i in sorted(train_idx)]

        print(f"\nEvaluating on {len(val_families)} held-out families...")
        val_results = evaluate_projection(model, val_families, device=args.device)

        print(f"Evaluating on {len(train_families)} train families...")
        train_results = evaluate_projection(model, train_families, device=args.device)

        for label, res_list in [("TRAIN", train_results), ("VAL", val_results)]:
            nrfs = [r["nrf_projected_nj"] for r in res_list]
            mantels = [r["mantel_projected"] for r in res_list]
            quartets = [r["quartet_projected"] for r in res_list]
            nrfs = np.array(nrfs)
            mantels = np.array(mantels)
            quartets = np.array(quartets)

            # Best geodesic
            geo_keys = [k for k in res_list[0].keys() if "geo" in k]
            if geo_keys:
                geo_nrfs = []
                for r in res_list:
                    geo_vals = [r[k] for k in geo_keys if k in r]
                    geo_nrfs.append(min(geo_vals) if geo_vals else 1.0)
                geo_nrfs = np.array(geo_nrfs)
            else:
                geo_nrfs = nrfs

            fam_lt1 = (np.minimum(nrfs, geo_nrfs) < 1.0).sum()
            print(f"\n  {label} ({len(res_list)} families, dim={output_dim}):")
            print(f"    Raw NJ:     mean nRF={nrfs.mean():.4f}  median={np.median(nrfs):.4f}  <1.0: {(nrfs<1.0).sum()}")
            print(f"    Best Geo:   mean nRF={geo_nrfs.mean():.4f}  <1.0: {(geo_nrfs<1.0).sum()}")
            print(f"    Mantel r:   mean={mantels.mean():.4f}")
            print(f"    Quartet:    mean={quartets.mean():.4f}  (random=0.333)")


if __name__ == "__main__":
    main()
