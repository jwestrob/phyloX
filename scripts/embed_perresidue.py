"""Embed all TreeFam families and save per-residue embeddings to disk."""
import sys, time, numpy as np, torch
sys.path.insert(0, "src")

from khopesh.tools.embed_goldtrees import parse_fasta, extract_residue_embeddings, is_protein, has_nontrivial_branch_lengths
from khopesh.goldtree_registry import get_goldtree_dataset, list_goldtree_datasets
from pathlib import Path

T0 = time.time()
def log(msg): print(f"[{time.time()-T0:6.1f}s] {msg}", flush=True)

out_dir = Path("data/perresidue_650m")
out_dir.mkdir(parents=True, exist_ok=True)

log("Loading ESM-2 650M...")
model, alphabet = torch.hub.load("facebookresearch/esm:main", "esm2_t33_650M_UR50D")
batch_converter = alphabet.get_batch_converter()
model = model.eval().to("mps")
log("Model loaded")

dataset_ids = list_goldtree_datasets("data/goldtrees/processed", source="treefam")
log(f"{len(dataset_ids)} families")

for idx, dsid in enumerate(dataset_ids):
    ds = get_goldtree_dataset("data/goldtrees/processed", dsid)
    records = parse_fasta(ds.fasta_path)
    n = len(records)
    if n < 4: continue
    if not all(is_protein(s) for _, s in records[:5]): continue
    newick = ds.reference_newick_path.read_text().strip()
    if not has_nontrivial_branch_lengths(newick): continue

    safe_id = dsid.replace(":", "_")
    out_path = out_dir / f"{safe_id}.npz"
    if out_path.exists():
        log(f"[{idx+1:3d}/100] {safe_id} — cached")
        continue

    t0 = time.time()
    clouds = extract_residue_embeddings(
        records, model, alphabet, batch_converter, 33,
        torch.device("mps"), batch_size=4,
    )
    labels = [l for l, _ in records]

    # Save per-residue as object array + metadata
    np.savez(
        out_path,
        per_residue=np.array(clouds, dtype=object),
        labels=np.array(labels),
        reference_tree_newick=newick,
        family_id=safe_id,
    )
    log(f"[{idx+1:3d}/100] {safe_id} n={n:>3} ({time.time()-t0:.1f}s)")
    del clouds

log(f"Done. {len(list(out_dir.glob('*.npz')))} files in {out_dir}")
