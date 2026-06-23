"""Parse Ensembl Compara protein_trees.emf.gz into individual gene families.

Extracts: tree (Newick), sequence IDs, species, gene names.
Filters to families with 10-100 sequences.
Saves to data/ensembl_compara/families/
"""
import gzip
import json
import sys
import time
from pathlib import Path

T0 = time.time()
def log(msg): print(f"[{time.time()-T0:5.1f}s] {msg}", flush=True)

emf_path = "data/ensembl_compara/protein_trees.emf.gz"
out_dir = Path("data/ensembl_compara/families")
out_dir.mkdir(parents=True, exist_ok=True)

log("Parsing Ensembl Compara EMF...")

families = []
current_seqs = []
current_tree = None
family_idx = 0
kept = 0

with gzip.open(emf_path, "rt") as f:
    for line in f:
        line = line.strip()
        if line.startswith("SEQ "):
            parts = line.split()
            # SEQ species protein_id chrom start end strand gene_id gene_name
            seq_info = {
                "species": parts[1],
                "protein_id": parts[2],
                "gene_id": parts[7] if len(parts) > 7 else "NULL",
                "gene_name": parts[8] if len(parts) > 8 else "NULL",
            }
            current_seqs.append(seq_info)
        elif line == "DATA":
            # Next line(s) are the Newick tree
            tree_lines = []
            for tree_line in f:
                tree_line = tree_line.strip()
                if tree_line == "//":
                    break
                tree_lines.append(tree_line)
            current_tree = "".join(tree_lines)

            # Process this family
            family_idx += 1
            n = len(current_seqs)

            if 10 <= n <= 100 and current_tree:
                fam_id = f"EC{family_idx:06d}"
                fam_dir = out_dir / fam_id
                fam_dir.mkdir(exist_ok=True)

                # Save tree
                (fam_dir / "ref_tree.nwk").write_text(current_tree + "\n")

                # Save metadata
                species_set = sorted(set(s["species"] for s in current_seqs))
                gene_names = sorted(set(s["gene_name"] for s in current_seqs if s["gene_name"] != "NULL"))
                meta = {
                    "family_id": fam_id,
                    "emf_index": family_idx,
                    "n_seqs": n,
                    "n_species": len(species_set),
                    "species": species_set,
                    "gene_names": gene_names[:5],
                    "protein_ids": [s["protein_id"] for s in current_seqs],
                }
                (fam_dir / "metadata.json").write_text(json.dumps(meta, indent=2))

                kept += 1
                if kept % 500 == 0:
                    log(f"  Parsed {family_idx} families, kept {kept} (10-100 seqs)")

            # Reset
            current_seqs = []
            current_tree = None

log(f"Done: {family_idx} total families, {kept} kept (10-100 seqs)")
log(f"Saved to {out_dir}")

# Summary stats
import numpy as np
sizes = []
for fam_dir in sorted(out_dir.iterdir()):
    meta_path = fam_dir / "metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        sizes.append(meta["n_seqs"])

sizes = np.array(sizes)
log(f"\nSize distribution:")
log(f"  10-20: {((sizes >= 10) & (sizes < 20)).sum()}")
log(f"  20-50: {((sizes >= 20) & (sizes < 50)).sum()}")
log(f"  50-100: {((sizes >= 50) & (sizes <= 100)).sum()}")
log(f"  Total: {len(sizes)}")
