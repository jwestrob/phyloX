# H200 Hidden-State Embedding Generation Recipe

This runbook prepares the missing Phase 1 input: Ensembl Compara taxon-by-ESM
hidden-state artifacts that satisfy `docs/embedding_artifact_contract.md`.

Do not run this as part of the default local workflow. The local machine should
only validate artifacts and run small smoke tests.

## Inputs

For each selected Ensembl family, the remote job needs:

- `data/ensembl_compara/families/<family_id>/seqs.faa`
- `data/ensembl_compara/families/<family_id>/ref_tree.nwk` for provenance and
  optional label checks
- selected candidate treefiles already present locally, for example
  `iqtree.treefile`, `iqtree_c20.treefile`, `iqtree_esm20.treefile`

Start with a small pilot set, not the full local directory:

```text
EC018323
EC023159
EC023965
EC018129
EC013796
```

Those families were observed locally to have candidate tree artifacts and
parseable sequence likelihoods.

## Required Output

Write one `.npz` artifact per family:

```text
data/ensembl_compara/hidden_state_artifacts/<family_id>.npz
```

Each artifact must include:

- `embeddings`: `(n_taxa, n_dims)` numeric hidden-state matrix
- `labels`: sequence/taxon labels in the same identity space as candidate trees
- `mask`: boolean matrix with the same shape as `embeddings`
- `dim_to_partition`: optional 1D integer array with length `n_dims`
- `model_name`: scalar string
- `layer`: scalar non-negative integer
- `representation`: scalar string equal to `hidden_state`
- `family_id`: scalar string
- `metadata_json`: JSON object string with provenance

Suggested provenance keys:

```json
{
  "source_fasta": "data/ensembl_compara/families/EC018323/seqs.faa",
  "model_name": "esm2_t33_650M_UR50D",
  "layer": 33,
  "pooling": "mean_hidden_state_per_taxon",
  "device": "H200",
  "command": "...",
  "created_utc": "...",
  "code_ref": "..."
}
```

If the artifact stores one vector per taxon by mean-pooling per-residue hidden
states, keep `representation="hidden_state"` only when the vector is intended
as the continuous trait used by Phase 1. Do not relabel legacy benchmark
mean+std, quantile, or SWD artifacts as hidden-state artifacts.

## Remote Generation Sketch

The exact model-loading command depends on the remote environment, but the job
should perform these steps:

1. Read FASTA records without changing labels.
2. Run the selected ESM model and layer.
3. Convert each sequence to one taxon-level hidden-state vector with the chosen
   pooling rule.
4. Write `embeddings`, `labels`, `mask`, metadata, and provenance.
5. Copy the `.npz` artifacts back to the local expected directory.

Keep model/layer/pooling fixed within a pilot run. Mixed settings should go to
separate output directories.

## Local Validation After Copyback

From the local repo:

```bash
python - <<'PY'
from pathlib import Path
from khopesh.embedding_artifacts import load_embedding_artifact

root = Path("data/ensembl_compara/hidden_state_artifacts")
for path in sorted(root.glob("*.npz")):
    artifact = load_embedding_artifact(path)
    print(path.name, artifact.n_taxa, artifact.n_dims, artifact.model_name, artifact.layer)
PY
```

Then run label/candidate preflight on the same pilot families before reranking.
Example:

```bash
python - <<'PY'
from pathlib import Path
from khopesh.candidate_discovery import discover_family_candidates
from khopesh.embedding_artifacts import load_embedding_artifact
from khopesh.rogue_diagnostics import diagnose_taxon_mismatch
from khopesh.tree import read_labeled_newick

families = Path("data/ensembl_compara/families")
artifacts = Path("data/ensembl_compara/hidden_state_artifacts")
for artifact_path in sorted(artifacts.glob("*.npz")):
    artifact = load_embedding_artifact(artifact_path)
    discovered = discover_family_candidates(families / artifact_path.stem)
    for candidate in discovered.candidates:
        tree = read_labeled_newick(candidate.treefile)
        diagnostic = diagnose_taxon_mismatch(artifact.labels, tree.taxon_labels)
        print(artifact_path.stem, candidate.prefix, diagnostic.status)
PY
```

Only after validation passes should you run:

```bash
python -m khopesh.cli rerank \
  --families-root data/ensembl_compara/families \
  --embedding-artifacts-dir data/ensembl_compara/hidden_state_artifacts \
  --out-csv results/khopesh_phase1_pilot/rerank.csv \
  --out-json results/khopesh_phase1_pilot/rerank.json \
  --alpha 1.0 \
  --sigma2 0.1 \
  --embedding-weight 1.0
```

Record the command, code ref, model, layer, pooling rule, and artifact directory
with any result table.
