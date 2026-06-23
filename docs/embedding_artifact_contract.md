# Embedding Artifact Contract

Khopesh Phase 1 uses taxon-by-ESM hidden-state embeddings as continuous
evolutionary traits. This contract is intentionally stricter than the legacy
benchmark `.npz` files that store pooled embeddings or precomputed distances.

## File Format

Artifacts are `.npz` files loaded with `khopesh.embedding_artifacts`.

Required keys:

- `embeddings`: numeric 2D array with shape `(n_taxa, n_dims)`.
- `labels`: 1D string-like array with length `n_taxa`; labels must be unique.
- `mask`: boolean array with the same shape as `embeddings`; `True` means an
  observed trait value.
- `model_name`: non-empty scalar string, for example `esm2_t33_650M_UR50D`.
- `layer`: non-negative scalar integer for the hidden-state layer.
- `representation`: scalar string; must be `hidden_state`.

Optional keys:

- `dim_to_partition`: 1D integer array with length `n_dims`; defaults to all
  zeros when omitted.
- `family_id`: scalar string.
- `metadata_json`: JSON object encoded as a scalar string.
- `metadata`: Python dict object for local-only fixtures; prefer
  `metadata_json` for durable artifacts.

## Validation Rules

- The artifact is not accepted unless `representation == "hidden_state"`.
- Pooled vectors such as mean, mean+std, quantile, or SWD benchmark inputs do
  not satisfy this contract.
- Observed embedding values must be finite. Masked values are ignored by the
  finite-value check.
- No sequence likelihoods, candidate tree scores, or missing embeddings may be
  fabricated by this loader.

## Local Data Constraint

The local Ensembl Compara candidate-tree directories currently have sequence
likelihood and candidate-tree artifacts, but not saved 1280D taxon-by-hidden-
state ESM embeddings. TreeFam benchmark `.npz` files have pooled embeddings,
but not the same candidate-tree cloud. This contract exists so later reranking
code can detect that mismatch explicitly instead of treating pooled local files
as hidden-state artifacts.
