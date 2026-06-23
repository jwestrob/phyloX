# Goldtrees Dataset Notes

This directory contains the real-reference phylogeny benchmark data that earlier agents called the `goldtrees` regime.

## What is here

Two sources are installed:

- `TreeFam`
  - raw archive: `data/goldtrees/raw/treefam/treefam.pkl`
  - source URL: `https://dataverse.harvard.edu/api/access/datafile/11564365`
- `TreeBASE`
  - raw archive: `data/goldtrees/raw/treebase/treebase.zip`
  - unpacked under: `data/goldtrees/raw/treebase/treebase_benchmark/`
  - source URL: `https://dataverse.harvard.edu/api/access/datafile/11564367`

Download metadata is recorded in:

- `data/goldtrees/fetch_manifest.json`

## Current processed coverage

As of this reinstall:

- `TreeFam`: `100` processed families
- `TreeBASE`: `200` processed datasets

Processed-ingest manifests:

- `data/goldtrees/processed/treefam/ingest_manifest.json`
- `data/goldtrees/processed/treebase/ingest_manifest.json`

## Processed layout

Each processed dataset lives at:

- `data/goldtrees/processed/treefam/<family_id>/`
- `data/goldtrees/processed/treebase/<dataset_id>/`

Each directory contains:

- `seqs.faa`: canonicalized FASTA used for embedding/inference
- `ref.nwk`: reference tree pruned to the labels present after canonicalization
- `meta.json`: source paths and basic counts

## Dataset IDs

Registry-facing dataset IDs are:

- `treefam:<family_id>`
- `treebase:<dataset_id>`

Examples:

- `treefam:TF101032`
- `treebase:TB2:S10007_processed_tree`

Important: TreeBASE dataset IDs currently come from the tree-file stem, so they retain the `_processed_tree` suffix.

## How to access from code

Use:

- `src/phylox/goldtree_registry.py`

Primary helpers:

- `list_goldtree_datasets(processed_root, source="all")`
- `get_goldtree_dataset(processed_root, dataset_id)`

Minimal example:

```python
from pathlib import Path
from phylox.goldtree_registry import list_goldtree_datasets, get_goldtree_dataset

processed_root = Path("data/goldtrees/processed")
dataset_ids = list_goldtree_datasets(processed_root, source="all")
dataset = get_goldtree_dataset(processed_root, dataset_ids[0])

print(dataset.dataset_id)
print(dataset.fasta_path)
print(dataset.reference_newick_path)
```

## How the processed data was built

Fetch tool:

- `src/phylox/tools/fetch_goldtrees.py`

Ingest tools:

- `src/phylox/datasets/treefam_ingest.py`
- `src/phylox/datasets/treebase_ingest.py`

Shared parsing/canonicalization utilities:

- `src/phylox/datasets/common.py`

Rebuild commands:

```bash
PYTHONPATH=src python -m phylox.tools.fetch_goldtrees \
  --out-dir data/goldtrees \
  --download treefam,treebase

PYTHONPATH=src python -m phylox.datasets.treefam_ingest \
  --treefam-pkl data/goldtrees/raw/treefam/treefam.pkl \
  --out-dir data/goldtrees/processed/treefam \
  --max-families 100 \
  --min-taxa 10 \
  --max-taxa 250 \
  --max-seq-len 3000 \
  --seed 0

PYTHONPATH=src python -m phylox.datasets.treebase_ingest \
  --treebase-dir data/goldtrees/raw/treebase \
  --out-dir data/goldtrees/processed/treebase \
  --max-datasets 200 \
  --min-taxa 10 \
  --max-taxa 500 \
  --seed 0
```

## Canonicalization contract

Processed labels are deterministic and sanitized before matching:

- whitespace becomes `_`
- `/` and `|` become `_`
- only `[A-Za-z0-9_.:-]` are preserved directly; other characters become `_`

Processed trees are pruned to the intersection of:

- canonicalized FASTA labels
- canonicalized reference-tree leaf labels

Unary nodes introduced by pruning are collapsed. Branch lengths on collapsed paths are summed.

## Reference-tree properties

- Branch lengths are preserved in `ref.nwk` where present in the raw source.
- `TreeBASE` processed refs currently look clean and length-bearing.
- `TreeFam` processed refs also retain lengths when a family is successfully ingested.

## Known caveats

### TreeFam is only partially recovered

The raw `tree_newick` field in the TreeFam pickle is not consistently a clean Newick string. Many entries are wrapped in record text like:

- leading `SEQ ...` lines
- trailing `//`

That wrapper is now stripped, but some families still fail because certain raw labels contain embedded `:` characters that collide with Newick branch-length syntax, for example:

- `PAC:15714004`
- `SPBP16F5.02.1:pep`

Those families are skipped today rather than heuristically rewriting the raw labels.

Implication:

- TreeBASE is the more reliable source right now.
- TreeFam is usable, but current coverage is incomplete and biased toward easier-to-parse families.

### TreeBASE naming is exact, not pretty

TreeBASE pairing works by matching sequence and tree stems after normalizing suffixes such as:

- `_processed`
- `_processed_tree`

The resulting processed dataset IDs still keep the tree stem, e.g. `TB2:S10007_processed_tree`.

### This is a benchmark/reference dataset, not training data

Use `ref.nwk` as the evaluation target. Do not use the reference tree structure in search heuristics, gating, or acceptance criteria.

## Recommended use

If you need a dependable real-tree benchmark subset quickly:

1. Start with `TreeBASE`.
2. Treat `TreeFam` as optional extra coverage.
3. Use the processed FASTA and `ref.nwk` directly.
4. Compare against reference only at evaluation time.

## Validation

Dataset-ingest coverage and core utilities are covered by:

- `tests/test_goldtree_ingest_utils.py`

Current passing status at reinstall time:

- `4 passed`
