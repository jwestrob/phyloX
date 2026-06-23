from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import (
    FastaRecord,
    canonicalize_label,
    canonicalize_newick_leaf_labels,
    list_newick_leaf_labels,
    prune_newick_to_labels,
    read_fasta,
    write_fasta,
)


_SEQ_SUFFIXES = {".fa", ".faa", ".fasta", ".fas", ".fst", ".fna", ".txt"}
_TREE_SUFFIXES = {".nwk", ".newick", ".tree", ".tre", ".txt", ".nh"}


def _normalized_stem(path: Path) -> str:
    stem = path.stem
    for suffix in (
        "_processed_tree",
        "_processed",
        "_sequences",
        "_sequence",
        "_seqs",
        "_seq",
        "_trees",
        "_tree",
        "_ref",
    ):
        if stem.lower().endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return stem.lower()


def _find_candidate_dirs(treebase_dir: Path) -> tuple[list[Path], list[Path]]:
    seq_dirs = sorted(p for p in treebase_dir.rglob("*") if p.is_dir() and p.name.lower() == "sequences")
    tree_dirs = sorted(p for p in treebase_dir.rglob("*") if p.is_dir() and p.name.lower() == "trees")
    if not seq_dirs or not tree_dirs:
        raise FileNotFoundError("expected unpacked treebase directories containing 'sequences/' and 'trees/'")
    return seq_dirs, tree_dirs


def _collect_files(root_dirs: list[Path], suffixes: set[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for root in root_dirs:
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix.lower() not in suffixes:
                continue
            out.setdefault(_normalized_stem(path), path)
    return out


def ingest_treebase(
    treebase_dir: Path,
    out_dir: Path,
    max_datasets: int,
    min_taxa: int,
    max_taxa: int,
) -> dict[str, object]:
    seq_dirs, tree_dirs = _find_candidate_dirs(treebase_dir)
    seq_files = _collect_files(seq_dirs, _SEQ_SUFFIXES)
    tree_files = _collect_files(tree_dirs, _TREE_SUFFIXES)
    shared = sorted(set(seq_files) & set(tree_files))

    out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    skipped: list[dict[str, object]] = []

    for key in shared:
        seq_path = seq_files[key]
        tree_path = tree_files[key]
        dataset_id = tree_path.stem

        seq_records_raw = read_fasta(seq_path)
        seq_map: dict[str, FastaRecord] = {}
        for rec in seq_records_raw:
            canon = canonicalize_label(rec.label)
            seq_map[canon] = FastaRecord(label=canon, sequence=rec.sequence)
        if len(seq_map) < min_taxa:
            skipped.append({"dataset_id": dataset_id, "reason": "too_few_sequences"})
            continue

        raw_tree = tree_path.read_text(encoding="utf-8", errors="replace").strip()
        try:
            tree_canon, _ = canonicalize_newick_leaf_labels(raw_tree)
            tree_labels = set(list_newick_leaf_labels(tree_canon))
        except Exception as exc:
            skipped.append({"dataset_id": dataset_id, "reason": f"tree_parse_failed:{exc}"})
            continue

        common = sorted(tree_labels & set(seq_map))
        if len(common) < min_taxa:
            skipped.append({"dataset_id": dataset_id, "reason": "leaf_intersection_below_threshold"})
            continue
        if len(common) > max_taxa:
            skipped.append({"dataset_id": dataset_id, "reason": "too_many_taxa"})
            continue

        try:
            pruned_tree = prune_newick_to_labels(tree_canon, set(common))
        except Exception as exc:
            skipped.append({"dataset_id": dataset_id, "reason": f"tree_prune_failed:{exc}"})
            continue

        dataset_dir = out_dir / dataset_id
        dataset_dir.mkdir(parents=True, exist_ok=True)
        write_fasta([seq_map[label] for label in common], dataset_dir / "seqs.faa")
        (dataset_dir / "ref.nwk").write_text(pruned_tree.strip() + "\n", encoding="utf-8")
        (dataset_dir / "meta.json").write_text(
            json.dumps(
                {
                    "dataset_id": dataset_id,
                    "sequence_path": str(seq_path),
                    "tree_path": str(tree_path),
                    "n_sequences_raw": len(seq_records_raw),
                    "n_taxa_written": len(common),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        written += 1
        if written >= max_datasets:
            break

    manifest = {
        "treebase_dir": str(treebase_dir),
        "out_dir": str(out_dir),
        "candidate_pairs": len(shared),
        "written_datasets": int(written),
        "skipped": skipped,
    }
    (out_dir / "ingest_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="phylox-treebase-ingest",
        description="Convert unpacked TreeBASE sequences/trees directories into one FASTA + one reference tree per dataset.",
    )
    parser.add_argument("--treebase-dir", required=True)
    parser.add_argument("--out-dir", default="data/goldtrees/processed/treebase")
    parser.add_argument("--max-datasets", type=int, default=200)
    parser.add_argument("--min-taxa", type=int, default=10)
    parser.add_argument("--max-taxa", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    _ = int(args.seed)
    payload = ingest_treebase(
        treebase_dir=Path(args.treebase_dir),
        out_dir=Path(args.out_dir),
        max_datasets=int(args.max_datasets),
        min_taxa=int(args.min_taxa),
        max_taxa=int(args.max_taxa),
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
