from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Iterable

from .common import (
    FastaRecord,
    canonicalize_label,
    canonicalize_newick_leaf_labels,
    list_newick_leaf_labels,
    prune_newick_to_labels,
    write_fasta,
)


def _extract_newick_fragment(raw_tree: str) -> str:
    text = str(raw_tree).strip()
    start = text.find("(")
    if start < 0:
        raise ValueError("no Newick opening parenthesis found")
    end = text.find(";", start)
    if end < 0:
        raise ValueError("no terminating semicolon found")
    return text[start : end + 1]


def _coerce_sequence_entry(item: object) -> tuple[str, str] | None:
    if isinstance(item, dict):
        label = item.get("id") or item.get("name") or item.get("label") or item.get("taxon")
        seq = item.get("sequence") or item.get("seq")
        if label is None or seq is None:
            return None
        return str(label), str(seq)
    if isinstance(item, (tuple, list)) and len(item) >= 2:
        return str(item[0]), str(item[1])
    return None


def _extract_sequences(raw: object) -> list[FastaRecord]:
    records: list[FastaRecord] = []
    if isinstance(raw, dict):
        items = raw.items()
    elif isinstance(raw, (list, tuple)):
        items = raw
    else:
        return records

    for entry in items:
        if isinstance(raw, dict):
            label, seq = entry
            label_s = str(label)
            seq_s = str(seq["sequence"] if isinstance(seq, dict) and "sequence" in seq else seq)
        else:
            coerced = _coerce_sequence_entry(entry)
            if coerced is None:
                continue
            label_s, seq_s = coerced
        canon = canonicalize_label(label_s)
        if not seq_s:
            continue
        records.append(FastaRecord(label=canon, sequence=seq_s))
    deduped: dict[str, FastaRecord] = {}
    for rec in records:
        deduped[rec.label] = rec
    return [deduped[key] for key in sorted(deduped)]


def _family_records(payload: object) -> Iterable[tuple[str, object, str]]:
    if isinstance(payload, dict):
        if "families" in payload and isinstance(payload["families"], (list, tuple)):
            for idx, item in enumerate(payload["families"]):
                yield from _family_records({f"family_{idx:06d}": item})
            return
        for key, value in payload.items():
            if isinstance(value, dict):
                seqs = value.get("sequences") or value.get("seqs")
                tree = value.get("tree_newick") or value.get("tree") or value.get("newick")
                if seqs is not None and tree is not None:
                    yield str(key), seqs, str(tree)
            elif isinstance(value, (list, tuple)) and len(value) >= 2:
                maybe_tree = value[1]
                if isinstance(maybe_tree, str) and maybe_tree.strip().endswith(";"):
                    yield str(key), value[0], maybe_tree
    elif isinstance(payload, (list, tuple)):
        for idx, item in enumerate(payload):
            family_id = f"family_{idx:06d}"
            if isinstance(item, dict):
                seqs = item.get("sequences") or item.get("seqs")
                tree = item.get("tree_newick") or item.get("tree") or item.get("newick")
                family_id = str(item.get("family_id") or item.get("id") or family_id)
                if seqs is not None and tree is not None:
                    yield family_id, seqs, str(tree)


def ingest_treefam(
    treefam_pkl: Path,
    out_dir: Path,
    max_families: int,
    min_taxa: int,
    max_taxa: int,
    max_seq_len: int,
) -> dict[str, object]:
    payload = pickle.loads(treefam_pkl.read_bytes())
    out_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    skipped: list[dict[str, object]] = []
    for family_id, raw_seqs, raw_tree in _family_records(payload):
        seq_records = _extract_sequences(raw_seqs)
        if len(seq_records) < min_taxa:
            skipped.append({"family_id": family_id, "reason": "too_few_sequences"})
            continue
        if any(len(rec.sequence) > max_seq_len for rec in seq_records):
            skipped.append({"family_id": family_id, "reason": "sequence_too_long"})
            continue

        try:
            tree_fragment = _extract_newick_fragment(str(raw_tree))
            tree_canon, _ = canonicalize_newick_leaf_labels(tree_fragment)
            tree_labels = set(list_newick_leaf_labels(tree_canon))
        except Exception as exc:
            skipped.append({"family_id": family_id, "reason": f"tree_parse_failed:{exc}"})
            continue

        seq_map = {rec.label: rec for rec in seq_records}
        common = sorted(tree_labels & set(seq_map))
        if len(common) < min_taxa:
            skipped.append({"family_id": family_id, "reason": "leaf_intersection_below_threshold"})
            continue
        if len(common) > max_taxa:
            skipped.append({"family_id": family_id, "reason": "too_many_taxa"})
            continue

        try:
            pruned_tree = prune_newick_to_labels(tree_canon, set(common))
        except Exception as exc:
            skipped.append({"family_id": family_id, "reason": f"tree_prune_failed:{exc}"})
            continue

        family_dir = out_dir / family_id
        family_dir.mkdir(parents=True, exist_ok=True)
        write_fasta([seq_map[label] for label in common], family_dir / "seqs.faa")
        (family_dir / "ref.nwk").write_text(pruned_tree.strip() + "\n", encoding="utf-8")
        (family_dir / "meta.json").write_text(
            json.dumps(
                {
                    "family_id": family_id,
                    "n_sequences_raw": len(seq_records),
                    "n_taxa_written": len(common),
                    "source_pickle": str(treefam_pkl),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        written += 1
        if written >= max_families:
            break

    manifest = {
        "treefam_pkl": str(treefam_pkl),
        "out_dir": str(out_dir),
        "written_families": int(written),
        "skipped": skipped,
    }
    (out_dir / "ingest_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="phylox-treefam-ingest",
        description="Convert the TreeFam pickle dump into one FASTA + one reference tree per family.",
    )
    parser.add_argument("--treefam-pkl", required=True)
    parser.add_argument("--out-dir", default="data/goldtrees/processed/treefam")
    parser.add_argument("--max-families", type=int, default=100)
    parser.add_argument("--min-taxa", type=int, default=10)
    parser.add_argument("--max-taxa", type=int, default=250)
    parser.add_argument("--max-seq-len", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    _ = int(args.seed)
    payload = ingest_treefam(
        treefam_pkl=Path(args.treefam_pkl),
        out_dir=Path(args.out_dir),
        max_families=int(args.max_families),
        min_taxa=int(args.min_taxa),
        max_taxa=int(args.max_taxa),
        max_seq_len=int(args.max_seq_len),
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
