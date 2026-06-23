from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GoldTreeDataset:
    dataset_id: str
    source: str
    fasta_path: Path
    reference_newick_path: Path


def list_goldtree_datasets(processed_root: str | Path, source: str = "all") -> list[str]:
    root = Path(processed_root)
    if not root.exists():
        return []

    wanted = str(source).strip().lower()
    allowed = {"treefam", "treebase"} if wanted == "all" else {wanted}
    out: list[str] = []
    for src in sorted(allowed):
        src_root = root / src
        if not src_root.exists():
            continue
        for child in sorted(p for p in src_root.iterdir() if p.is_dir()):
            if (child / "seqs.faa").exists() and (child / "ref.nwk").exists():
                out.append(f"{src}:{child.name}")
    return out


def get_goldtree_dataset(processed_root: str | Path, dataset_id: str) -> GoldTreeDataset:
    if ":" not in dataset_id:
        raise ValueError("dataset_id must look like 'treefam:<id>' or 'treebase:<id>'")
    source, raw_id = dataset_id.split(":", 1)
    base = Path(processed_root) / source / raw_id
    fasta = base / "seqs.faa"
    ref = base / "ref.nwk"
    if not fasta.exists() or not ref.exists():
        raise FileNotFoundError(f"missing processed goldtree dataset artifacts for '{dataset_id}'")
    return GoldTreeDataset(
        dataset_id=dataset_id,
        source=source,
        fasta_path=fasta,
        reference_newick_path=ref,
    )
