from __future__ import annotations

from dataclasses import dataclass, field
import re
from pathlib import Path
from collections.abc import Sequence


_SAFE_LABEL_CHARS = re.compile(r"[^A-Za-z0-9_.:-]+")
_UNDERSCORE_RUNS = re.compile(r"_+")
_WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class FastaRecord:
    label: str
    sequence: str


@dataclass
class NewickNode:
    name: str | None = None
    length: float | None = None
    children: list["NewickNode"] = field(default_factory=list)

    @property
    def is_leaf(self) -> bool:
        return not self.children


@dataclass(frozen=True)
class TaxonLabelComparison:
    expected_count: int
    observed_count: int
    shared: tuple[str, ...]
    missing: tuple[str, ...]
    extra: tuple[str, ...]
    duplicate_expected: tuple[str, ...]
    duplicate_observed: tuple[str, ...]

    @property
    def matches(self) -> bool:
        return not (
            self.missing
            or self.extra
            or self.duplicate_expected
            or self.duplicate_observed
        )


def canonicalize_label(label: str) -> str:
    text = _WHITESPACE.sub("_", str(label).strip())
    text = _SAFE_LABEL_CHARS.sub("_", text)
    text = _UNDERSCORE_RUNS.sub("_", text).strip("_")
    return text or "unnamed"


def _sorted_duplicates(labels: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for label in labels:
        if label in seen:
            duplicates.add(label)
        seen.add(label)
    return tuple(sorted(duplicates))


def compare_taxon_labels(
    expected_labels: Sequence[str],
    observed_labels: Sequence[str],
) -> TaxonLabelComparison:
    """Compare taxon labels with deterministic missing/extra reporting."""
    expected = [str(label) for label in expected_labels]
    observed = [str(label) for label in observed_labels]
    expected_set = set(expected)
    observed_set = set(observed)
    return TaxonLabelComparison(
        expected_count=len(expected),
        observed_count=len(observed),
        shared=tuple(sorted(expected_set & observed_set)),
        missing=tuple(sorted(expected_set - observed_set)),
        extra=tuple(sorted(observed_set - expected_set)),
        duplicate_expected=_sorted_duplicates(expected),
        duplicate_observed=_sorted_duplicates(observed),
    )


def read_fasta(path: str | Path) -> list[FastaRecord]:
    records: list[FastaRecord] = []
    label: str | None = None
    seq_parts: list[str] = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if label is not None:
                records.append(FastaRecord(label=label, sequence="".join(seq_parts)))
            label = line[1:].strip()
            seq_parts = []
            continue
        seq_parts.append(line)
    if label is not None:
        records.append(FastaRecord(label=label, sequence="".join(seq_parts)))
    return records


def write_fasta(records: list[FastaRecord], path: str | Path, width: int = 80) -> None:
    out: list[str] = []
    for record in records:
        out.append(f">{record.label}")
        seq = record.sequence.strip()
        for i in range(0, len(seq), max(int(width), 1)):
            out.append(seq[i : i + max(int(width), 1)])
    Path(path).write_text("\n".join(out) + "\n", encoding="utf-8")


def parse_newick(text: str) -> NewickNode:
    src = text.strip()
    if not src:
        raise ValueError("empty Newick string")
    if src.endswith(";"):
        src = src[:-1]
    idx = 0

    def skip_ws(i: int) -> int:
        while i < len(src) and src[i].isspace():
            i += 1
        return i

    def read_token(i: int) -> tuple[str | None, int]:
        i = skip_ws(i)
        if i >= len(src):
            return None, i
        if src[i] == "'":
            i += 1
            parts: list[str] = []
            while i < len(src):
                ch = src[i]
                if ch == "'":
                    if i + 1 < len(src) and src[i + 1] == "'":
                        parts.append("'")
                        i += 2
                        continue
                    i += 1
                    break
                parts.append(ch)
                i += 1
            return "".join(parts), i
        start = i
        while i < len(src) and src[i] not in ",():;":
            i += 1
        token = src[start:i].strip()
        return (token or None), i

    def read_length(i: int) -> tuple[float | None, int]:
        i = skip_ws(i)
        if i >= len(src) or src[i] != ":":
            return None, i
        i += 1
        start = i
        while i < len(src) and src[i] not in ",();":
            i += 1
        token = src[start:i].strip()
        if not token:
            return None, i
        return float(token), i

    def parse_node(i: int) -> tuple[NewickNode, int]:
        i = skip_ws(i)
        if i >= len(src):
            raise ValueError("unexpected end of Newick input")
        if src[i] == "(":
            i += 1
            children: list[NewickNode] = []
            while True:
                child, i = parse_node(i)
                children.append(child)
                i = skip_ws(i)
                if i >= len(src):
                    raise ValueError("unterminated internal node")
                if src[i] == ",":
                    i += 1
                    continue
                if src[i] == ")":
                    i += 1
                    break
                raise ValueError(f"unexpected character '{src[i]}' in Newick")
            name, i = read_token(i)
            length, i = read_length(i)
            return NewickNode(name=name, length=length, children=children), i
        name, i = read_token(i)
        if name is None:
            raise ValueError("leaf node is missing a label")
        length, i = read_length(i)
        return NewickNode(name=name, length=length), i

    root, idx = parse_node(idx)
    idx = skip_ws(idx)
    if idx != len(src):
        raise ValueError(f"unexpected trailing content in Newick: {src[idx:]!r}")
    root.length = None
    return root


def render_newick(node: NewickNode) -> str:
    def fmt_length(length: float | None) -> str:
        if length is None:
            return ""
        return f":{float(length):.10g}"

    def render(cur: NewickNode) -> str:
        name = cur.name or ""
        if cur.is_leaf:
            return f"{name}{fmt_length(cur.length)}"
        children = ",".join(render(child) for child in cur.children)
        return f"({children}){name}{fmt_length(cur.length)}"

    return render(node) + ";"


def list_newick_leaf_labels(text: str) -> list[str]:
    labels: list[str] = []

    def visit(node: NewickNode) -> None:
        if node.is_leaf:
            if node.name is None:
                raise ValueError("leaf label missing")
            labels.append(node.name)
            return
        for child in node.children:
            visit(child)

    visit(parse_newick(text))
    return labels


def canonicalize_newick_leaf_labels(text: str) -> tuple[str, dict[str, str]]:
    root = parse_newick(text)
    mapping: dict[str, str] = {}
    seen: set[str] = set()

    def visit(node: NewickNode) -> None:
        if node.is_leaf:
            assert node.name is not None
            canon = canonicalize_label(node.name)
            if canon in seen and mapping.get(node.name) != canon:
                raise ValueError(f"duplicate canonical Newick label '{canon}'")
            seen.add(canon)
            mapping[node.name] = canon
            node.name = canon
            return
        for child in node.children:
            visit(child)

    visit(root)
    return render_newick(root), mapping


def prune_newick_to_labels(text: str, keep_labels: set[str]) -> str:
    root = parse_newick(text)

    def prune(node: NewickNode) -> NewickNode | None:
        if node.is_leaf:
            if node.name in keep_labels:
                return NewickNode(name=node.name, length=node.length)
            return None

        kept_children: list[NewickNode] = []
        for child in node.children:
            child_kept = prune(child)
            if child_kept is not None:
                kept_children.append(child_kept)
        if not kept_children:
            return None
        if len(kept_children) == 1:
            child = kept_children[0]
            parent_len = node.length or 0.0
            child_len = child.length or 0.0
            child.length = parent_len + child_len
            return child
        return NewickNode(name=node.name, length=node.length, children=kept_children)

    pruned = prune(root)
    if pruned is None:
        raise ValueError("pruning removed every leaf")
    pruned.length = None
    return render_newick(pruned)
