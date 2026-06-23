"""Aligned column extraction and preprocessing for OU likelihood inference.

Bridges NW alignment output and the OU likelihood engine by building
a star-alignment of per-residue pLM embeddings around a reference sequence.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .embedding_align import nw_align


@dataclass(frozen=True)
class AlignedColumns:
    """Aligned embedding columns for a protein family."""

    values: np.ndarray  # (n_taxa, n_columns, embed_dim)
    mask: np.ndarray  # (n_taxa, n_columns) bool — True where observed
    dim_to_partition: np.ndarray  # (n_columns * embed_dim,) int64
    column_indices: np.ndarray  # which reference positions were retained
    n_columns: int
    embed_dim: int


def extract_aligned_columns(
    per_residue_embeddings: list[np.ndarray],
    min_occupancy: float = 0.5,
    reference_idx: int | None = None,
    gap_open: float = -100.0,
    gap_extend: float = -50.0,
) -> AlignedColumns:
    """Build a column representation by NW-aligning all sequences to a reference.

    Strategy: pick the longest (or specified) sequence as reference. NW-align
    every other sequence to it. Each reference position becomes a "column."
    For each taxon, the column value is the embedding at the aligned position,
    or masked if gapped.

    This is a star-alignment approach — simple, fast, no MSA needed.

    Args:
        per_residue_embeddings: list of (L_i, D) arrays, one per taxon.
        min_occupancy: minimum fraction of taxa present at a column to keep it.
        reference_idx: which sequence to use as reference.  If *None* the
            longest sequence is selected automatically.
        gap_open: affine gap opening penalty for NW alignment.
        gap_extend: affine gap extension penalty for NW alignment.

    Returns:
        AlignedColumns with gapped positions masked.
    """
    n_taxa = len(per_residue_embeddings)
    if n_taxa == 0:
        raise ValueError("per_residue_embeddings must not be empty")

    embed_dim = per_residue_embeddings[0].shape[1]
    for emb in per_residue_embeddings:
        if emb.ndim != 2 or emb.shape[1] != embed_dim:
            raise ValueError(
                "all per-residue embeddings must be 2-D with the same embedding dimension"
            )

    # Select reference (longest sequence by default).
    if reference_idx is None:
        reference_idx = int(np.argmax([e.shape[0] for e in per_residue_embeddings]))
    if reference_idx < 0 or reference_idx >= n_taxa:
        raise ValueError("reference_idx out of range")

    ref_emb = per_residue_embeddings[reference_idx]
    ref_len = ref_emb.shape[0]

    # For each taxon, find which reference position each of its residues
    # aligns to.  alignment_map[taxon_idx][ref_pos] = taxon_pos or -1.
    def _align_one(t_emb):
        pos_ref, pos_t = nw_align(ref_emb, t_emb, gap_open=gap_open, gap_extend=gap_extend)
        mapping = np.full(ref_len, -1, dtype=np.int64)
        for k in range(pos_ref.shape[0]):
            r = pos_ref[k]
            q = pos_t[k]
            if r >= 0 and q >= 0:
                mapping[r] = q
        return mapping

    from joblib import Parallel, delayed
    alignment_map: list[np.ndarray] = [None] * n_taxa  # type: ignore[list-item]
    alignment_map[reference_idx] = np.arange(ref_len, dtype=np.int64)

    other_indices = [t for t in range(n_taxa) if t != reference_idx]
    if len(other_indices) > 2:
        mappings = Parallel(n_jobs=-1, prefer="threads")(
            delayed(_align_one)(per_residue_embeddings[t]) for t in other_indices
        )
    else:
        mappings = [_align_one(per_residue_embeddings[t]) for t in other_indices]

    for t, m in zip(other_indices, mappings):
        alignment_map[t] = m

    # Compute per-column occupancy and filter.
    occupancy = np.zeros(ref_len, dtype=np.float64)
    for mapping in alignment_map:
        occupancy += (mapping >= 0).astype(np.float64)
    occupancy /= n_taxa

    kept_cols = np.flatnonzero(occupancy >= min_occupancy)
    n_columns = kept_cols.shape[0]

    if n_columns == 0:
        # Return empty but well-shaped result.
        values = np.zeros((n_taxa, 0, embed_dim), dtype=np.float64)
        mask = np.zeros((n_taxa, 0), dtype=bool)
        dim_to_partition = np.zeros(0, dtype=np.int64)
        return AlignedColumns(
            values=values,
            mask=mask,
            dim_to_partition=dim_to_partition,
            column_indices=kept_cols,
            n_columns=0,
            embed_dim=embed_dim,
        )

    # Fill in the values array.
    values = np.zeros((n_taxa, n_columns, embed_dim), dtype=np.float64)
    col_mask = np.zeros((n_taxa, n_columns), dtype=bool)

    for t in range(n_taxa):
        mapping = alignment_map[t]
        for ci, ref_pos in enumerate(kept_cols):
            taxon_pos = mapping[ref_pos]
            if taxon_pos >= 0:
                values[t, ci, :] = per_residue_embeddings[t][taxon_pos]
                col_mask[t, ci] = True

    # Build a default dim_to_partition: one partition per column.
    d_total = n_columns * embed_dim
    dim_to_partition = np.repeat(np.arange(n_columns, dtype=np.int64), embed_dim)

    return AlignedColumns(
        values=values,
        mask=col_mask,
        dim_to_partition=dim_to_partition,
        column_indices=kept_cols,
        n_columns=n_columns,
        embed_dim=embed_dim,
    )


def columns_to_ou_input(
    columns: AlignedColumns,
    block_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reshape aligned columns into the format expected by ``ou_log_likelihood``.

    Flatten ``(n_taxa, n_columns, embed_dim) -> (n_taxa, n_columns * embed_dim)``.
    Set ``dim_to_partition`` to group embedding dimensions into blocks of
    *block_size*.  Gapped positions produce ``mask = False`` for all
    *embed_dim* dimensions at that column.

    Returns:
        ``(embeddings, mask, dim_to_partition)`` suitable for
        ``ou_log_likelihood``.
    """
    n_taxa = columns.values.shape[0]
    n_columns = columns.n_columns
    embed_dim = columns.embed_dim
    d_total = n_columns * embed_dim

    # Flatten values.
    embeddings = columns.values.reshape(n_taxa, d_total).astype(np.float64)

    # Expand column-level mask to per-dimension mask.
    #   columns.mask is (n_taxa, n_columns) bool.
    #   We need (n_taxa, n_columns * embed_dim) bool — repeat each column flag
    #   embed_dim times.
    mask = np.repeat(columns.mask, embed_dim, axis=1)

    # Build dim_to_partition: group consecutive dimensions into blocks.
    if d_total == 0:
        dim_to_partition = np.zeros(0, dtype=np.int64)
    else:
        n_blocks = max(1, (d_total + block_size - 1) // block_size)
        dim_to_partition = np.zeros(d_total, dtype=np.int64)
        for b in range(n_blocks):
            start = b * block_size
            end = min(start + block_size, d_total)
            dim_to_partition[start:end] = b

    return embeddings, mask, dim_to_partition
