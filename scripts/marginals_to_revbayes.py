#!/usr/bin/env python3
"""Convert ESM-2 masked marginals (.npz) to RevBayes-compatible Nexus
continuous character data.

For each alignment column with >= min_occupancy non-gap taxa, we extract
the 20-dimensional log-probability vector for each taxon. Gapped positions
are coded as missing (`?`).

The output Nexus file has nchar = n_kept_columns * 20. Characters are laid
out as: col1_dim1, col1_dim2, ..., col1_dim20, col2_dim1, ...

Taxon names are sanitized (replace problematic characters with _) and
a mapping file is written alongside.

Usage:
    python marginals_to_revbayes.py <family_dir> [--min-occupancy 0.5] [--use-true-marginals]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
VALID_AA = set(AA_ORDER)

T0 = time.time()


def log(msg):
    print(f"[{time.time()-T0:6.1f}s] {msg}", flush=True)


def parse_fasta(path):
    """Parse FASTA file. Returns list of (name, sequence) tuples."""
    records = []
    name, seq = "", ""
    for line in open(path):
        if line.startswith(">"):
            if name:
                records.append((name, seq))
            name = line[1:].strip().split()[0]
            seq = ""
        else:
            seq += line.strip()
    if name:
        records.append((name, seq))
    return records


def sanitize_taxon_name(name):
    """Replace characters that break Nexus/RevBayes parsing."""
    out = []
    for c in name:
        if c.isalnum() or c in ("_", "."):
            out.append(c)
        else:
            out.append("_")
    return "".join(out)


def build_gap_map(raw_seq, aligned_seq):
    """Map aligned positions to unaligned (raw) positions.

    Returns a list of length len(aligned_seq), where each element is either:
      - an integer index into the *cleaned* raw sequence (valid AA only), or
      - None if the aligned position is a gap.

    The 'raw_seq' is the original unaligned sequence. The marginals were
    computed on cleaned sequences (only valid AAs kept), so we need to map
    through: aligned_pos -> raw_pos -> cleaned_pos.
    """
    # Build raw_pos -> cleaned_pos mapping
    raw_to_clean = {}
    clean_idx = 0
    for i, c in enumerate(raw_seq):
        if c in VALID_AA:
            raw_to_clean[i] = clean_idx
            clean_idx += 1

    # Walk through aligned sequence, mapping non-gap positions to raw positions
    aln_to_clean = []
    raw_idx = 0
    for aln_pos, c in enumerate(aligned_seq):
        if c == "-" or c == ".":
            aln_to_clean.append(None)
        else:
            if raw_idx < len(raw_seq):
                # Map through to cleaned index
                clean_pos = raw_to_clean.get(raw_idx)
                aln_to_clean.append(clean_pos)
            else:
                aln_to_clean.append(None)
            raw_idx += 1

    return aln_to_clean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family_dir", type=Path, help="Path to family directory")
    parser.add_argument(
        "--min-occupancy",
        type=float,
        default=0.5,
        help="Minimum fraction of non-gap taxa to keep a column (default: 0.5)",
    )
    parser.add_argument(
        "--use-true-marginals",
        action="store_true",
        help="Use true_marginals.npz instead of marginals.npz",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: family_dir/revbayes/)",
    )
    args = parser.parse_args()

    fam_dir = args.family_dir.resolve()
    fam_id = fam_dir.name
    log(f"Processing family {fam_id}")

    # --- Determine output directory ---
    out_dir = args.output_dir or (fam_dir / "revbayes")
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Load marginals ---
    if args.use_true_marginals:
        marg_path = fam_dir / "true_marginals.npz"
        if not marg_path.exists():
            log(f"true_marginals.npz not found, falling back to marginals.npz")
            marg_path = fam_dir / "marginals.npz"
    else:
        marg_path = fam_dir / "marginals.npz"

    if not marg_path.exists():
        print(f"ERROR: {marg_path} not found", file=sys.stderr, flush=True)
        sys.exit(1)

    data = np.load(marg_path, allow_pickle=True)
    marginals_arr = data["marginals"]  # shape (n_taxa,), each element (seq_len, 20)
    log(f"Loaded marginals from {marg_path.name}: {len(marginals_arr)} taxa")

    # --- Load raw sequences (for ordering and gap mapping) ---
    raw_records = parse_fasta(str(fam_dir / "seqs.faa"))
    raw_names = [r[0] for r in raw_records]
    raw_seqs = [r[1] for r in raw_records]
    n_taxa = len(raw_records)

    if len(marginals_arr) != n_taxa:
        print(
            f"ERROR: marginals has {len(marginals_arr)} taxa but seqs.faa has {n_taxa}",
            file=sys.stderr,
            flush=True,
        )
        sys.exit(1)

    # Verify marginal shapes match cleaned sequence lengths
    for i, (nm, seq) in enumerate(raw_records):
        clean_len = sum(1 for c in seq if c in VALID_AA)
        marg_len = marginals_arr[i].shape[0]
        if clean_len != marg_len:
            log(
                f"WARNING: {nm} clean_len={clean_len} != marginals_len={marg_len}, "
                f"will use min({clean_len}, {marg_len})"
            )

    # --- Load alignment ---
    aln_path = fam_dir / "mafft_aligned.faa"
    if not aln_path.exists():
        # Try alternative name
        aln_path = fam_dir / "alignment.fasta"
    if not aln_path.exists():
        print(f"ERROR: No alignment file found in {fam_dir}", file=sys.stderr, flush=True)
        sys.exit(1)

    aln_records = parse_fasta(str(aln_path))
    aln_names = [r[0] for r in aln_records]
    aln_seqs = [r[1] for r in aln_records]
    aln_len = len(aln_seqs[0])
    log(f"Alignment: {len(aln_records)} taxa, {aln_len} columns")

    # Ensure alignment names match raw names (same order)
    # Build name-to-index maps for both
    raw_name_to_idx = {nm: i for i, nm in enumerate(raw_names)}
    aln_name_to_idx = {nm: i for i, nm in enumerate(aln_names)}

    # Check that all taxa are present in both
    if set(raw_names) != set(aln_names):
        print(
            f"ERROR: taxon name mismatch between seqs.faa and alignment",
            file=sys.stderr,
            flush=True,
        )
        print(f"  In seqs.faa only: {set(raw_names) - set(aln_names)}", file=sys.stderr, flush=True)
        print(f"  In alignment only: {set(aln_names) - set(raw_names)}", file=sys.stderr, flush=True)
        sys.exit(1)

    # --- Load tree to get canonical taxon ordering ---
    tree_path = fam_dir / "ref_tree.nwk"
    if not tree_path.exists():
        tree_path = fam_dir / "tree.nwk"
    if not tree_path.exists():
        tree_path = fam_dir / "iqtree.treefile"

    tree_text = tree_path.read_text().strip()
    # Extract tip labels from newick (simple parser)
    import re

    # Match labels: sequences of non-special chars before ':'
    tip_labels = re.findall(r"([A-Za-z0-9_.]+)\s*:", tree_text)
    # Also catch labels that might not have branch lengths
    if not tip_labels:
        tip_labels = re.findall(r"[(),]([A-Za-z0-9_.]+)", tree_text)
    log(f"Tree tip labels ({len(tip_labels)}): {tip_labels[:5]}...")

    # Use tree ordering as canonical order (ensures Nexus matches tree)
    # But only if all taxa match
    if set(tip_labels) == set(raw_names):
        taxon_order = tip_labels
    else:
        log(f"WARNING: tree tips don't exactly match seqs.faa names, using seqs.faa order")
        taxon_order = raw_names

    # --- Build gap maps for each taxon ---
    gap_maps = {}  # taxon_name -> list of (aligned_pos -> cleaned_marginal_idx or None)
    for taxon in taxon_order:
        raw_idx = raw_name_to_idx[taxon]
        aln_idx = aln_name_to_idx[taxon]
        gap_maps[taxon] = build_gap_map(raw_seqs[raw_idx], aln_seqs[aln_idx])

    # --- Filter columns by occupancy ---
    kept_columns = []
    for col in range(aln_len):
        n_present = sum(1 for taxon in taxon_order if gap_maps[taxon][col] is not None)
        occupancy = n_present / n_taxa
        if occupancy >= args.min_occupancy:
            kept_columns.append(col)

    n_kept = len(kept_columns)
    n_chars = n_kept * 20
    log(f"Kept {n_kept}/{aln_len} columns (occupancy >= {args.min_occupancy}), nchar={n_chars}")

    if n_kept == 0:
        print("ERROR: no columns pass occupancy filter", file=sys.stderr, flush=True)
        sys.exit(1)

    # --- Build the continuous character matrix ---
    # For each taxon, for each kept column, extract 20D marginals or ? for gaps
    sanitized_names = {}
    for taxon in taxon_order:
        sanitized_names[taxon] = sanitize_taxon_name(taxon)

    # Check for duplicate sanitized names
    seen = {}
    for taxon in taxon_order:
        sname = sanitized_names[taxon]
        if sname in seen:
            # Append index to disambiguate
            sanitized_names[taxon] = f"{sname}_{raw_name_to_idx[taxon]}"
        seen[sname] = taxon

    # Find max taxon name length for formatting
    max_name_len = max(len(sanitized_names[t]) for t in taxon_order)

    # --- Write Nexus file ---
    nexus_path = out_dir / f"{fam_id}_marginals.nex"
    log(f"Writing Nexus to {nexus_path}")

    with open(nexus_path, "w") as f:
        f.write("#NEXUS\n\n")
        f.write("Begin data;\n")
        f.write(f"  Dimensions ntax={n_taxa} nchar={n_chars};\n")
        f.write(f"  Format datatype=continuous missing=?;\n")
        f.write("  Matrix\n")

        for taxon in taxon_order:
            raw_idx = raw_name_to_idx[taxon]
            marg = marginals_arr[raw_idx]  # (seq_len_clean, 20)
            sname = sanitized_names[taxon]
            gmap = gap_maps[taxon]

            values = []
            for col in kept_columns:
                clean_idx = gmap[col]
                if clean_idx is not None and clean_idx < marg.shape[0]:
                    # Extract 20D log-probs for this position
                    for d in range(20):
                        values.append(f"{marg[clean_idx, d]:.6f}")
                else:
                    # Gap: all 20 dims are missing
                    for d in range(20):
                        values.append("?")

            f.write(f"    {sname:<{max_name_len}}  {' '.join(values)}\n")

        f.write("  ;\n")
        f.write("End;\n")

    # --- Write taxon mapping ---
    mapping_path = out_dir / f"{fam_id}_taxon_map.tsv"
    with open(mapping_path, "w") as f:
        f.write("sanitized_name\toriginal_name\n")
        for taxon in taxon_order:
            f.write(f"{sanitized_names[taxon]}\t{taxon}\n")

    # --- Write column mapping ---
    colmap_path = out_dir / f"{fam_id}_column_map.tsv"
    with open(colmap_path, "w") as f:
        f.write("nexus_char_start\tnexus_char_end\talignment_column\n")
        for i, col in enumerate(kept_columns):
            start = i * 20 + 1  # 1-based
            end = (i + 1) * 20
            f.write(f"{start}\t{end}\t{col}\n")

    # --- Copy tree file (with sanitized names if needed) ---
    tree_out_path = out_dir / f"{fam_id}_tree.nwk"
    tree_out = tree_text
    for taxon in taxon_order:
        if sanitized_names[taxon] != taxon:
            tree_out = tree_out.replace(taxon, sanitized_names[taxon])
    tree_out_path.write_text(tree_out + "\n")

    log(f"Done. Output files:")
    log(f"  Nexus:      {nexus_path}")
    log(f"  Taxon map:  {mapping_path}")
    log(f"  Column map: {colmap_path}")
    log(f"  Tree:       {tree_out_path}")
    log(f"  n_taxa={n_taxa}, n_columns={n_kept}, n_chars={n_chars}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
