"""Extract protein sequences from Ensembl Compara FASTA and assign to parsed families.

Reads protein_seqs.fasta.gz in a single streaming pass, keeping only sequences
that belong to our 10,869 filtered families.  Writes degapped seqs.faa into
each family directory.

Usage:
    python scripts/extract_family_seqs.py
"""

import gzip
import json
import time
from pathlib import Path

T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:5.1f}s] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
FASTA_PATH = Path("data/ensembl_compara/protein_seqs.fasta.gz")
FAMILIES_DIR = Path("data/ensembl_compara/families")

# ---------------------------------------------------------------------------
# Step 1: Pre-load the set of protein IDs we need (from all family metadata)
# ---------------------------------------------------------------------------
log("Loading protein IDs from family metadata files...")

# protein_id -> list of family dirs that need it
pid_to_families: dict[str, list[Path]] = {}
family_pids: dict[Path, list[str]] = {}  # family_dir -> ordered protein_ids

family_dirs = sorted(FAMILIES_DIR.iterdir())
n_families = 0

for fam_dir in family_dirs:
    meta_path = fam_dir / "metadata.json"
    if not meta_path.exists():
        continue
    meta = json.loads(meta_path.read_text())
    pids = meta["protein_ids"]
    family_pids[fam_dir] = pids
    for pid in pids:
        pid_to_families.setdefault(pid, []).append(fam_dir)
    n_families += 1

needed_ids = set(pid_to_families.keys())
log(f"  {n_families} families, {len(needed_ids)} unique protein IDs to extract")

# ---------------------------------------------------------------------------
# Step 2: Stream the FASTA, building protein_id -> degapped sequence
#         Only keep sequences whose IDs are in our needed set.
# ---------------------------------------------------------------------------
log("Streaming FASTA to build sequence index (this may take a few minutes)...")

seq_index: dict[str, str] = {}
current_id: str | None = None
current_lines: list[str] = []
n_records = 0

with gzip.open(FASTA_PATH, "rt") as f:
    for line in f:
        if line.startswith(">"):
            # Flush previous record
            if current_id is not None and current_id in needed_ids:
                raw = "".join(current_lines)
                seq_index[current_id] = raw.replace("-", "")
            # Start new record
            current_id = line[1:].strip().split()[0]  # first token after >
            current_lines = []
            n_records += 1
            if n_records % 100_000 == 0:
                log(f"  Processed {n_records} FASTA records, kept {len(seq_index)}", )
        else:
            if current_id in needed_ids:
                current_lines.append(line.strip())

    # Flush last record
    if current_id is not None and current_id in needed_ids:
        raw = "".join(current_lines)
        seq_index[current_id] = raw.replace("-", "")

log(f"  Done: {n_records} total FASTA records, {len(seq_index)} sequences kept")

# ---------------------------------------------------------------------------
# Step 3: Write seqs.faa for each family
# ---------------------------------------------------------------------------
log("Writing seqs.faa for each family...")

complete = 0
incomplete = 0
missing_total = 0
empty_seq_total = 0

for i, (fam_dir, pids) in enumerate(sorted(family_pids.items()), 1):
    fasta_lines = []
    missing = 0
    empty_seqs = 0

    for pid in pids:
        seq = seq_index.get(pid)
        if seq is None:
            missing += 1
        elif len(seq) == 0:
            empty_seqs += 1
        else:
            fasta_lines.append(f">{pid}\n{seq}\n")

    out_path = fam_dir / "seqs.faa"
    out_path.write_text("".join(fasta_lines))

    if missing == 0 and empty_seqs == 0:
        complete += 1
    else:
        incomplete += 1
        missing_total += missing
        empty_seq_total += empty_seqs

    if i % 1000 == 0:
        log(f"  Wrote {i}/{n_families} families ({complete} complete so far)", )

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
log("")
log("=" * 60)
log(f"Families processed:    {n_families}")
log(f"  Complete (all found): {complete}")
log(f"  Incomplete:           {incomplete}")
if incomplete > 0:
    log(f"    Total missing IDs:  {missing_total}")
    log(f"    Total empty seqs:   {empty_seq_total}")
log(f"FASTA records scanned: {n_records}")
log(f"Sequences kept:        {len(seq_index)}")
log("=" * 60)
log("Done.")
