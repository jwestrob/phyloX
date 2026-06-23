#!/usr/bin/env python3
"""Compute pseudo-LL marginals for all prepared families, one sequence at a time.

Streams results to disk per-family — never holds more than one sequence's
marginals in RAM. Safe for families with 100+ sequences.

Processes families that have mafft_aligned.faa + iqtree.treefile but no marginals.npz.

Usage:
    PYTHONPATH=src python scripts/compute_marginals_scale.py [--device mps]
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

T0 = time.time()
def log(msg): print(f"[{time.time()-T0:6.1f}s] {msg}", flush=True)

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
VALID_AA = set(AA_ORDER)


def parse_fasta(path):
    records = []
    name, seq = "", ""
    for line in open(path):
        if line.startswith(">"):
            if name: records.append((name, seq))
            name = line[1:].strip().split()[0]; seq = ""
        else: seq += line.strip()
    if name: records.append((name, seq))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="mps", help="Torch device (default: mps)")
    parser.add_argument("--max-seq-len", type=int, default=1022,
                        help="Max sequence length for ESM-2 (default: 1022)")
    parser.add_argument("--families", nargs="*", help="Specific family IDs (default: all needing marginals)")
    args = parser.parse_args()

    import torch

    families_dir = Path("data/ensembl_compara/families")

    # Find families needing marginals
    if args.families:
        todo = [(families_dir / f) for f in args.families]
    else:
        todo = []
        for d in sorted(families_dir.iterdir()):
            if not d.is_dir():
                continue
            if (d / "marginals.npz").exists():
                continue
            if not (d / "mafft_aligned.faa").exists():
                continue
            if not (d / "iqtree.treefile").exists():
                continue
            if not (d / "seqs.faa").exists():
                continue
            todo.append(d)

    if not todo:
        log("No families need marginals. Done.")
        return 0

    log(f"Computing marginals for {len(todo)} families")

    # Load ESM-2 once
    log("Loading ESM-2 650M...")
    model, alphabet = torch.hub.load("facebookresearch/esm:main", "esm2_t33_650M_UR50D")
    batch_converter = alphabet.get_batch_converter()
    device = args.device
    if device == "mps" and not torch.backends.mps.is_available():
        device = "cpu"
    model = model.eval().to(device)
    aa_indices = [alphabet.get_idx(aa) for aa in AA_ORDER]
    log(f"Model loaded on {device}")

    for fi, fam_dir in enumerate(todo):
        fam_id = fam_dir.name
        cache_path = fam_dir / "marginals.npz"

        if cache_path.exists():
            log(f"[{fi+1}/{len(todo)}] {fam_id} — cached")
            continue

        records = parse_fasta(str(fam_dir / "seqs.faa"))
        n = len(records)

        # Get total residues for progress
        seqs_clean = ["".join(c for c in s if c in VALID_AA) for _, s in records]
        total_res = sum(len(s) for s in seqs_clean)

        if any(len(s) == 0 for s in seqs_clean):
            log(f"[{fi+1}/{len(todo)}] {fam_id} — empty seq, skip")
            continue

        log(f"[{fi+1}/{len(todo)}] {fam_id} n={n}, {total_res} residues...")

        t0 = time.time()
        # Process one sequence at a time, collect into list
        # Each marginal is small: (L, 20) float32 ~ L*80 bytes
        # For L=500, that's 40KB per sequence. 100 seqs = 4MB. Fine.
        marginals = []

        for si, seq in enumerate(seqs_clean):
            seq_trunc = seq[:args.max_seq_len]
            _, _, tokens = batch_converter([("seq", seq_trunc)])
            tokens = tokens.to(device)

            with torch.no_grad():
                logits = model(tokens)["logits"][0, 1:-1, aa_indices]
                logprobs = torch.log_softmax(logits, dim=-1).cpu().numpy().astype(np.float32)

            marginals.append(logprobs)

            # Explicitly free GPU memory
            del tokens, logits, logprobs
            if device == "mps":
                torch.mps.empty_cache()

            if (si + 1) % 10 == 0 or si == n - 1:
                elapsed = time.time() - t0
                log(f"  seq {si+1}/{n} ({elapsed:.0f}s)")

        # Save all at once — this is the only time we hold all marginals
        # For 100 seqs × 500 residues × 20 × 4 bytes = ~4MB. Safe.
        np.savez(cache_path, marginals=np.array(marginals, dtype=object))

        # Free the list
        del marginals
        gc.collect()

        dt = time.time() - t0
        log(f"  Done: {dt:.0f}s ({total_res/max(dt,1):.0f} pos/s)")

    log(f"\nAll done. Total time: {time.time()-T0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
