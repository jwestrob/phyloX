#!/usr/bin/env python3
"""Prepare families at various size scales for the ESM-20 benchmark.

For each target size bin, select families, then:
  1. MAFFT align
  2. Compute pseudo-LL marginals (ESM-2 single forward pass)
  3. Run IQ-TREE LG+G4 as reference

Usage:
    PYTHONPATH=src python scripts/prepare_scale_benchmark.py [--n-per-bin 25]
"""
import argparse
import json
import os
import glob
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

T0 = time.time()
def log(msg): print(f"[{time.time()-T0:6.1f}s] {msg}", flush=True)

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
VALID_AA = set(AA_ORDER)


def find_iqtree():
    for pattern in [
        os.path.expanduser("~/.pyenv/versions/*/envs/iqtree_env/bin/iqtree3"),
    ]:
        matches = sorted(glob.glob(pattern))
        for m in matches:
            if "shims" not in m and os.access(m, os.X_OK):
                return m
    return None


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


def compute_mean_identity(seqs):
    """Quick pairwise identity estimate from a sample of pairs."""
    n = len(seqs)
    if n < 2:
        return 1.0
    rng = np.random.default_rng(42)
    n_pairs = min(100, n * (n - 1) // 2)
    identities = []
    for _ in range(n_pairs):
        i, j = rng.choice(n, 2, replace=False)
        s1, s2 = seqs[i], seqs[j]
        min_len = min(len(s1), len(s2))
        if min_len == 0:
            continue
        matches = sum(1 for k in range(min_len) if s1[k] == s2[k])
        identities.append(matches / min_len)
    return np.mean(identities) if identities else 0.0


def run_mafft(seqs_path, out_path, threads=8):
    """Run MAFFT alignment."""
    cmd = ["mafft", "--auto", "--thread", str(threads), str(seqs_path)]
    with open(out_path, "w") as f:
        result = subprocess.run(cmd, stdout=f, stderr=subprocess.PIPE, text=True)
    return result.returncode == 0


def run_iqtree_reference(aln_path, prefix, threads=8):
    """Run IQ-TREE LG+G4 as reference tree."""
    exe = find_iqtree()
    if not exe:
        return False
    cmd = [exe, "-s", str(aln_path), "-m", "LG+G4",
           "-B", "1000", "-T", str(threads), "--seed", "42",
           "--prefix", str(prefix)]
    # Don't redo if treefile exists
    if Path(prefix + ".treefile").exists():
        return True
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.returncode == 0


def compute_marginals_for_family(fam_dir, model, alphabet, batch_converter, aa_indices, device):
    """Compute pseudo-LL marginals for one family."""
    import torch

    cache_path = fam_dir / "marginals.npz"
    if cache_path.exists():
        return True

    records = parse_fasta(str(fam_dir / "seqs.faa"))
    seqs = ["".join(c for c in s if c in VALID_AA) for _, s in records]

    if any(len(s) == 0 for s in seqs):
        return False

    marginals = []
    for seq in seqs:
        # Truncate to 1022 residues (ESM-2 max length)
        seq_trunc = seq[:1022]
        _, _, tokens = batch_converter([("seq", seq_trunc)])
        tokens = tokens.to(device)
        with torch.no_grad():
            logits = model(tokens)["logits"][0, 1:-1, aa_indices]
        logprobs = torch.log_softmax(logits, dim=-1).cpu().numpy().astype(np.float32)
        marginals.append(logprobs)

    np.savez(cache_path, marginals=np.array(marginals, dtype=object))
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-per-bin", type=int, default=25,
                        help="Families per size bin (default: 25)")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--skip-marginals", action="store_true",
                        help="Skip marginal computation (alignment + IQ-TREE only)")
    parser.add_argument("--bins", nargs="*", default=["16-30", "31-50", "51-100"],
                        help="Size bins to process (default: 16-30 31-50 51-100)")
    args = parser.parse_args()

    families_dir = Path("data/ensembl_compara/families")

    # Parse bins
    bin_ranges = []
    for b in args.bins:
        lo, hi = b.split("-")
        bin_ranges.append((int(lo), int(hi), b))

    # Collect candidate families per bin
    log("Scanning families...")
    all_families = []
    for d in sorted(families_dir.iterdir()):
        if not d.is_dir():
            continue
        meta_path = d / "metadata.json"
        seqs_path = d / "seqs.faa"
        if not meta_path.exists() or not seqs_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        n = meta.get("n_seqs", 0)
        all_families.append((d.name, n, d))

    for lo, hi, label in bin_ranges:
        candidates = [(name, n, d) for name, n, d in all_families if lo <= n <= hi]
        log(f"\nBin {label}: {len(candidates)} candidate families")

        # Sample families, preferring diversity in sequence count
        rng = np.random.default_rng(42)
        if len(candidates) > args.n_per_bin:
            indices = rng.choice(len(candidates), args.n_per_bin, replace=False)
            selected = [candidates[i] for i in sorted(indices)]
        else:
            selected = candidates

        log(f"  Selected {len(selected)} families")

        # Process each family
        for fi, (fam_id, n, fam_dir) in enumerate(selected):
            log(f"\n  [{fi+1}/{len(selected)}] {fam_id} (n={n})")

            # Step 1: MAFFT alignment
            aln_path = fam_dir / "mafft_aligned.faa"
            if not aln_path.exists():
                seqs_path = fam_dir / "seqs.faa"
                log(f"    MAFFT aligning {n} sequences...")
                ok = run_mafft(seqs_path, aln_path, threads=args.threads)
                if not ok:
                    log(f"    MAFFT FAILED")
                    continue
                log(f"    Alignment done")
            else:
                log(f"    Alignment exists")

            # Step 2: Compute mean pairwise identity (update metadata)
            meta_path = fam_dir / "metadata.json"
            meta = json.loads(meta_path.read_text())
            if "mean_pairwise_identity" not in meta or meta["mean_pairwise_identity"] == 0:
                records = parse_fasta(str(fam_dir / "seqs.faa"))
                seqs = [s for _, s in records]
                mid = compute_mean_identity(seqs)
                meta["mean_pairwise_identity"] = mid
                meta_path.write_text(json.dumps(meta, indent=2))
                log(f"    Mean identity: {mid:.3f}")

            # Step 3: IQ-TREE reference tree
            tree_prefix = str(fam_dir / "iqtree")
            if not Path(tree_prefix + ".treefile").exists():
                log(f"    Running IQ-TREE LG+G4 reference...")
                ok = run_iqtree_reference(str(aln_path), tree_prefix, threads=args.threads)
                if not ok:
                    log(f"    IQ-TREE FAILED")
                    continue
                log(f"    Reference tree done")
            else:
                log(f"    Reference tree exists")

    # Step 4: Compute marginals (requires ESM-2 model — do in batch after)
    if not args.skip_marginals:
        log("\n\nLoading ESM-2 for marginal computation...")
        import torch
        model, alphabet = torch.hub.load("facebookresearch/esm:main", "esm2_t33_650M_UR50D")
        batch_converter = alphabet.get_batch_converter()
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        model = model.eval().to(device)
        aa_indices = [alphabet.get_idx(aa) for aa in AA_ORDER]
        log(f"ESM-2 loaded on {device}")

        for lo, hi, label in bin_ranges:
            candidates = [(name, n, d) for name, n, d in all_families if lo <= n <= hi]
            rng = np.random.default_rng(42)
            if len(candidates) > args.n_per_bin:
                indices = rng.choice(len(candidates), args.n_per_bin, replace=False)
                selected = [candidates[i] for i in sorted(indices)]
            else:
                selected = candidates

            for fi, (fam_id, n, fam_dir) in enumerate(selected):
                if not (fam_dir / "mafft_aligned.faa").exists():
                    continue
                if (fam_dir / "marginals.npz").exists():
                    log(f"  [{label}] {fam_id} marginals cached")
                    continue
                log(f"  [{label}] {fam_id} computing marginals ({n} seqs)...")
                t0 = time.time()
                ok = compute_marginals_for_family(fam_dir, model, alphabet,
                                                  batch_converter, aa_indices, device)
                dt = time.time() - t0
                if ok:
                    log(f"    Done ({dt:.0f}s)")
                else:
                    log(f"    FAILED ({dt:.0f}s)")

    log(f"\n\nPreparation complete. Total time: {time.time()-T0:.0f}s")
    log("Now run: python scripts/iqtree_triple_benchmark_scale.py")


if __name__ == "__main__":
    sys.exit(main())
