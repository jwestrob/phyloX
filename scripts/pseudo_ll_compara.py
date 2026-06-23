"""Pseudo-likelihood masked marginal scoring on 50 Ensembl Compara families.

Single forward pass per sequence (no masking). Tests substitution scoring,
KL divergence, and perplexity profiles vs the Compara reference tree.
Also computes p-distance and JC baselines from MAFFT alignments.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "src")

from khopesh.cli import _parse_newick_simple
from khopesh.distance import neighbor_joining, repair_infinite_distances
from khopesh.metrics import rf_distance
from khopesh.mantel import mantel_test
from khopesh.tree import pairwise_leaf_distances
from khopesh.embedding_align import _nw_distance_precomputed

T0 = time.time()
def log(msg): print(f"[{time.time()-T0:6.1f}s] {msg}", flush=True)

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
aa_to_idx = {aa: i for i, aa in enumerate(AA_ORDER)}

# Load ESM-2
log("Loading ESM-2 650M...")
model, alphabet = torch.hub.load("facebookresearch/esm:main", "esm2_t33_650M_UR50D")
batch_converter = alphabet.get_batch_converter()
model = model.eval().to("mps")
aa_indices = [alphabet.get_idx(aa) for aa in AA_ORDER]
log("Model loaded")


def get_pseudo_logprobs(sequence):
    _, _, tokens = batch_converter([("seq", sequence)])
    tokens = tokens.to("mps")
    with torch.no_grad():
        logits = model(tokens)["logits"][0, 1:-1, aa_indices]
    return torch.log_softmax(logits, dim=-1).cpu().numpy()


def parse_fasta(path):
    records = []
    name, seq = "", ""
    for line in open(path):
        if line.startswith(">"):
            if name: records.append((name, seq))
            name = line[1:].strip().split()[0]
            seq = ""
        else:
            seq += line.strip()
    if name: records.append((name, seq))
    return records


def p_distance_matrix(aligned_seqs):
    n = len(aligned_seqs); L = len(aligned_seqs[0])
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i+1, n):
            diffs = total = 0
            for c in range(L):
                if aligned_seqs[i][c] == "-" or aligned_seqs[j][c] == "-": continue
                total += 1
                if aligned_seqs[i][c] != aligned_seqs[j][c]: diffs += 1
            D[i,j] = diffs / max(total, 1)
            D[j,i] = D[i,j]
    return D


def substitution_distance_aligned(logprobs_a, logprobs_b, aligned_a, aligned_b):
    """Substitution scoring on MAFFT-aligned positions."""
    L = len(aligned_a)
    valid_aa = set(AA_ORDER)

    # Map alignment columns to cleaned-sequence positions (skip non-standard AAs)
    def col_to_clean_pos(aligned):
        mapping = []
        pos = 0
        for c in aligned:
            if c == "-":
                mapping.append(-1)
            elif c in valid_aa:
                mapping.append(pos)
                pos += 1
            else:
                mapping.append(-1)  # skip non-standard
        return mapping

    map_a = col_to_clean_pos(aligned_a)
    map_b = col_to_clean_pos(aligned_b)

    scores = []
    for col in range(L):
        pa, pb = map_a[col], map_b[col]
        if pa < 0 or pb < 0: continue
        if pa >= logprobs_a.shape[0] or pb >= logprobs_b.shape[0]: continue
        aa_a_char = aligned_a[col]
        aa_b_char = aligned_b[col]
        aa_a_idx = aa_to_idx.get(aa_a_char, -1)
        aa_b_idx = aa_to_idx.get(aa_b_char, -1)
        if aa_a_idx < 0 or aa_b_idx < 0: continue
        score = 0.5 * (logprobs_a[pa, aa_b_idx] + logprobs_b[pb, aa_a_idx])
        scores.append(score)

    return -np.mean(scores) if scores else 0.0


# Load sample
sample = json.loads(open("data/ensembl_compara/pseudo_ll_sample.json").read())
log(f"Processing {len(sample)} families")

results = []
for fi, fam_info in enumerate(sample):
    fam_id = fam_info["fam_id"]
    fam_dir = Path(f"data/ensembl_compara/families/{fam_id}")

    # Parse reference tree
    ref_newick = (fam_dir / "ref_tree.nwk").read_text().strip()
    try:
        ref_tree = _parse_newick_simple(ref_newick)
    except:
        log(f"[{fi+1:3d}] {fam_id} — ref tree parse failed")
        continue
    ref_dists = pairwise_leaf_distances(ref_tree)

    # Load sequences (clean non-standard AAs)
    records = parse_fasta(str(fam_dir / "seqs.faa"))
    n = len(records)
    valid_aa = set("ACDEFGHIKLMNPQRSTVWY")
    seqs = ["".join(c for c in s if c in valid_aa) for _, s in records]
    names = [n for n, _ in records]

    # Skip families with empty sequences after cleaning
    if any(len(s) == 0 for s in seqs):
        log(f"[{fi+1:3d}] {fam_id} — empty sequence after cleaning, skipping")
        continue

    # MAFFT align (if not cached)
    aligned_path = fam_dir / "mafft_aligned.faa"
    if not aligned_path.exists():
        result = subprocess.run(
            ["mafft", "--thread", "2", "--auto", str(fam_dir / "seqs.faa")],
            capture_output=True, text=True, timeout=60,
        )
        if result.returncode != 0:
            log(f"[{fi+1:3d}] {fam_id} — MAFFT failed")
            continue
        aligned_path.write_text(result.stdout)

    aligned_records = parse_fasta(str(aligned_path))
    aligned_seqs = [s for _, s in aligned_records]
    aligned_names = [n for n, _ in aligned_records]

    # Check leaf count match
    if ref_tree.leaf_count != n:
        log(f"[{fi+1:3d}] {fam_id} — leaf count mismatch (ref={ref_tree.leaf_count}, seqs={n})")
        continue

    t0 = time.time()

    # Pseudo-logprobs (single forward pass per sequence)
    logprobs = [get_pseudo_logprobs(s) for s in seqs]

    # p-distance baseline
    D_p = p_distance_matrix(aligned_seqs)
    mean_id = 1 - D_p[np.triu_indices(n, k=1)].mean()

    # Substitution scoring on aligned positions
    D_sub = np.zeros((n, n))
    for i in range(n):
        for j in range(i+1, n):
            d = substitution_distance_aligned(
                logprobs[i], logprobs[j],
                aligned_seqs[i], aligned_seqs[j],
            )
            D_sub[i,j] = d; D_sub[j,i] = d

    # Evaluate each distance matrix
    row = {"family": fam_id, "n": n, "mean_id": mean_id}

    for label, D in [("pdist", D_p), ("esm_subst", D_sub)]:
        D_rep = repair_infinite_distances(D) if np.any(~np.isfinite(D)) else D
        try:
            nj = neighbor_joining(D_rep).tree
            nrf = rf_distance(ref_tree, nj, normalize=True)
            mr, _ = mantel_test(ref_dists, D, method="pearson")
        except:
            nrf, mr = 1.0, 0.0
        row[f"{label}_nrf"] = nrf
        row[f"{label}_mantel"] = mr

    dt = time.time() - t0
    results.append(row)
    esm_better = "ESM+" if row["esm_subst_mantel"] > row["pdist_mantel"] + 0.05 else \
                 "pdist+" if row["pdist_mantel"] > row["esm_subst_mantel"] + 0.05 else "tie"
    log(f"[{fi+1:3d}] {fam_id} n={n:>2} id={mean_id:.0%} | pdist: r={row['pdist_mantel']:+.3f} nRF={row['pdist_nrf']:.3f} | ESM: r={row['esm_subst_mantel']:+.3f} nRF={row['esm_subst_nrf']:.3f} | {esm_better} ({dt:.1f}s)")

    # Incremental save
    import pandas as pd
    pd.DataFrame(results).to_csv("data/ensembl_compara/pseudo_ll_results.csv", index=False)

# Summary
df = pd.DataFrame(results)
log(f"\n{'='*70}")
log(f"PSEUDO-LIKELIHOOD BENCHMARK: {len(df)} Ensembl Compara families")
log(f"{'='*70}")
log(f"Mean pairwise identity: {df.mean_id.mean():.0%}")
log(f"\np-distance NJ:")
log(f"  Mantel: mean={df.pdist_mantel.mean():.3f} median={df.pdist_mantel.median():.3f}")
log(f"  nRF:    mean={df.pdist_nrf.mean():.3f} <1.0: {(df.pdist_nrf < 1.0).sum()}/{len(df)}")
log(f"\nESM-2 substitution NJ:")
log(f"  Mantel: mean={df.esm_subst_mantel.mean():.3f} median={df.esm_subst_mantel.median():.3f}")
log(f"  nRF:    mean={df.esm_subst_nrf.mean():.3f} <1.0: {(df.esm_subst_nrf < 1.0).sum()}/{len(df)}")
log(f"\nESM beats pdist (Mantel): {(df.esm_subst_mantel > df.pdist_mantel + 0.05).sum()}/{len(df)}")
log(f"pdist beats ESM (Mantel): {(df.pdist_mantel > df.esm_subst_mantel + 0.05).sum()}/{len(df)}")

# By identity bin
for lo, hi, label in [(0.8, 1.01, ">80%"), (0.6, 0.8, "60-80%"), (0.4, 0.6, "40-60%"), (0, 0.4, "<40%")]:
    sub = df[(df.mean_id >= lo) & (df.mean_id < hi)]
    if len(sub) > 0:
        log(f"\n  {label} ({len(sub)} families):")
        log(f"    pdist Mantel: {sub.pdist_mantel.mean():.3f}  ESM Mantel: {sub.esm_subst_mantel.mean():.3f}")

log(f"\nTime: {time.time()-T0:.0f}s")
