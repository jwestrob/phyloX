"""Masked-marginal experiments: alternative phylogenetic signal from ESM-2.

Experiments:
  1. Position-Specific Substitution Scoring
  2. KL Divergence between masked marginal distributions
  5. Pseudo-Perplexity Profile distances

For each family: compute masked marginals → pairwise distances → NJ → Mantel r, nRF.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import rel_entr  # KL divergence helper

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from khopesh.tools.embed_goldtrees import (
    parse_fasta,
    is_protein,
    has_nontrivial_branch_lengths,
)
from khopesh.goldtree_registry import get_goldtree_dataset, list_goldtree_datasets
from khopesh.cli import _parse_newick_simple
from khopesh.distance import neighbor_joining, repair_infinite_distances
from khopesh.metrics import rf_distance
from khopesh.tree import pairwise_leaf_distances
from khopesh.mantel import mantel_test

T0 = time.time()

STANDARD_AAS = "ACDEFGHIKLMNPQRSTVWY"


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


# ── BLOSUM62 NW alignment for positional correspondence ──────────────

# Minimal BLOSUM62 matrix for the 20 standard amino acids
BLOSUM62_DATA = {
    ("A", "A"): 4,  ("A", "R"): -1, ("A", "N"): -2, ("A", "D"): -2, ("A", "C"): 0,
    ("A", "Q"): -1, ("A", "E"): -1, ("A", "G"): 0,  ("A", "H"): -2, ("A", "I"): -1,
    ("A", "L"): -1, ("A", "K"): -1, ("A", "M"): -1, ("A", "F"): -2, ("A", "P"): -1,
    ("A", "S"): 1,  ("A", "T"): 0,  ("A", "W"): -3, ("A", "Y"): -2, ("A", "V"): 0,
    ("R", "R"): 5,  ("R", "N"): 0,  ("R", "D"): -2, ("R", "C"): -3, ("R", "Q"): 1,
    ("R", "E"): 0,  ("R", "G"): -2, ("R", "H"): 0,  ("R", "I"): -3, ("R", "L"): -2,
    ("R", "K"): 2,  ("R", "M"): -1, ("R", "F"): -3, ("R", "P"): -2, ("R", "S"): -1,
    ("R", "T"): -1, ("R", "W"): -3, ("R", "Y"): -2, ("R", "V"): -3,
    ("N", "N"): 6,  ("N", "D"): 1,  ("N", "C"): -3, ("N", "Q"): 0,  ("N", "E"): 0,
    ("N", "G"): 0,  ("N", "H"): 1,  ("N", "I"): -3, ("N", "L"): -3, ("N", "K"): 0,
    ("N", "M"): -2, ("N", "F"): -3, ("N", "P"): -2, ("N", "S"): 1,  ("N", "T"): 0,
    ("N", "W"): -4, ("N", "Y"): -2, ("N", "V"): -3,
    ("D", "D"): 6,  ("D", "C"): -3, ("D", "Q"): 0,  ("D", "E"): 2,  ("D", "G"): -1,
    ("D", "H"): -1, ("D", "I"): -3, ("D", "L"): -4, ("D", "K"): -1, ("D", "M"): -3,
    ("D", "F"): -3, ("D", "P"): -1, ("D", "S"): 0,  ("D", "T"): -1, ("D", "W"): -4,
    ("D", "Y"): -3, ("D", "V"): -3,
    ("C", "C"): 9,  ("C", "Q"): -3, ("C", "E"): -4, ("C", "G"): -3, ("C", "H"): -3,
    ("C", "I"): -1, ("C", "L"): -1, ("C", "K"): -3, ("C", "M"): -1, ("C", "F"): -2,
    ("C", "P"): -3, ("C", "S"): -1, ("C", "T"): -1, ("C", "W"): -2, ("C", "Y"): -2,
    ("C", "V"): -1,
    ("Q", "Q"): 5,  ("Q", "E"): 2,  ("Q", "G"): -2, ("Q", "H"): 0,  ("Q", "I"): -3,
    ("Q", "L"): -2, ("Q", "K"): 1,  ("Q", "M"): 0,  ("Q", "F"): -3, ("Q", "P"): -1,
    ("Q", "S"): 0,  ("Q", "T"): -1, ("Q", "W"): -2, ("Q", "Y"): -1, ("Q", "V"): -2,
    ("E", "E"): 5,  ("E", "G"): -2, ("E", "H"): 0,  ("E", "I"): -3, ("E", "L"): -3,
    ("E", "K"): 1,  ("E", "M"): -2, ("E", "F"): -3, ("E", "P"): -1, ("E", "S"): 0,
    ("E", "T"): -1, ("E", "W"): -3, ("E", "Y"): -2, ("E", "V"): -2,
    ("G", "G"): 6,  ("G", "H"): -2, ("G", "I"): -4, ("G", "L"): -4, ("G", "K"): -2,
    ("G", "M"): -3, ("G", "F"): -3, ("G", "P"): -2, ("G", "S"): 0,  ("G", "T"): -2,
    ("G", "W"): -2, ("G", "Y"): -3, ("G", "V"): -3,
    ("H", "H"): 8,  ("H", "I"): -3, ("H", "L"): -3, ("H", "K"): -1, ("H", "M"): -2,
    ("H", "F"): -1, ("H", "P"): -2, ("H", "S"): -1, ("H", "T"): -2, ("H", "W"): -2,
    ("H", "Y"): 2,  ("H", "V"): -3,
    ("I", "I"): 4,  ("I", "L"): 2,  ("I", "K"): -3, ("I", "M"): 1,  ("I", "F"): 0,
    ("I", "P"): -3, ("I", "S"): -2, ("I", "T"): -1, ("I", "W"): -3, ("I", "Y"): -1,
    ("I", "V"): 3,
    ("L", "L"): 4,  ("L", "K"): -2, ("L", "M"): 2,  ("L", "F"): 0,  ("L", "P"): -3,
    ("L", "S"): -2, ("L", "T"): -1, ("L", "W"): -2, ("L", "Y"): -1, ("L", "V"): 1,
    ("K", "K"): 5,  ("K", "M"): -1, ("K", "F"): -3, ("K", "P"): -1, ("K", "S"): 0,
    ("K", "T"): -1, ("K", "W"): -3, ("K", "Y"): -2, ("K", "V"): -2,
    ("M", "M"): 5,  ("M", "F"): 0,  ("M", "P"): -2, ("M", "S"): -1, ("M", "T"): -1,
    ("M", "W"): -1, ("M", "Y"): -1, ("M", "V"): 1,
    ("F", "F"): 6,  ("F", "P"): -4, ("F", "S"): -2, ("F", "T"): -2, ("F", "W"): 1,
    ("F", "Y"): 3,  ("F", "V"): -1,
    ("P", "P"): 7,  ("P", "S"): -1, ("P", "T"): -1, ("P", "W"): -4, ("P", "Y"): -3,
    ("P", "V"): -2,
    ("S", "S"): 4,  ("S", "T"): 1,  ("S", "W"): -3, ("S", "Y"): -2, ("S", "V"): -2,
    ("T", "T"): 5,  ("T", "W"): -2, ("T", "Y"): -2, ("T", "V"): 0,
    ("W", "W"): 11, ("W", "Y"): 2,  ("W", "V"): -3,
    ("Y", "Y"): 7,  ("Y", "V"): -1,
    ("V", "V"): 4,
}


def _blosum62_score(a: str, b: str) -> int:
    """Look up BLOSUM62 score for a pair of amino acids."""
    key = (a, b) if (a, b) in BLOSUM62_DATA else (b, a)
    return BLOSUM62_DATA.get(key, -4)  # default mismatch


def blosum62_nw_align(seq_a: str, seq_b: str,
                      gap_open: float = -11.0, gap_extend: float = -1.0
                      ) -> list[tuple[int, int]]:
    """Needleman-Wunsch alignment with BLOSUM62 + affine gaps.

    Returns list of (pos_a, pos_b) aligned position pairs.
    -1 indicates a gap in that sequence.
    """
    la, lb = len(seq_a), len(seq_b)
    NEG_INF = -1e18

    # DP matrices: M (match), X (gap in B), Y (gap in A)
    M = np.full((la + 1, lb + 1), NEG_INF)
    X = np.full((la + 1, lb + 1), NEG_INF)
    Y = np.full((la + 1, lb + 1), NEG_INF)

    M[0, 0] = 0.0
    for i in range(1, la + 1):
        X[i, 0] = gap_open + gap_extend * (i - 1)
    for j in range(1, lb + 1):
        Y[0, j] = gap_open + gap_extend * (j - 1)

    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            s = _blosum62_score(seq_a[i - 1], seq_b[j - 1])
            prev = max(M[i - 1, j - 1], X[i - 1, j - 1], Y[i - 1, j - 1])
            M[i, j] = s + prev

            X[i, j] = max(M[i - 1, j] + gap_open, X[i - 1, j] + gap_extend)
            Y[i, j] = max(M[i, j - 1] + gap_open, Y[i, j - 1] + gap_extend)

    # Traceback
    # Determine end state
    best = M[la, lb]
    state = 0
    if X[la, lb] > best:
        best = X[la, lb]
        state = 1
    if Y[la, lb] > best:
        best = Y[la, lb]
        state = 2

    alignment = []
    i, j = la, lb
    while i > 0 or j > 0:
        if state == 0:  # match
            alignment.append((i - 1, j - 1))
            # Trace back to best predecessor
            prev_m = M[i - 1, j - 1]
            prev_x = X[i - 1, j - 1]
            prev_y = Y[i - 1, j - 1]
            if prev_m >= prev_x and prev_m >= prev_y:
                state = 0
            elif prev_x >= prev_y:
                state = 1
            else:
                state = 2
            i -= 1
            j -= 1
        elif state == 1:  # gap in B
            alignment.append((i - 1, -1))
            if M[i - 1, j] + gap_open >= X[i - 1, j] + gap_extend:
                state = 0
            else:
                state = 1
            i -= 1
        else:  # gap in A
            alignment.append((-1, j - 1))
            if M[i, j - 1] + gap_open >= Y[i, j - 1] + gap_extend:
                state = 0
            else:
                state = 2
            j -= 1

    alignment.reverse()
    return alignment


def get_aligned_positions(seq_a: str, seq_b: str) -> list[tuple[int, int]]:
    """Return matched (non-gap) position pairs from BLOSUM62 NW alignment."""
    raw = blosum62_nw_align(seq_a, seq_b)
    return [(pa, pb) for pa, pb in raw if pa >= 0 and pb >= 0]


# ── Masked marginal computation ──────────────────────────────────────

def get_masked_marginals(
    model: torch.nn.Module,
    alphabet,
    batch_converter,
    sequence: str,
    device: str = "mps",
    batch_size: int = 8,
) -> np.ndarray:
    """Get ESM-2's predicted AA distribution at each masked position.

    Returns (L, 20) array of log-probabilities for the 20 standard amino acids.
    """
    mask_token = alphabet.mask_idx
    aa_tokens = [alphabet.get_idx(aa) for aa in STANDARD_AAS]

    L = len(sequence)
    _, _, base_tokens = batch_converter([("seq", sequence)])
    base_tokens = base_tokens.squeeze(0)  # (L+2,) including BOS/EOS

    all_logprobs = np.zeros((L, 20), dtype=np.float32)

    aa_tokens_t = torch.tensor(aa_tokens, dtype=torch.long)

    for start in range(0, L, batch_size):
        end = min(start + batch_size, L)
        batch = []
        for pos in range(start, end):
            masked = base_tokens.clone()
            masked[pos + 1] = mask_token  # +1 for BOS token
            batch.append(masked)

        batch_tensor = torch.stack(batch).to(device)
        with torch.no_grad():
            result = model(batch_tensor)
            logits = result["logits"]  # (B, L+2, vocab)

        # Extract results and move to CPU immediately to free GPU memory
        for i, pos in enumerate(range(start, end)):
            pos_logits = logits[i, pos + 1, aa_tokens_t].cpu()
            log_probs = torch.log_softmax(pos_logits, dim=-1)
            all_logprobs[pos] = log_probs.numpy()

        # Force MPS synchronization to prevent GPU memory buildup / hangs
        del logits, result, batch_tensor
        if str(device) == "mps":
            torch.mps.synchronize()

    return all_logprobs


# ── Experiment 1: Position-Specific Substitution Scoring ─────────────

def exp1_substitution_distance(
    marginals_a: np.ndarray,  # (La, 20) log-probs
    marginals_b: np.ndarray,  # (Lb, 20) log-probs
    seq_a: str,
    seq_b: str,
    aa_to_idx: dict[str, int],
) -> float:
    """Pairwise distance via average masked marginal substitution scores.

    For each aligned position pair:
      score(i,j) = 0.5 * (logP_A[aa_B] + logP_B[aa_A])
    Distance = -sum(scores) / n_aligned
    """
    aligned = get_aligned_positions(seq_a, seq_b)
    if len(aligned) == 0:
        return np.inf

    total_score = 0.0
    for pos_a, pos_b in aligned:
        aa_a = seq_a[pos_a]
        aa_b = seq_b[pos_b]

        # Skip if either AA is not in our standard set
        if aa_a not in aa_to_idx or aa_b not in aa_to_idx:
            continue

        idx_a = aa_to_idx[aa_a]
        idx_b = aa_to_idx[aa_b]

        # Score: how well does A's context predict B's AA and vice versa
        score = 0.5 * (marginals_a[pos_a, idx_b] + marginals_b[pos_b, idx_a])
        total_score += score

    # Negate and normalize: lower score = less similar = higher distance
    return -total_score / len(aligned)


# ── Experiment 2: KL Divergence ──────────────────────────────────────

def exp2_kl_distance(
    marginals_a: np.ndarray,  # (La, 20) log-probs
    marginals_b: np.ndarray,  # (Lb, 20) log-probs
    seq_a: str,
    seq_b: str,
) -> float:
    """Pairwise distance via symmetric KL divergence of masked marginals.

    For each aligned position:
      score = -0.5 * (KL(P_A || P_B) + KL(P_B || P_A))
    Distance = -sum(scores) / n_aligned = sum(sym_KL) / (2 * n_aligned)
    """
    aligned = get_aligned_positions(seq_a, seq_b)
    if len(aligned) == 0:
        return np.inf

    total_kl = 0.0
    for pos_a, pos_b in aligned:
        p_a = np.exp(marginals_a[pos_a])  # Convert log-probs to probs
        p_b = np.exp(marginals_b[pos_b])

        # Symmetric KL = 0.5 * (KL(A||B) + KL(B||A))
        kl_ab = np.sum(rel_entr(p_a, p_b))
        kl_ba = np.sum(rel_entr(p_b, p_a))
        sym_kl = 0.5 * (kl_ab + kl_ba)
        total_kl += sym_kl

    return total_kl / len(aligned)


# ── Experiment 5: Pseudo-Perplexity Profile ──────────────────────────

def compute_pseudo_perplexity_profile(
    marginals: np.ndarray,  # (L, 20) log-probs
    sequence: str,
    aa_to_idx: dict[str, int],
) -> np.ndarray:
    """Per-position pseudo-perplexity: ppl[i] = -logP(aa_i | context)."""
    L = len(sequence)
    ppl = np.zeros(L, dtype=np.float32)
    for i in range(L):
        aa = sequence[i]
        if aa in aa_to_idx:
            ppl[i] = -marginals[i, aa_to_idx[aa]]
        else:
            ppl[i] = 10.0  # large default for unknown AAs
    return ppl


def exp5_perplexity_distance(
    ppl_a: np.ndarray,  # (La,)
    ppl_b: np.ndarray,  # (Lb,)
    seq_a: str,
    seq_b: str,
) -> float:
    """Distance from aligning 1D pseudo-perplexity profiles.

    Uses BLOSUM62 NW alignment for positional correspondence,
    then: score(i,j) = -|ppl_A[i] - ppl_B[j]|
    Distance = sum(|ppl_A - ppl_B|) / n_aligned
    """
    aligned = get_aligned_positions(seq_a, seq_b)
    if len(aligned) == 0:
        return np.inf

    total = 0.0
    for pos_a, pos_b in aligned:
        total += abs(float(ppl_a[pos_a]) - float(ppl_b[pos_b]))

    return total / len(aligned)


# ── Distance matrix → NJ → metrics ──────────────────────────────────

def evaluate_distance_matrix(
    D: np.ndarray,
    ref_tree,
    ref_dists: np.ndarray,
    method_name: str,
) -> dict:
    """NJ from distance matrix, compute Mantel r and nRF against reference."""
    # Handle any non-finite entries
    if np.any(~np.isfinite(D)):
        D = repair_infinite_distances(D)

    # Ensure non-negative
    D = np.maximum(D, 0.0)

    # Ensure symmetric
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)

    try:
        nj_res = neighbor_joining(D)
        inferred = nj_res.tree

        nrf = rf_distance(ref_tree, inferred, normalize=True)
        mantel_r, _ = mantel_test(ref_dists, D, method="pearson")

        return {"method": method_name, "mantel_r": mantel_r, "nrf": nrf}
    except Exception as e:
        return {"method": method_name, "mantel_r": float("nan"), "nrf": float("nan"),
                "error": str(e)}


# ── Main ─────────────────────────────────────────────────────────────

def main():
    # Config
    MAX_N = 25
    MAX_SEQ_LEN = 1022  # ESM-2 max
    CACHE_DIR = Path("data/masked_marginals")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    aa_to_idx = {aa: i for i, aa in enumerate(STANDARD_AAS)}

    # ── Load model ────────────────────────────────────────────────────
    log("Loading ESM-2 650M...")
    model, alphabet = torch.hub.load("facebookresearch/esm:main", "esm2_t33_650M_UR50D")
    batch_converter = alphabet.get_batch_converter()
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.eval().to(device)
    log(f"Model loaded on {device}")

    # ── Select families ───────────────────────────────────────────────
    dataset_ids = list_goldtree_datasets("data/goldtrees/processed", source="treefam")
    candidates = []
    for dsid in dataset_ids:
        ds = get_goldtree_dataset("data/goldtrees/processed", dsid)
        records = parse_fasta(ds.fasta_path)
        n = len(records)
        if n < 4 or n > MAX_N:
            continue
        if not all(is_protein(s) for _, s in records[:5]):
            continue
        newick = ds.reference_newick_path.read_text().strip()
        if not has_nontrivial_branch_lengths(newick):
            continue
        max_len = max(len(s.replace("-", "").replace(".", "").replace("*", "")) for _, s in records)
        candidates.append((dsid, n, max_len))

    # Sort by computational cost (n * max_len), take 10
    candidates.sort(key=lambda x: x[1] * x[2])
    candidates = candidates[:10]
    log(f"Selected {len(candidates)} families:")
    for dsid, n, ml in candidates:
        log(f"  {dsid.split(':')[1]:12s}  n={n:3d}  maxlen={ml:5d}")

    # ── Process each family ───────────────────────────────────────────
    all_results = []

    for fam_idx, (dsid, n_seqs, max_len) in enumerate(candidates):
        fam_id = dsid.split(":")[1]
        log(f"\n{'='*60}")
        log(f"[{fam_idx+1}/{len(candidates)}] Family {fam_id} (n={n_seqs}, maxlen={max_len})")
        log(f"{'='*60}")

        ds = get_goldtree_dataset("data/goldtrees/processed", dsid)
        records = parse_fasta(ds.fasta_path)
        newick = ds.reference_newick_path.read_text().strip()

        ref_tree = _parse_newick_simple(newick)
        if ref_tree is None:
            log(f"  SKIP: could not parse reference tree")
            continue

        ref_dists = pairwise_leaf_distances(ref_tree)

        # Clean sequences (remove gaps/stops)
        labels = [label for label, _ in records]
        clean_seqs = [
            s.replace("-", "").replace(".", "").replace("*", "")
            for _, s in records
        ]
        # Truncate to ESM-2 max
        clean_seqs = [s[:MAX_SEQ_LEN] for s in clean_seqs]

        # ── Step 1: Compute or load cached masked marginals ──────────
        cache_path = CACHE_DIR / f"{fam_id}_marginals.npz"
        if cache_path.exists():
            log(f"  Loading cached marginals from {cache_path}")
            cached = np.load(cache_path, allow_pickle=True)
            marginals_list = list(cached["marginals"])
            cached_seqs = list(cached["sequences"])
            # Verify sequences match
            if cached_seqs != clean_seqs:
                log(f"  WARNING: cached sequences differ, recomputing...")
                cache_path.unlink()
            else:
                log(f"  Loaded {len(marginals_list)} cached marginal matrices")

        if not cache_path.exists():
            marginals_list = []
            for seq_idx, seq in enumerate(clean_seqs):
                t0 = time.time()
                L = len(seq)
                log(f"  Masking seq {seq_idx+1}/{n_seqs} ({labels[seq_idx][:20]}, L={L})...")

                marginals = get_masked_marginals(
                    model, alphabet, batch_converter, seq,
                    device=device, batch_size=8,
                )
                marginals_list.append(marginals)
                dt = time.time() - t0
                log(f"    Done in {dt:.1f}s ({L/dt:.0f} pos/s)")

            # Cache
            np.savez(
                cache_path,
                marginals=np.array(marginals_list, dtype=object),
                sequences=np.array(clean_seqs, dtype=object),
                labels=np.array(labels),
                family_id=fam_id,
            )
            log(f"  Cached marginals to {cache_path}")

        # ── Step 2: Compute pseudo-perplexity profiles (for Exp 5) ───
        ppl_profiles = []
        for seq_idx in range(n_seqs):
            ppl = compute_pseudo_perplexity_profile(
                marginals_list[seq_idx], clean_seqs[seq_idx], aa_to_idx
            )
            ppl_profiles.append(ppl)

        # ── Step 3: Compute pairwise distances for all experiments ───
        D_sub = np.zeros((n_seqs, n_seqs), dtype=np.float64)   # Exp 1
        D_kl = np.zeros((n_seqs, n_seqs), dtype=np.float64)    # Exp 2
        D_ppl = np.zeros((n_seqs, n_seqs), dtype=np.float64)   # Exp 5

        n_pairs = n_seqs * (n_seqs - 1) // 2
        pair_count = 0
        t_pairs = time.time()

        for i in range(n_seqs):
            for j in range(i + 1, n_seqs):
                pair_count += 1
                if pair_count % 20 == 0 or pair_count == n_pairs:
                    log(f"  Pair {pair_count}/{n_pairs}...")

                # Exp 1: Substitution scoring
                d_sub = exp1_substitution_distance(
                    marginals_list[i], marginals_list[j],
                    clean_seqs[i], clean_seqs[j],
                    aa_to_idx,
                )
                D_sub[i, j] = d_sub
                D_sub[j, i] = d_sub

                # Exp 2: KL divergence
                d_kl = exp2_kl_distance(
                    marginals_list[i], marginals_list[j],
                    clean_seqs[i], clean_seqs[j],
                )
                D_kl[i, j] = d_kl
                D_kl[j, i] = d_kl

                # Exp 5: Perplexity profile distance
                d_ppl = exp5_perplexity_distance(
                    ppl_profiles[i], ppl_profiles[j],
                    clean_seqs[i], clean_seqs[j],
                )
                D_ppl[i, j] = d_ppl
                D_ppl[j, i] = d_ppl

        dt_pairs = time.time() - t_pairs
        log(f"  All {n_pairs} pairs computed in {dt_pairs:.1f}s")

        # ── Step 4: Evaluate each distance matrix ────────────────────
        res_sub = evaluate_distance_matrix(D_sub, ref_tree, ref_dists, "Exp1_Substitution")
        res_kl = evaluate_distance_matrix(D_kl, ref_tree, ref_dists, "Exp2_KL")
        res_ppl = evaluate_distance_matrix(D_ppl, ref_tree, ref_dists, "Exp5_Perplexity")

        res_sub["family"] = fam_id
        res_sub["n"] = n_seqs
        res_kl["family"] = fam_id
        res_kl["n"] = n_seqs
        res_ppl["family"] = fam_id
        res_ppl["n"] = n_seqs

        all_results.extend([res_sub, res_kl, res_ppl])

        log(f"\n  Results for {fam_id} (n={n_seqs}):")
        log(f"    Exp1 (Substitution):  Mantel r = {res_sub['mantel_r']:+.4f}  nRF = {res_sub['nrf']:.4f}")
        log(f"    Exp2 (KL Divergence): Mantel r = {res_kl['mantel_r']:+.4f}  nRF = {res_kl['nrf']:.4f}")
        log(f"    Exp5 (Perplexity):    Mantel r = {res_ppl['mantel_r']:+.4f}  nRF = {res_ppl['nrf']:.4f}")

        # Incremental save after each family
        import pandas as pd
        pd.DataFrame(all_results).to_csv("data/masked_marginal_results.csv", index=False)
        log(f"  [saved {len(all_results)//3} families to data/masked_marginal_results.csv]")

    # ── Summary ──────────────────────────────────────────────────────
    log(f"\n\n{'='*70}")
    log("SUMMARY: Masked Marginal Experiments")
    log(f"{'='*70}")
    log(f"Baselines: mean-pool cosine ~0.09 Mantel, NW embedding ~0.14 Mantel")
    log(f"{'='*70}\n")

    import pandas as pd
    df = pd.DataFrame(all_results)

    for method in ["Exp1_Substitution", "Exp2_KL", "Exp5_Perplexity"]:
        sub = df[df.method == method]
        mantel_vals = sub.mantel_r.dropna()
        nrf_vals = sub.nrf.dropna()
        log(f"\n{method}:")
        log(f"  Mantel r:  mean={mantel_vals.mean():.4f}  median={mantel_vals.median():.4f}  "
            f"min={mantel_vals.min():.4f}  max={mantel_vals.max():.4f}")
        log(f"  nRF:       mean={nrf_vals.mean():.4f}  median={nrf_vals.median():.4f}  "
            f"min={nrf_vals.min():.4f}  max={nrf_vals.max():.4f}")

    log(f"\n\nPer-family detail:")
    log(f"{'Family':>12} {'n':>4} | {'Exp1 Mantel':>12} {'Exp1 nRF':>10} | "
        f"{'Exp2 Mantel':>12} {'Exp2 nRF':>10} | {'Exp5 Mantel':>12} {'Exp5 nRF':>10}")
    log("-" * 105)

    families_seen = []
    for fam_id in df.family.unique():
        fam_df = df[df.family == fam_id]
        n = int(fam_df.n.iloc[0])
        exp1 = fam_df[fam_df.method == "Exp1_Substitution"].iloc[0]
        exp2 = fam_df[fam_df.method == "Exp2_KL"].iloc[0]
        exp5 = fam_df[fam_df.method == "Exp5_Perplexity"].iloc[0]
        log(f"{fam_id:>12} {n:>4} | {exp1.mantel_r:>+12.4f} {exp1.nrf:>10.4f} | "
            f"{exp2.mantel_r:>+12.4f} {exp2.nrf:>10.4f} | {exp5.mantel_r:>+12.4f} {exp5.nrf:>10.4f}")
        families_seen.append(fam_id)

    # Save results
    out_csv = Path("data/masked_marginal_results.csv")
    df.to_csv(out_csv, index=False)
    log(f"\nResults saved to {out_csv}")
    log(f"Total time: {time.time() - T0:.0f}s")


if __name__ == "__main__":
    main()
