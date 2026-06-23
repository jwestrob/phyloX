"""Compute TRUE masked marginals for 9 key Compara families.
L forward passes per sequence (mask each position). Slow but correct."""
import json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, "src")

T0 = time.time()
def log(msg): print(f"[{time.time()-T0:6.1f}s] {msg}", flush=True)

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
valid_aa = set(AA_ORDER)

log("Loading ESM-2 650M...")
model, alphabet = torch.hub.load("facebookresearch/esm:main", "esm2_t33_650M_UR50D")
batch_converter = alphabet.get_batch_converter()
model = model.eval().to("mps")
aa_indices = [alphabet.get_idx(aa) for aa in AA_ORDER]
mask_idx = alphabet.mask_idx
log("Model loaded")

def get_true_masked_marginals(sequence, batch_size=16):
    """TRUE masked marginals: mask each position, get predicted distribution."""
    _, _, base_tokens = batch_converter([("seq", sequence)])
    base_tokens = base_tokens.squeeze(0)  # (L+2,)
    L = len(sequence)

    all_logprobs = np.zeros((L, 20), dtype=np.float32)

    for start in range(0, L, batch_size):
        end = min(start + batch_size, L)
        batch = []
        for pos in range(start, end):
            masked = base_tokens.clone()
            masked[pos + 1] = mask_idx  # +1 for BOS
            batch.append(masked)

        batch_tensor = torch.stack(batch).to("mps")
        with torch.no_grad():
            logits = model(batch_tensor)["logits"]  # (B, L+2, vocab)

        for i, pos in enumerate(range(start, end)):
            pos_logits = logits[i, pos + 1, aa_indices]
            log_probs = torch.log_softmax(pos_logits, dim=-1)
            all_logprobs[pos] = log_probs.cpu().numpy()

    return all_logprobs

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

# The 9 key families
target_families = [
    "EC018179", "EC018188", "EC018195", "EC018210",
    "EC018224", "EC018228", "EC018129",
    "EC018119", "EC018175",  # additional strong ones from the survey
]

families_dir = Path("data/ensembl_compara/families")

for fi, fam_id in enumerate(target_families):
    fam_dir = families_dir / fam_id
    cache_path = fam_dir / "true_marginals.npz"

    if cache_path.exists():
        log(f"[{fi+1:2d}/{len(target_families)}] {fam_id} — cached")
        continue

    if not (fam_dir / "seqs.faa").exists():
        log(f"[{fi+1:2d}/{len(target_families)}] {fam_id} — no seqs")
        continue

    records = parse_fasta(str(fam_dir / "seqs.faa"))
    seqs = ["".join(c for c in s if c in valid_aa) for _, s in records]
    n = len(seqs)
    total_residues = sum(len(s) for s in seqs)

    log(f"[{fi+1:2d}/{len(target_families)}] {fam_id} n={n}, {total_residues} total residues...")

    t0 = time.time()
    marginals = []
    for si, seq in enumerate(seqs):
        m = get_true_masked_marginals(seq)
        marginals.append(m)
        if (si + 1) % 5 == 0 or si == n - 1:
            elapsed = time.time() - t0
            log(f"  seq {si+1}/{n} ({elapsed:.0f}s)")

    np.savez(cache_path, marginals=np.array(marginals, dtype=object))
    dt = time.time() - t0
    log(f"  Done: {dt:.0f}s ({total_residues/dt:.0f} pos/s)")

log(f"\nAll done. Time: {time.time()-T0:.0f}s")
