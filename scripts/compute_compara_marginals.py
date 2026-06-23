"""Compute pseudo-likelihood marginals for Ensembl Compara families.
Single forward pass per sequence — fast. Save to disk for OU experiments."""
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
log("Model loaded")

def get_pseudo_logprobs(sequence):
    _, _, tokens = batch_converter([("seq", sequence)])
    tokens = tokens.to("mps")
    with torch.no_grad():
        logits = model(tokens)["logits"][0, 1:-1, aa_indices]
    return torch.log_softmax(logits, dim=-1).cpu().numpy().astype(np.float32)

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

# Use the 50 families from the IQ-TREE benchmark
families_dir = Path("data/ensembl_compara/families")
ready = []
for d in sorted(families_dir.iterdir()):
    if (d / "iqtree.treefile").exists() and (d / "seqs.faa").exists():
        meta = json.loads((d / "metadata.json").read_text())
        if meta["n_seqs"] <= 15:
            ready.append(d)
    if len(ready) >= 50: break

log(f"Computing marginals for {len(ready)} families")

for fi, fam_dir in enumerate(ready):
    fam_id = fam_dir.name
    cache_path = fam_dir / "marginals.npz"
    if cache_path.exists():
        log(f"[{fi+1:3d}] {fam_id} — cached")
        continue

    records = parse_fasta(str(fam_dir / "seqs.faa"))
    seqs = ["".join(c for c in s if c in valid_aa) for _, s in records]

    if any(len(s) == 0 for s in seqs):
        log(f"[{fi+1:3d}] {fam_id} — empty seq, skip")
        continue

    t0 = time.time()
    marginals = [get_pseudo_logprobs(s) for s in seqs]
    np.savez(cache_path, marginals=np.array(marginals, dtype=object))
    dt = time.time() - t0
    log(f"[{fi+1:3d}] {fam_id} n={len(seqs):>2} ({dt:.1f}s)")

log(f"\nDone. Time: {time.time()-T0:.0f}s")
