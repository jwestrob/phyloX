#!/usr/bin/env python3
"""
Test whether the pLM phylogenetics advantage tracks SEQUENCE DIVERGENCE
(mean pairwise identity) rather than taxon count, across the 182-family benchmark.

Pure file-reading analysis: compute mean pairwise identity from precomputed MSAs,
merge with precomputed nRF results, re-stratify by identity.
"""
import os, sys, csv, glob, random
import numpy as np

random.seed(0)
np.random.seed(0)

ROOT = "/Users/jacob/Documents/Sandbox/phyloX"
FAM_DIR = os.path.join(ROOT, "data/ensembl_compara/families")
SCALE = os.path.join(ROOT, "data/ensembl_compara/scale_benchmark.csv")
TRIPLE = os.path.join(ROOT, "data/ensembl_compara/triple_benchmark.csv")
OUT = os.path.join(ROOT, "data/ensembl_compara/divergence_benchmark.csv")

GAP = set("-.")


def read_fasta(path):
    seqs = []
    name = None
    buf = []
    with open(path) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if name is not None:
                    seqs.append("".join(buf).upper())
                name = line[1:]
                buf = []
            else:
                buf.append(line)
    if name is not None:
        seqs.append("".join(buf).upper())
    return seqs


def mean_pairwise_identity(path, max_pairs=20000):
    """Identity per pair = (# cols both non-gap & equal) / (# cols both non-gap).
    Average over all pairs. Sample pairs if more than max_pairs."""
    seqs = read_fasta(path)
    n = len(seqs)
    if n < 2:
        return np.nan, n, False
    # encode as uint8 arrays; gaps -> 0 sentinel
    L = max(len(s) for s in seqs)
    arr = np.zeros((n, L), dtype=np.uint8)
    gapmask = np.zeros((n, L), dtype=bool)  # True = residue (non-gap)
    for i, s in enumerate(seqs):
        for j, ch in enumerate(s):
            if ch in GAP:
                arr[i, j] = 0
                gapmask[i, j] = False
            else:
                arr[i, j] = ord(ch)
                gapmask[i, j] = True

    all_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    sampled = False
    if len(all_pairs) > max_pairs:
        all_pairs = random.sample(all_pairs, max_pairs)
        sampled = True

    ids = []
    for i, j in all_pairs:
        both = gapmask[i] & gapmask[j]
        denom = int(both.sum())
        if denom == 0:
            continue
        eq = int(np.count_nonzero((arr[i] == arr[j]) & both))
        ids.append(eq / denom)
    if not ids:
        return np.nan, n, sampled
    return float(np.mean(ids)), n, sampled


def load_csv(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def pearson(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 3:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def rankdata(a):
    a = np.asarray(a, float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), float)
    ranks[order] = np.arange(1, len(a) + 1)
    # average ties
    _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts))
    np.add.at(sums, inv, ranks)
    avg = sums / counts
    return avg[inv]


def spearman(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 3:
        return np.nan
    return pearson(rankdata(x), rankdata(y))


def partial_corr(x, y, z):
    """Partial correlation of x,y controlling for z via residualization."""
    x = np.asarray(x, float); y = np.asarray(y, float); z = np.asarray(z, float)
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    x, y, z = x[m], y[m], z[m]
    Z = np.column_stack([np.ones(len(z)), z])
    bx, _, _, _ = np.linalg.lstsq(Z, x, rcond=None)
    by, _, _, _ = np.linalg.lstsq(Z, y, rcond=None)
    rx = x - Z @ bx
    ry = y - Z @ by
    return pearson(rx, ry)


def boot_ci(x, y, fn, nboot=1000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float); y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    n = len(x)
    vals = []
    for _ in range(nboot):
        idx = rng.integers(0, n, n)
        vals.append(fn(x[idx], y[idx]))
    vals = np.array([v for v in vals if np.isfinite(v)])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def wtl(a, b):
    """Wins/Ties/Losses for 'a' (lower nRF is better). Win = a < b."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    w = int(np.sum(a < b)); t = int(np.sum(a == b)); l = int(np.sum(a > b))
    return w, t, l


def main():
    print("Loading benchmark CSVs...", flush=True)
    scale = load_csv(SCALE)
    triple = load_csv(TRIPLE)
    triple_id = {r["family"]: float(r["mean_id"]) for r in triple}

    print(f"Computing mean pairwise identity for {len(scale)} families...", flush=True)
    rows = []
    sampled_fams = []
    for k, r in enumerate(scale):
        fam = r["family"]
        msa = os.path.join(FAM_DIR, fam, "mafft_aligned.faa")
        mid, n_seqs, sampled = mean_pairwise_identity(msa)
        if sampled:
            sampled_fams.append(fam)
        rows.append({
            "family": fam,
            "n": int(r["n"]),
            "n_seqs": n_seqs,
            "mean_id": mid,
            "nrf_std": float(r["nrf_std"]),
            "nrf_c20": float(r["nrf_c20"]),
            "nrf_esm20": float(r["nrf_esm20"]),
        })
        if (k + 1) % 20 == 0:
            print(f"  {k+1}/{len(scale)} done", flush=True)
    print(f"  {len(scale)}/{len(scale)} done", flush=True)
    if sampled_fams:
        print(f"NOTE: pair-sampled (>20000 pairs) families: {sampled_fams}", flush=True)
    else:
        print("All families: exhaustive pairwise (no sampling).", flush=True)

    # ---- SANITY CHECK ----
    print("\n=== SANITY CHECK vs triple_benchmark mean_id ===", flush=True)
    mine, stored = [], []
    for r in rows:
        if r["family"] in triple_id and np.isfinite(r["mean_id"]):
            mine.append(r["mean_id"]); stored.append(triple_id[r["family"]])
    rsane = pearson(mine, stored)
    print(f"  matched families: {len(mine)}", flush=True)
    print(f"  Pearson r(mine, stored) = {rsane:.4f}", flush=True)
    diffs = np.array(mine) - np.array(stored)
    print(f"  mean abs diff = {np.mean(np.abs(diffs)):.4f}, max abs diff = {np.max(np.abs(diffs)):.4f}", flush=True)
    if rsane < 0.9:
        print("!!! SANITY CHECK FAILED (r<0.9). STOPPING. !!!", flush=True)
        sys.exit(1)
    print("  PASS (r>0.9)", flush=True)

    # ---- write merged table ----
    with open(OUT, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["family", "n", "mean_id", "nrf_std", "nrf_c20", "nrf_esm20"])
        for r in rows:
            w.writerow([r["family"], r["n"], f"{r['mean_id']:.6f}",
                        r["nrf_std"], r["nrf_c20"], r["nrf_esm20"]])
    print(f"\nWrote {OUT}", flush=True)

    # arrays
    fam = np.array([r["family"] for r in rows])
    n = np.array([r["n"] for r in rows], float)
    mid = np.array([r["mean_id"] for r in rows], float)
    std = np.array([r["nrf_std"] for r in rows], float)
    c20 = np.array([r["nrf_c20"] for r in rows], float)
    esm = np.array([r["nrf_esm20"] for r in rows], float)

    adv_std = std - esm   # >0 => esm better than std
    adv_c20 = c20 - esm   # >0 => esm better than c20
    d_esm_std = esm - std  # ΔnRF(esm-std), <0 => esm better
    d_esm_c20 = esm - c20

    # ---- stratification ----
    print("\n=== STRATIFICATION BY mean_id ===", flush=True)
    bins = [(-0.01, 0.25), (0.25, 0.35), (0.35, 0.45), (0.45, 0.60), (0.60, 1.01)]
    labels = ["<0.25", "0.25-0.35", "0.35-0.45", "0.45-0.60", ">0.60"]
    strat_table = []
    header = f"{'bin':<11} {'nfam':>4} {'esm-vs-std W/T/L':>16} {'esm-vs-c20 W/T/L':>16} {'mean dNRF(e-s)':>14} {'mean dNRF(e-c)':>14} {'mid_mean':>8}"
    print(header, flush=True)
    for (lo, hi), lab in zip(bins, labels):
        m = (mid > lo) & (mid <= hi)
        nf = int(m.sum())
        if nf == 0:
            print(f"{lab:<11} {0:>4}", flush=True)
            strat_table.append((lab, 0, (0,0,0), (0,0,0), np.nan, np.nan, np.nan))
            continue
        ws = wtl(esm[m], std[m])
        wc = wtl(esm[m], c20[m])
        dms = float(np.mean(d_esm_std[m]))
        dmc = float(np.mean(d_esm_c20[m]))
        midm = float(np.mean(mid[m]))
        print(f"{lab:<11} {nf:>4} {f'{ws[0]}/{ws[1]}/{ws[2]}':>16} {f'{wc[0]}/{wc[1]}/{wc[2]}':>16} {dms:>14.4f} {dmc:>14.4f} {midm:>8.3f}", flush=True)
        strat_table.append((lab, nf, ws, wc, dms, dmc, midm))

    # ---- correlations ----
    print("\n=== CORRELATIONS: advantage vs mean_id ===", flush=True)
    res = {}
    for name, adv in [("adv_over_std (std-esm)", adv_std), ("adv_over_c20 (c20-esm)", adv_c20)]:
        rp = pearson(adv, mid)
        rs = spearman(adv, mid)
        ci_p = boot_ci(adv, mid, pearson, 1000, seed=1)
        ci_s = boot_ci(adv, mid, spearman, 1000, seed=2)
        res[name] = (rp, rs, ci_p, ci_s)
        print(f"  {name}:", flush=True)
        print(f"    Pearson  r = {rp:+.4f}  95% CI [{ci_p[0]:+.4f}, {ci_p[1]:+.4f}]", flush=True)
        print(f"    Spearman r = {rs:+.4f}  95% CI [{ci_s[0]:+.4f}, {ci_s[1]:+.4f}]", flush=True)
        print(f"    (negative => pLM advantage GROWS as identity DROPS)", flush=True)

    # ---- divergence vs taxon count ----
    print("\n=== DIVERGENCE vs TAXON COUNT as predictor of pLM advantage ===", flush=True)
    for name, adv in [("adv_over_std", adv_std), ("adv_over_c20", adv_c20)]:
        r_n = pearson(adv, n)
        r_id = pearson(adv, mid)
        pc = partial_corr(adv, mid, n)
        pc_n = partial_corr(adv, n, mid)
        print(f"  {name}:", flush=True)
        print(f"    Pearson(adv, n)        = {r_n:+.4f}", flush=True)
        print(f"    Pearson(adv, mean_id)  = {r_id:+.4f}", flush=True)
        print(f"    partial(adv, mean_id | n) = {pc:+.4f}", flush=True)
        print(f"    partial(adv, n | mean_id) = {pc_n:+.4f}", flush=True)
    print(f"  corr(n, mean_id) = {pearson(n, mid):+.4f}", flush=True)

    # ---- crossover identity ----
    print("\n=== CROSSOVER IDENTITY (where mean dNRF(esm-std) changes sign) ===", flush=True)
    # bin-mean interpolation
    pts = [(s[6], s[4]) for s in strat_table if s[1] > 0 and np.isfinite(s[6])]
    pts.sort()
    crossover = None
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if (y0 <= 0 <= y1) or (y0 >= 0 >= y1):
            if y1 != y0:
                crossover = x0 + (0 - y0) * (x1 - x0) / (y1 - y0)
                break
    print(f"  bin (mid_mean, mean dNRF(e-s)): {[(round(a,3), round(b,4)) for a,b in pts]}", flush=True)
    # also linear fit dNRF(e-s) ~ mean_id
    A = np.column_stack([np.ones(len(mid)), mid])
    coef, _, _, _ = np.linalg.lstsq(A, d_esm_std, rcond=None)
    lin_cross = -coef[0] / coef[1] if coef[1] != 0 else np.nan
    print(f"  bin-interpolated crossover identity = {crossover if crossover is None else round(crossover,3)}", flush=True)
    print(f"  linear-fit crossover identity       = {lin_cross:.3f}  (dNRF = {coef[0]:.4f} + {coef[1]:.4f}*id)", flush=True)
    print("  CAVEAT: small per-bin n; crossover is approximate.", flush=True)

    print("\nDONE.", flush=True)


if __name__ == "__main__":
    main()
