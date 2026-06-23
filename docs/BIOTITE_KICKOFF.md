# Khopesh / phyloX — biotite session kickoff

**Purpose:** bootstrap a fresh Claude session on biotite to execute the next phase of
the Khopesh pLM-phylogenetics project. Read this file top to bottom before doing
anything. It contains the reframed thesis, the two findings that justify the
restart, the data-porting manifest, and four concrete work directions with specs.

**Date authored:** 2026-06-23 (Mac session, jwestrob). Branch: `codex/codex/khp1-008`.

---

## 0. One-paragraph project state

Khopesh asks whether protein-language-model (ESM-2) signals improve phylogenetic
inference over classical maximum-likelihood (LG+G4) and statistical profile
mixtures (C20). After a week-long sprint (Mar 2026) the project was paused. On
re-inspection (Jun 2026) we verified the benchmark is **not circular** (the
reference trees are Ensembl Compara *species-tree-reconciled gene trees*, pulled
from `protein_trees.emf.gz` — independent of our IQ-TREE runs), re-cut the
benchmark by sequence divergence, and ran a literature/novelty review. The result:
the **losing** claim (pLM beats ML outright) is correctly dead, but a **narrower,
novel claim survived and aligns with the cleanest white space in the literature.**
This doc is the plan to harden it into a paper.

---

## 1. The reframed thesis (what we are actually claiming)

> **An ESM-2–derived empirical profile mixture model (ESM-20) for ML phylogenetics
> that outperforms statistical mixtures (C20) specifically on diverged, data-poor
> families — where C20's profiles cannot be reliably estimated — motivated by an
> information-geometry decomposition of ESM-2 embedding space.**

Mechanism: ESM-2 is a *constraint-pattern generator*. We do **not** claim raw
embeddings recover phylogeny (they don't — our NW-distance Mantel was 0.14). We use
ESM-2 only to define WHAT site-constraint patterns exist; the alignment decides
WHICH pattern each site follows (mixture model). This directly answers the
skeptics' paper ("Evolutionary Reasoning Does Not Arise in Standard pLM Usage,"
NeurIPS 2025) instead of contradicting it.

### The two findings that justify the restart

**Finding A — divergence re-stratification (n=182, `scripts/divergence_analysis.py`,
`data/ensembl_compara/divergence_benchmark.csv`):**
- Identity computation validated: r=0.98 vs stored `triple_benchmark.csv` identities.
- **ESM-20 vs C20:** corr(advantage, identity) = **−0.30** (Pearson), CI excludes
  zero, and it **survives controlling for taxon count** (partial −0.29; n's effect
  collapses to −0.05). Identity, not taxon count, is the real predictor.
- **ESM-20 vs Std (LG+G4):** weakened to −0.12, bootstrap CI crosses zero → NOT
  significant. We do **not** claim ESM beats plain ML.
- Verdict: **HOLDS vs C20 / WEAKENS vs Std.** Build on the C20 comparison.
- **Known weakness:** the diverged tail is undersampled — only 2 families <0.25
  identity, 13 in 0.25–0.35. The entire surviving claim rests on this thin bin.
  *This is what Direction 1 fixes and is the make-or-break experiment.*

**Finding B — literature/novelty review (verdicts per claim):**
- *Embeddings → trees (general):* ALREADY PUBLISHED. Liang et al. "Do protein
  language models learn phylogeny?" (Briefings in Bioinformatics 2025; PMC11847157),
  Phyla (mims-harvard 2025), Phyloformer (MBE 2025). Table-stakes, cite them.
- *Divergence-dependent advantage (twilight zone):* PARTIALLY COVERED + **biggest
  novelty risk.** Liang already reports ESM-2's "sweet spot for highly divergent
  sequences" — but only correlates embeddings vs LG distances (treats LG as truth);
  never claims pLM > ML accuracy and never builds a mixture. Cite prominently;
  position our contribution as what Liang did NOT do.
- *Masked-marginal substitution distance (Mantel):* APPARENTLY NOVEL. No prior art
  using masked-marginal distributions as a pairwise phylogenetic distance.
- *ESM-20 empirical profile mixture in IQ-TREE vs C20:* **APPARENTLY NOVEL — cleanest
  white space.** The 2025 *Trends in Substitution Models* review states "almost no
  substitution models of protein evolution based on machine learning/AI have been
  developed to date." This is the headline method contribution.
- *Per-dimension OU / Fisher-weighting (info geometry):* APPARENTLY NOVEL.
  Differentiate from Liang's correlation-thresholded "<10% of neurons" finding —
  ours is model-based (α-spread from OU fits), not correlation thresholding.

**Must-cite papers:** Liang et al. BIB 2025 (PMC11847157); Phyla (mims-harvard);
Phyloformer (MBE 2025 msaf051); "Evolutionary Reasoning Does Not Arise" (NeurIPS
2025, PMC11785049); Quang et al. 2008 (C20, Bioinformatics 24:2317); Trends in
Substitution Models (Mol Phylogenet Evol 2025).

---

## 2. DATA PORTING — read before running experiments

**Do NOT assume `git clone` gives you the data.** We just untracked ~22 GB of
binaries (commit `2e0a2521`). The clone (~294 MB) gives code, scripts, planning
docs, CSVs, `.nex` models, and the *text* subset of families (`metadata.json`,
`ref_tree.nwk`, `mafft_aligned.faa`, `seqs.faa`). It does **NOT** include:

| Missing after clone | Size | Needed for |
|---|---|---|
| `data/ensembl_compara/protein_trees.emf.gz` (source: 10,869 families + ref trees) | 170 MB | Direction 1 (mining new families) |
| `data/ensembl_compara/protein_seqs.fasta.gz` (source sequences) | 872 MB | Direction 1 |
| `families/*/marginals.npz` (computed pseudo-LL marginals, 182 fams) | 143 MB | Dir 1,2,3 (avoid GPU recompute) |
| `families/*/iqtree_c20.treefile` (EXPENSIVE C20 trees, 182, **0 tracked**) | small | Dir 1,3 (avoid expensive recompute) |
| `families/*/iqtree_esm20.treefile` (182, 0 tracked) | small | Dir 1,3 |
| `data/ensembl_compara/info_geometry_1280d/` (per-family α matrices, all .npz) | 29 MB | Direction 4 |

**Simplest correct port:** after cloning, rsync the entire `data/ensembl_compara/`
directory (1.5 GB). It contains the source archives, all 182 complete families
(marginals + std/c20/esm20 trees), and the info-geometry arrays — everything the
four Compara directions need, in one shot. The Mac session will run this once you
provide the biotite repo path; the command will be:

```bash
# RUN FROM THE MAC (jwestrob's laptop), filling the biotite clone:
rsync -avh --progress \
  ~/Documents/Sandbox/phyloX/data/ensembl_compara/ \
  jwestrob@biotite.berkeley.edu:<BIOTITE_REPO_PATH>/data/ensembl_compara/
```

**Do NOT port (regenerate on biotite GPU if a TreeFam experiment is revived):**
`data/perresidue_650m/` (20 GB TreeFam per-residue embeddings), `data/goldtrees/`
(421 MB TreeFam), `data/benchmark_*` (ESM-C-era). None are used by the four
Compara directions below.

**Verify after port:**
```bash
find data/ensembl_compara/families -name iqtree_c20.treefile | wc -l   # expect 182
find data/ensembl_compara/families -name marginals.npz | wc -l         # expect 182
ls -lh data/ensembl_compara/protein_trees.emf.gz                       # expect ~170M
```

---

## 3. Environment on biotite

- SSH: `ssh jwestrob@biotite.berkeley.edu` (account is `jwestrob`, do not omit).
- Conda envs (from Mac notes — verify they exist / recreate from repo): `iqtree_env`
  (IQ-TREE 2), `revbayes_env` (RevBayes; note its OU impl was broken/NaN — low
  priority). ESM-2 needs a torch env with **CUDA** (biotite has GPUs — this is why
  we moved here; the Mac was MPS-throttled to one job at a time).
- **NEVER run `find`/`du`/`grep -r` over `/home/jwestrob`, `/groups/banfield`, or
  `/`** — huge shared filesystems. Scope every search tightly to the repo or a
  known path.
- Print progress with `flush=True` in long scripts. Do **not** set timeouts on
  IQ-TREE or any long compute. Chain dependent jobs automatically; don't idle
  waiting for the user. Parallelize heavy loops (joblib), but respect GPU
  one-job-at-a-time discipline for model inference.

---

## 4. Work directions (ranked; do them in order)

### Direction 1 — Enrich the diverged tail (MAKE-OR-BREAK, do first)

The surviving claim lives in an undersampled regime. Mine the 10,869-family Compara
pool (`protein_trees.emf.gz` + `protein_seqs.fasta.gz`) for **50–100 NEW families
with mean pairwise identity < ~0.35** that are NOT already in the 182-family set,
then run the full Std / C20 / ESM-20 pipeline and re-test ESM-20-vs-C20 in the
diverged regime.

- Pipeline per family (scripts already exist): `parse_ensembl_compara.py` →
  `extract_family_seqs.py` → MAFFT → `compute_marginals_scale.py` (GPU, ESM-2) →
  `build_esm2_mixture.py` / use global `esm_mixture.nex` → `iqtree_triple_benchmark_scale.py`.
- Filter candidates by identity *before* the expensive steps (compute identity from
  a quick MSA or k-mer proxy; the function is in `scripts/divergence_analysis.py`).
- Selection rigor: stratify the new set across the <0.35 band; avoid re-using the
  existing 182; record family IDs and identities.
- **Decision rule (pre-register it):** if corr(ESM-20-advantage-over-C20, identity)
  stays negative and its bootstrap CI excludes zero on the enriched set, AND ESM-20
  wins the <0.35 bin by paired test (Wilcoxon on per-family ΔnRF), the claim is
  real → write the paper. If it evaporates with more data, kill it cleanly.
- Cost: GPU forward passes for marginals (the bottleneck) + IQ-TREE (CPU; C20 is the
  expensive model — parallelize across families, one IQ-TREE per core).

### Direction 2 — Scale masked-marginal substitution distance (novel, Claim 3)

The single best raw phylogenetic signal we ever saw (Mantel r=0.94 on TF101068) but
only tested on 3 families and never built into a tree pipeline. It's apparently
novel. On biotite GPU this is cheap.

- Compute masked marginals (`true_marginals_compara.py` does L forward passes per
  seq; was 150s/seq on MPS — fast on CUDA). Score pairs by cross-entropy of
  observed AA under the partner's masked distribution at each aligned column.
- Build distance matrix → NJ → compare nRF to ref tree, across the
  divergence-stratified set. Report Mantel r vs identity (does the signal
  concentrate in the twilight zone too?).
- This is a second, independent pLM phylogenetic signal — strengthens the paper.

### Direction 3 — Clean ESM-20-vs-C20 statistics + ensemble probe (CPU, consolidate)

- Lock the headline: paired Wilcoxon ΔnRF by identity bin, ESM-20 vs C20 and vs Std,
  with the partial-correlation result. Make the divergence figure the centerpiece.
- **Decompose nRF by split depth** (untested): does ESM-20 rescue *deep/saturated*
  splits while losing shallow ones? Trees already exist — cheap. If yes, the value
  is depth-concentrated even where net nRF ties.
- **Ensemble/conditional probe** (untested, the deployment path): on LG+G4 branches
  with low UFBoot support, does the ESM signal agree with the Compara reference
  above chance? If pLM is informative *conditional on classical uncertainty*, it
  ships as a tie-breaker even while losing head-to-head.

### Direction 4 — Deepen the info-geometry / OU decomposition (novel, Claim 5)

- We have per-dimension OU fits on 1280-D ESM-2 space (40× α spread; high α =
  phylogenetically informative — inverted vs sequence space). Data in
  `info_geometry_1280d/`; scripts `info_geometry_1280d.py`,
  `info_geometry_weighted_nj_v2.py`.
- Untried: layer sweep on info geometry (only layer 33 tested); per-family (not
  global) dimension weighting for NJ; using α to *select* columns/dims (not just
  weight them); Fisher-information weighting derived analytically from the OU fit.
- Differentiate explicitly from Liang's correlation-thresholded neuron selection:
  ours is a model-based (OU α / Fisher) framework, not thresholding.

**Stretch (separate paper, do not merge):** the Felsenstein↔PCM thesis (Pagel's λ,
PGLS, OU-on-structure, effective sample size) bridging strategy-family nulls and
comparative biology — see vault `2026-05-27_felsenstein-phylo-comparative-methods-trading-nulls.md`.

---

## 5. Key files index

- `data/ensembl_compara/divergence_benchmark.csv` — n=182 merged (identity + nRFs). NEW.
- `scripts/divergence_analysis.py` — identity computation + stratification. NEW.
- `data/ensembl_compara/scale_benchmark.csv` — 182-family Std/C20/ESM-20 nRF + LL.
- `data/ensembl_compara/triple_benchmark.csv` — original 50, has real `mean_id`.
- `data/ensembl_compara/esm_mixture.nex` — global ESM-20 mixture model definition.
- `data/ensembl_compara/info_geometry_1280d/` — per-family α matrices (PORT via rsync).
- `data/ensembl_compara/families/<EC>/` — per-family: `mafft_aligned.faa`, `seqs.faa`,
  `ref_tree.nwk` (Compara gold), `metadata.json`, `marginals.npz` (PORT),
  `iqtree*.treefile` (c20/esm20 PORT).
- Scripts: see `scripts/` (full index in vault `2026-03-23_khopesh-complete-experiment-log.md`).
- Planning: `docs/planning/{ROADMAP,TASK_BOARD,OWNERSHIP}.md`.

## 6. Rigor reminders

- The reference tree is the Compara reconciled gene tree — independent, legit. Keep
  it as the truth proxy; do NOT switch to scoring against our own IQ-TREE output
  (that would reintroduce circularity). Avoid clean-simulation/LBA tests: simulated
  sequences are OOD for ESM-2 and produce fake negatives.
- Cite Liang et al. prominently and frame contributions as what it did not do.
- Pre-register decision rules before running Direction 1; report exact counts,
  Mantel r, bootstrap CIs, paired-test p-values. Be direct about negative results.
