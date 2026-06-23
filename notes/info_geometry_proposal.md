# Information Geometry for Phylogenetic Signal Extraction from pLM Embeddings

## Core Idea

Use information geometry (Amari's framework) to learn a **phylogenetically natural metric** on protein language model embedding space, rather than assuming L2 is the right distance. The Fisher information matrix of per-dimension OU process fits identifies which embedding dimensions carry phylogenetic signal versus functional/structural constraint, enabling a principled reweighting of embedding distances for tree inference.

## Background & Motivation

pLM embeddings encode multiple signals simultaneously: evolutionary history, functional constraint, structural similarity, training biases. Euclidean distance treats all dimensions equally. Some dimensions will be high-drift (σ dominates α in an OU process) — these accumulate phylogenetic signal. Others will be high-constraint (α dominates) — these converge regardless of ancestry (functional signal, not phylogenetic). We want to separate these.

## Method

### Phase 1: Per-dimension OU analysis (requires reference trees)

1. Take per-protein ESM embeddings for each of ~160 Ensembl Compara families
2. Using C20 reference trees (already being computed), fit a **univariate OU process on each embedding dimension** independently
   - Likelihood for univariate OU on a known tree is closed-form (matrix exponentiation per branch)
   - Dimensions are independent → trivially parallel
   - R packages `OUwie`/`phylolm` or direct Python implementation
3. Compute **Fisher information for the drift parameter** in each dimension (second derivative of log-likelihood, analytically tractable for OU)
4. This yields a weight vector over embedding dimensions

### Phase 2: Fisher-weighted tree reconstruction

1. Recompute pairwise distances using Fisher-derived dimension weights
2. Run NJ on reweighted distances
3. Compare to C20 reference trees (Robinson-Foulds, normalized quartet distance)
4. Benchmark against raw L2-NJ as baseline

### Phase 3: Cross-family dimension consistency analysis (the real prize)

1. Scan across all 160 families for **embedding dimensions that are consistently high-drift or consistently high-constraint**
2. If consistent dimensions exist → ESM has partitioned its representation space such that some dimensions reliably track ancestry, others track function
3. **Ablation test**: compute distances from only-phylogenetic dims vs only-constrained dims
   - Phylogenetic dims should recover trees well, fail at function prediction
   - Constrained dims should cluster by function, produce garbage trees
   - Clean separation = decomposable geometric structure in embedding space = representation learning result, not just phylogenetics

## Key References

- Amari & Nagaoka, *Methods of Information Geometry* (mathematical foundations)
- Amari, *Information Geometry and Its Applications* (broader treatment)
- Frank Nielsen's work on Bregman divergences and computational information geometry
- Connect to existing Khopesh OU-process framework

## Relationship to Other phyloX Work

- C20 reference trees: prerequisite, already in progress (~160 families, size-stratified by alignment column count)
- GMM site frequency models: the GMM components from ESM residuals may correspond to empirical profile mixture categories — a parallel validation
- If the dimension decomposition works, it provides theoretical grounding for *why* certain embedding distances work for phylogenetics (Khopesh) and a principled way to improve them

## Implementation Notes

- Per-dimension OU fits are cheap once trees exist — closed-form likelihood, trivially parallel
- Entire pipeline is probably a weekend of implementation
- For guide trees when no reference is available: L2-NJ is sufficient, or iterate (L2-NJ → OU fit → reweight → rebuild → refit, EM-style)
- First paper version should use MSA-based reference trees to avoid circularity; fully alignment-free iterative version is a follow-up

## Expected Outcome

Result is interesting regardless of direction:
- **Consistent decomposition found** → strong story about embedding geometry reflecting evolutionary biology
- **No clean decomposition** → also informative about how pLMs represent biology (entangled rather than factored)
