# Rogue Taxon Diagnostics

Phase 1 diagnostics are designed to run before or alongside reranking. They do
not create embeddings, recompute trees, or infer missing likelihoods.

## Label Mismatch Diagnostics

`diagnose_taxon_mismatch` compares expected and observed labels and reports:

- shared labels;
- missing labels;
- extra labels;
- duplicate labels.

All lists are sorted so repeated runs produce stable output. Candidate scoring
should stop or emit a non-`ok` status when this diagnostic reports a mismatch.

## Leave-One-Out Influence

`leave_one_taxon_embedding_influence` is a heuristic for already matched
candidate-tree and embedding-artifact pairs. It:

1. scores the full candidate tree with the OU embedding likelihood;
2. prunes one taxon at a time from the candidate Newick tree;
3. scores the pruned tree with the corresponding embedding rows removed;
4. ranks taxa by `full_log_likelihood - leave_one_out_log_likelihood`.

The deltas rank taxa within one family/run. They are not absolute likelihood
comparisons across different families or taxon counts.

## Interpretation

High influence means that removing a taxon changes the embedding likelihood
more than removing other taxa in the same run. It can indicate a useful
phylogenetic signal, an embedding outlier, a label problem that survived basic
matching, or a candidate topology/branch-length issue. Treat the output as a
triage aid, not as a standalone scientific conclusion.
