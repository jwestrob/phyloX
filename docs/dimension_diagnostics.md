# Dimension Diagnostics

Dimension diagnostics summarize validated hidden-state embedding artifacts
without running full tree search or full science experiments.

`summarize_embedding_dimensions` reports:

- observed count per dimension;
- coverage fraction per dimension;
- mean, variance, interquartile range, minimum, and maximum over observed
  values;
- partition-level coverage and variance summaries.

These summaries help identify dimensions that may dominate OU scoring, have
poor coverage, or encode little variation. They do not by themselves establish
phylogenetic signal. A high-variance dimension can reflect useful signal,
batch effects, representation artifacts, or rogue taxa.

Use this diagnostic before real pilot reranking to check:

- whether all dimensions have adequate observed coverage;
- whether a small number of dimensions have extreme spread;
- whether `dim_to_partition` is shaped as expected;
- whether masked values are isolated to expected taxa/dimensions.

Do not use these summaries as a replacement for candidate-tree likelihood
comparison, RF/nRF evaluation, or downstream biological interpretation.
