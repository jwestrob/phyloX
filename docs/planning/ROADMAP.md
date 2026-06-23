# Khopesh Roadmap

This roadmap tracks infrastructure-first work for Khopesh Phase 1: a prototype
that reranks candidate trees using both sequence likelihood artifacts and an OU
likelihood over ESM hidden-state embeddings.

## M0: Planning Infrastructure

Goal: make the multi-agent workflow usable before implementation starts.

- Create planning docs and task board.
- Record ownership rules and handoff format.
- Document local data availability and mismatches.
- Seed Phase 1 tasks with acceptance criteria.

Exit criteria:

- `docs/planning/` exists with README, roadmap, task board, ownership, and
  handoff template.
- The first implementation task can be claimed without ambiguity.

## M1: Artifact Contracts and I/O

Goal: define the data interfaces before scoring logic depends on them.

- Labeled Newick tree loading and taxon matching utilities.
- Embedding artifact contract for taxon-by-dimension hidden-state arrays.
- Loaders that validate labels, dimensions, missing taxa, and provenance.
- Discovery of Ensembl candidate trees and IQ-TREE likelihood artifacts.

Exit criteria:

- Unit tests cover tree/taxon matching and embedding artifact validation.
- Discovery code reports available artifacts without inventing missing inputs.

## M2: Embedding Likelihood Scorer

Goal: implement a local scorer for continuous ESM traits on candidate trees.

- Reuse `src/khopesh/ou_likelihood.py` and `src/khopesh/tree.py`.
- Score taxon-aligned embeddings against rooted or root-handled candidate trees.
- Emit interpretable per-family and per-tree score tables.
- Keep model assumptions explicit: continuous traits, OU/Brownian-style kernels,
  no profile-mixture substitution modeling.

Exit criteria:

- Small deterministic tests exercise the scorer on minimal fixtures.
- CLI can score provided embeddings and candidate trees without side effects.

## M3: Joint Reranking Prototype

Goal: combine sequence likelihood artifacts with embedding likelihood scores.

- Parse IQ-TREE result/log files where local artifacts already exist.
- Normalize and join candidate tree identifiers, taxa, and scores.
- Provide a joint reranking CLI with CSV/JSON output.
- Include failure modes for missing embeddings or incomplete candidate clouds.

Exit criteria:

- CLI produces stable output schemas for available local fixture data.
- Local smoke tests demonstrate behavior on real file layouts without full runs.

## M4: Diagnostics and Remote Preparation

Goal: prepare the remote H200 work and local diagnostics needed for real runs.

- Document H200 embedding-generation recipe and expected artifact contract.
- Add dimension diagnostics for alpha/spread/signal summaries.
- Add rogue-taxon diagnostics for taxon mismatch and influence checks.
- Document which local datasets can and cannot answer Phase 1 questions.

Exit criteria:

- Remote recipe is executable in principle without local ESM recomputation.
- Diagnostics are runnable on small fixtures and ready for regenerated artifacts.

## M5: Documentation and Phase 1 Review

Goal: make the prototype understandable and ready for science runs.

- Document model, assumptions, limitations, and output interpretation.
- Summarize what is validated locally versus deferred to H200 runs.
- Identify next experiments: layer sweep, dimension selection, larger families,
  and candidate-tree expansion.

Exit criteria:

- Phase 1 docs describe the infrastructure, constraints, and next run plan.
- Task board has no untriaged blockers for remote-scale execution.

