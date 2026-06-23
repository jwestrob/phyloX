# Ownership and Locks

This file records component ownership and temporary locks for multi-agent work.
One agent owns a task at a time, and one agent edits a file at a time.

## Component Ownership

| Area | Files | Default owner | Notes |
| --- | --- | --- | --- |
| Planning docs | `docs/planning/*` | Task owner | Update task status, locks, and handoff notes here. |
| Phase 1 docs | `docs/khopesh_phase1_joint_likelihood.md`, related docs | Task owner | Keep model limitations and data constraints explicit. |
| Tree I/O and labels | `src/khopesh/tree.py`, `src/khopesh/datasets/common.py` | Task owner | Coordinate before changing parser semantics used by CLI/tests. |
| OU likelihood | `src/khopesh/ou_likelihood.py` | Task owner | Prefer additive scorer wrappers over broad rewrites. |
| CLI | `src/khopesh/cli.py` | Task owner | Keep command surfaces stable and tested. |
| Artifact loaders | new modules under `src/khopesh/` | Task owner | Define contracts before relying on artifact shapes. |
| Discovery/parsing | new modules under `src/khopesh/` | Task owner | Discovery must report missing inputs honestly. |
| Tests/fixtures | `tests/*` | Task owner | Small deterministic fixtures only; no synthetic benchmarks beyond unit tests. |
| Local data | `data/*` | No default edits | Treat as input artifacts. Do not rewrite or regenerate by default. |
| Scripts | `scripts/*` | Task owner | Avoid adding science-run scripts unless task explicitly scopes them. |

## Temporary Locks

| File or glob | Owner | Task | Since | Reason | Release condition |
| --- | --- | --- | --- | --- | --- |
| None |  |  |  |  |  |

## Released Locks

| File or glob | Owner | Task | Released | Notes |
| --- | --- | --- | --- | --- |
| `docs/planning/*` | Codex | KHP1-001 | 2026-04-26 | Initial planning infrastructure created and handoff reported. |
| `src/khopesh/tree.py` | Codex | KHP1-002 | 2026-04-29 | Added labeled Newick loader and released after handoff. |
| `src/khopesh/datasets/common.py` | Codex | KHP1-002 | 2026-04-29 | Added deterministic taxon-label comparison and released after handoff. |
| `tests/*` | Codex | KHP1-002 | 2026-04-29 | Added focused tests and released after handoff. |
| `src/khopesh/ou_likelihood.py` | Codex | KHP1-003 | 2026-04-29 | Inspected/reused continuous-trait likelihood API; no core edits needed. |
| `src/khopesh/embedding_likelihood.py` | Codex | KHP1-003 | 2026-04-29 | Added embedding likelihood scorer and released after handoff. |
| `src/khopesh/__init__.py` | Codex | KHP1-003 | 2026-04-29 | Lazy-loaded benchmark exports and released after handoff. |
| `tests/*` | Codex | KHP1-003 | 2026-04-29 | Added focused scorer tests and released after handoff. |
| `src/khopesh/embedding_artifacts.py` | Codex | KHP1-004 | 2026-04-29 | Added strict hidden-state artifact loader and released after handoff. |
| `docs/embedding_artifact_contract.md` | Codex | KHP1-004 | 2026-04-29 | Documented `.npz` schema and released after handoff. |
| `tests/*` | Codex | KHP1-004 | 2026-04-29 | Added focused artifact loader tests and released after handoff. |
| `src/khopesh/candidate_discovery.py` | Codex | KHP1-005 | 2026-04-29 | Added read-only candidate artifact discovery and released after handoff. |
| `tests/*` | Codex | KHP1-005 | 2026-04-29 | Added focused discovery parser tests and released after handoff. |
| `src/khopesh/rerank.py` | Codex | KHP1-006 | 2026-04-29 | Added joint reranking/output module and released after handoff. |
| `src/khopesh/cli.py` | Codex | KHP1-006 | 2026-04-29 | Added rerank subcommand and released after handoff. |
| `tests/*` | Codex | KHP1-006 | 2026-04-29 | Added focused rerank/CLI tests and released after handoff. |
| `tests/*` | Codex | KHP1-007 | 2026-04-29 | Added Phase 1 local smoke test and released after handoff. |
| `docs/khopesh_phase1_joint_likelihood.md` | Codex | KHP1-011 | 2026-04-29 | Added Phase 1 model/limitations documentation and released after handoff. |
| `src/khopesh/rogue_diagnostics.py` | Codex | KHP1-010 | 2026-04-29 | Added rogue taxon diagnostics and released after handoff. |
| `docs/rogue_taxon_diagnostics.md` | Codex | KHP1-010 | 2026-04-29 | Added diagnostic interpretation docs and released after handoff. |
| `tests/*` | Codex | KHP1-010 | 2026-04-29 | Added focused rogue diagnostic tests and released after handoff. |
| `src/khopesh/dimension_diagnostics.py` | Codex | KHP1-009 | 2026-04-29 | Added dimension diagnostics and released after handoff. |
| `docs/dimension_diagnostics.md` | Codex | KHP1-009 | 2026-04-29 | Added diagnostic interpretation docs and released after handoff. |
| `tests/*` | Codex | KHP1-009 | 2026-04-29 | Added focused dimension diagnostic tests and released after handoff. |
| `docs/h200_embedding_generation_recipe.md` | Codex | KHP1-008 | 2026-04-29 | Added remote embedding-generation runbook and released after handoff. |

## Lock Rules

- Record a temporary lock before editing shared files.
- If an active lock exists, do not edit that file unless ownership is reassigned.
- Prefer adding a new module over rewriting shared core logic.
- If a task needs files outside its expected scope, update this file first.
- Remove or mark locks released during handoff.

## Data Handling Rules

- Do not fabricate missing likelihoods, candidate trees, or embeddings.
- Do not recompute ESM hidden states locally by default.
- Do not recompute IQ-TREE artifacts locally by default.
- Do not treat TreeFam pooled embeddings as a drop-in replacement for Ensembl
  candidate-tree clouds.
- Data changes require an explicit task, expected output paths, and validation.
