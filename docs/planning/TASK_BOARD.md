# Task Board

Statuses: `Todo`, `In Progress`, `Blocked`, `Review`, `Done`.

| ID | Status | Owner | Branch | Scope | Expected files | Acceptance criteria |
| --- | --- | --- | --- | --- | --- | --- |
| KHP1-001 | Done | Codex | `codex/codex/khp1-001` | Create planning docs | `docs/planning/*` | README, roadmap, task board, ownership, and handoff template exist and document Phase 1 constraints. |
| KHP1-002 | Done | Codex | `codex/codex/khp1-002` | Labeled tree I/O and taxon matching | `src/khopesh/tree.py`, `src/khopesh/datasets/common.py`, tests | Load labeled Newick trees, compare taxon sets, and report missing/extra labels deterministically. |
| KHP1-003 | Done | Codex | `codex/codex/khp1-003` | OU distance-kernel embedding likelihood scorer | `src/khopesh/ou_likelihood.py`, new scorer module, tests | Score taxon-aligned embeddings against candidate trees using continuous-trait likelihood machinery. |
| KHP1-004 | Done | Codex | `codex/codex/khp1-004` | Embedding artifact contract and loaders | new loader module, docs, tests | Define and validate `.npz`/metadata schema for taxon-by-ESM hidden-state embeddings. |
| KHP1-005 | Done | Codex | `codex/codex/khp1-005` | Ensembl candidate-tree/sequence-likelihood discovery | new discovery module, tests | Discover existing IQ-TREE tree/log/result artifacts without recomputing or fabricating missing likelihoods. |
| KHP1-006 | Done | Codex | `codex/codex/khp1-006` | Joint reranking CLI and output tables | `src/khopesh/cli.py`, new modules, tests | Produce stable CSV/JSON outputs joining sequence likelihood and embedding likelihood scores. |
| KHP1-007 | Done | Codex | `codex/codex/khp1-007` | Local smoke tests | `tests/`, small fixtures | Exercise parsers, loaders, and CLI on narrow fixtures and real directory layouts where possible. |
| KHP1-008 | Done | Codex | `codex/codex/khp1-008` | Remote H200 embedding-generation recipe | `docs/`, scripts if needed | Document commands, expected inputs, outputs, and provenance for regenerating hidden-state embeddings remotely. |
| KHP1-009 | Done | Codex | `codex/codex/khp1-009` | Dimension diagnostics | diagnostics module, tests, docs | Summarize per-dimension signal/spread without requiring full local science runs. |
| KHP1-010 | Done | Codex | `codex/codex/khp1-010` | Rogue-taxon diagnostics | diagnostics module, tests, docs | Flag taxon mismatches and likely high-influence taxa in candidate scoring workflows. |
| KHP1-011 | Done | Codex | `codex/codex/khp1-011` | Documentation for model and limitations | `docs/khopesh_phase1_joint_likelihood.md` | Explain model assumptions, local data constraints, non-goals, and interpretation of outputs. |

## Completed Notes

### KHP1-008

- Scope: document the remote hidden-state embedding-generation recipe without
  running remote jobs locally.
- Files touched: `docs/h200_embedding_generation_recipe.md`,
  `docs/planning/TASK_BOARD.md`, `docs/planning/OWNERSHIP.md`.
- What changed: added a runbook covering pilot input families, required strict
  hidden-state `.npz` output keys, provenance metadata, remote generation
  steps, local validation snippets, candidate label preflight, and the rerank
  command to run after artifacts are copied back.
- Validation: confirmed the doc exists and contains required output, local
  validation, hidden-state, and rerank sections. `git diff --check` passed for
  KHP1-008 files.
- Known risks/TODOs: exact remote model-loading command remains environment
  specific and should be filled in during the H200 session.
- Ownership/locks: KHP1-008 locks released.

### KHP1-009

- Scope: add lightweight dimension diagnostics for validated hidden-state
  artifacts without running full science experiments.
- Files touched: `src/khopesh/dimension_diagnostics.py`,
  `tests/test_dimension_diagnostics.py`, `docs/dimension_diagnostics.md`,
  `src/khopesh/__init__.py`, `docs/planning/TASK_BOARD.md`,
  `docs/planning/OWNERSHIP.md`.
- What changed: added per-dimension coverage, mean, variance, IQR, min/max
  summaries plus partition-level coverage/variance summaries and high-variance
  dimension ranking. The doc explains these are preflight indicators, not
  proof of phylogenetic signal.
- Validation: `pytest tests/test_dimension_diagnostics.py
  tests/test_rogue_diagnostics.py tests/test_embedding_artifacts.py` passed,
  13 tests. `python -m py_compile
  src/khopesh/dimension_diagnostics.py tests/test_dimension_diagnostics.py
  src/khopesh/__init__.py` passed. `git diff --check` passed for KHP1-009
  files.
- Known risks/TODOs: diagnostics do not estimate phylogenetic information by
  themselves; they should be used before reranking to find coverage/spread
  problems.
- Ownership/locks: KHP1-009 locks released.

### KHP1-010

- Scope: add rogue-taxon diagnostics for label mismatches and likely
  high-influence taxa in candidate scoring workflows.
- Files touched: `src/khopesh/rogue_diagnostics.py`,
  `tests/test_rogue_diagnostics.py`, `docs/rogue_taxon_diagnostics.md`,
  `src/khopesh/__init__.py`, `docs/planning/TASK_BOARD.md`,
  `docs/planning/OWNERSHIP.md`.
- What changed: added deterministic taxon mismatch diagnostics and a heuristic
  leave-one-out embedding likelihood influence diagnostic for matched candidate
  tree/artifact pairs. The doc explains that influence deltas rank taxa within
  a family/run and are not cross-family absolute likelihood comparisons.
- Validation: `pytest tests/test_rogue_diagnostics.py tests/test_rerank.py
  tests/test_embedding_artifacts.py tests/test_embedding_likelihood.py`
  passed, 18 tests. `python -m py_compile
  src/khopesh/rogue_diagnostics.py tests/test_rogue_diagnostics.py
  src/khopesh/__init__.py` passed. `git diff --check` passed for KHP1-010
  files.
- Known risks/TODOs: leave-one-out scoring is a triage heuristic and should be
  interpreted alongside label diagnostics, topology context, and artifact
  provenance.
- Ownership/locks: KHP1-010 locks released.

### KHP1-011

- Scope: document Phase 1 joint likelihood assumptions, inputs, constraints,
  non-goals, and output interpretation.
- Files touched: `docs/khopesh_phase1_joint_likelihood.md`,
  `docs/planning/TASK_BOARD.md`, `docs/planning/OWNERSHIP.md`.
- What changed: added model documentation covering sequence likelihood parsing,
  OU hidden-state embedding likelihood scoring, label matching, rerank outputs,
  the local Ensembl/TreeFam artifact mismatch, non-goals, and the minimal real
  pilot path.
- Validation: confirmed the doc exists and contains the expected sections.
  `git diff --check` passed for KHP1-011 files.
- Known risks/TODOs: remote embedding-generation operational details are left
  for KHP1-008.
- Ownership/locks: KHP1-011 locks released.

### KHP1-007

- Scope: add a narrow local Phase 1 smoke test using only temporary fixtures.
- Files touched: `tests/test_phase1_smoke.py`,
  `docs/planning/TASK_BOARD.md`, `docs/planning/OWNERSHIP.md`.
- What changed: added an end-to-end `khopesh rerank` CLI smoke test that
  creates one temporary family with an IQ-TREE `.treefile`/`.iqtree` pair and
  one strict hidden-state embedding artifact, writes CSV/JSON outputs, and
  verifies successful row/status/rank output.
- Validation: `pytest tests/test_phase1_smoke.py tests/test_rerank.py
  tests/test_candidate_discovery.py tests/test_embedding_artifacts.py
  tests/test_embedding_likelihood.py` passed, 18 tests. Full `pytest tests`
  passed, 107 tests, 1 skipped, 1 warning. `python -m py_compile
  tests/test_phase1_smoke.py` passed. `git diff --check` passed for KHP1-007
  files.
- Known risks/TODOs: full test suite still skips `tests/test_benchmark.py`
  because importing `khopesh.benchmark` reaches local `numba`, which rejects
  NumPy 2.4. This is an environment/dependency issue outside the Phase 1
  infrastructure path.
- Ownership/locks: KHP1-007 locks released.

### KHP1-006

- Scope: add a minimal joint reranking surface that joins discovered sequence
  likelihoods with embedding likelihood scores from validated hidden-state
  artifacts and writes stable CSV/JSON outputs.
- Files touched: `src/khopesh/rerank.py`, `src/khopesh/cli.py`,
  `tests/test_rerank.py`, `src/khopesh/__init__.py`,
  `docs/planning/TASK_BOARD.md`, `docs/planning/OWNERSHIP.md`.
- What changed: added `RerankRow`, `rerank_family_candidates`,
  `rerank_families`, `write_rerank_csv`, and `write_rerank_json`; added
  `khopesh rerank` with `--families-root`, `--embedding-artifacts-dir`,
  `--out-csv`, `--out-json`, single-partition OU `--alpha/--sigma2`, and
  `--embedding-weight`. Missing embeddings, missing sequence likelihoods,
  parse errors, and taxon mismatches are reported in row statuses rather than
  filled in.
- Validation: `pytest tests/test_rerank.py tests/test_candidate_discovery.py
  tests/test_embedding_artifacts.py tests/test_embedding_likelihood.py
  tests/test_cli.py` passed, 19 tests. A tiny end-to-end CLI fixture wrote CSV
  and JSON successfully and reported one output row. `python -m py_compile
  src/khopesh/rerank.py src/khopesh/cli.py tests/test_rerank.py
  src/khopesh/__init__.py` passed. `git diff --check` passed for the KHP1-006
  files.
- Known risks/TODOs: current CLI uses simple single-partition OU parameters;
  richer rate-model loading can be layered in later. Full Ensembl reranking is
  still blocked until matching hidden-state embedding artifacts exist. No data
  artifacts were edited or generated.
- Ownership/locks: KHP1-006 locks released.

### KHP1-005

- Scope: add a read-only discovery layer for existing Ensembl Compara
  candidate tree and IQ-TREE likelihood artifacts.
- Files touched: `src/khopesh/candidate_discovery.py`,
  `tests/test_candidate_discovery.py`, `src/khopesh/__init__.py`,
  `docs/planning/TASK_BOARD.md`, `docs/planning/OWNERSHIP.md`.
- What changed: added `CandidateTreeArtifact`,
  `FamilyCandidateArtifacts`, `discover_family_candidates`, and
  `discover_ensembl_candidate_artifacts`; discovery matches `*.treefile`
  candidates with sibling `.iqtree` and `.log` files, parses existing
  sequence log-likelihoods and substitution model text where present, and
  leaves missing likelihoods as `None`.
- Validation: `pytest tests/test_candidate_discovery.py
  tests/test_embedding_artifacts.py tests/test_embedding_likelihood.py`
  passed, 13 tests. `python -m py_compile
  src/khopesh/candidate_discovery.py tests/test_candidate_discovery.py
  src/khopesh/__init__.py` passed. `git diff --check` passed for the KHP1-005
  files. A bounded read-only smoke check over five local Ensembl candidate
  directories found candidate counts and parsed likelihoods without writing
  data.
- Known risks/TODOs: parser is intentionally conservative and only reports
  likelihoods present in `.iqtree`/`.log` text; downstream code must continue
  to treat `None` likelihoods as missing, not inferred. No data artifacts were
  edited or generated.
- Ownership/locks: KHP1-005 locks released.

### KHP1-004

- Scope: define a strict Phase 1 `.npz` contract for taxon-by-ESM
  hidden-state embeddings and add a loader that rejects legacy pooled artifacts.
- Files touched: `src/khopesh/embedding_artifacts.py`,
  `docs/embedding_artifact_contract.md`, `tests/test_embedding_artifacts.py`,
  `src/khopesh/__init__.py`, `docs/planning/TASK_BOARD.md`,
  `docs/planning/OWNERSHIP.md`.
- What changed: added `EmbeddingArtifact`, `EmbeddingArtifactError`,
  `load_embedding_artifact`, and `validate_embedding_artifact`; required
  `embeddings`, `labels`, `mask`, `model_name`, `layer`, and
  `representation == "hidden_state"`; optional `dim_to_partition`,
  `family_id`, and metadata fields are supported. The contract doc records that
  pooled TreeFam benchmark inputs do not satisfy the Phase 1 hidden-state
  artifact schema.
- Validation: `pytest tests/test_embedding_artifacts.py
  tests/test_embedding_likelihood.py tests/test_tree.py
  tests/test_dataset_common.py` passed, 32 tests. `python -m py_compile
  src/khopesh/embedding_artifacts.py tests/test_embedding_artifacts.py
  src/khopesh/__init__.py` passed. `git diff --check` passed for the KHP1-004
  files.
- Known risks/TODOs: no real local Ensembl hidden-state artifacts currently
  satisfy this contract; that is expected and documented. No data artifacts
  were edited or generated.
- Ownership/locks: KHP1-004 locks released.

### KHP1-003

- Scope: add a minimal scorer wrapper for taxon-aligned ESM embeddings against
  candidate trees using the existing continuous-trait OU likelihood machinery.
- Files touched: `src/khopesh/embedding_likelihood.py`,
  `src/khopesh/__init__.py`, `tests/test_embedding_likelihood.py`,
  `docs/planning/TASK_BOARD.md`, `docs/planning/OWNERSHIP.md`. Inspected
  `src/khopesh/ou_likelihood.py` and reused it without modifying core OU code.
- What changed: added `EmbeddingLikelihoodScorer`,
  `score_labeled_embeddings`, and `TaxonLabelMismatchError`; scorer reorders
  embeddings, mask rows, coverage scale, and precision weights to candidate
  tree leaf-label order before calling `ou_log_likelihood`; taxon mismatches
  report deterministic missing/extra/duplicate labels. `khopesh.__init__`
  now lazy-loads benchmark exports so optional `numba` import failures do not
  block focused parser/scorer tests.
- Validation: `pytest tests/test_tree.py tests/test_dataset_common.py
  tests/test_embedding_likelihood.py` passed, 26 tests. `pytest
  tests/test_ou_likelihood.py tests/test_optimize.py
  tests/test_embedding_likelihood.py` passed, 13 tests. `python -m py_compile
  src/khopesh/__init__.py src/khopesh/embedding_likelihood.py
  src/khopesh/tree.py src/khopesh/datasets/common.py
  tests/test_embedding_likelihood.py` passed. `git diff --check` passed for
  the KHP1-003 files.
- Known risks/TODOs: full repository pytest was not run; local work remains
  intentionally limited to infrastructure and small deterministic tests. No
  data artifacts were edited or generated.
- Ownership/locks: KHP1-003 locks released.

### KHP1-002

- Scope: add minimal labeled Newick loading and deterministic taxon-label
  comparison utilities for Phase 1 parser/scorer infrastructure.
- Files touched: `src/khopesh/tree.py`, `src/khopesh/datasets/common.py`,
  `tests/test_tree.py`, `tests/test_dataset_common.py`,
  `docs/planning/TASK_BOARD.md`, `docs/planning/OWNERSHIP.md`.
- What changed: added `LabeledPhyloTree`, `parse_labeled_newick`, and
  `read_labeled_newick`; added `TaxonLabelComparison` and
  `compare_taxon_labels`; added focused tests for quoted labels, path loading,
  deterministic missing/extra labels, and duplicate reporting.
- Validation: `python -m py_compile src/khopesh/tree.py
  src/khopesh/datasets/common.py tests/test_tree.py
  tests/test_dataset_common.py` passed. A direct module smoke check for the new
  tree/taxon APIs passed.
- Test blocker: `pytest tests/test_tree.py tests/test_dataset_common.py` is
  blocked during collection by the current local environment because
  `khopesh.__init__` eagerly imports benchmark code, `numba` imports, and the
  installed `numba` rejects NumPy 2.4 (`Numba needs NumPy 2.3 or less`).
- Known risks/TODOs: package-level pytest validation should be rerun after the
  local NumPy/numba compatibility issue is resolved. No data artifacts were
  edited or generated.
- Ownership/locks: KHP1-002 locks released.

### KHP1-001

- Scope: create the missing planning infrastructure only.
- Expected files: `docs/planning/README.md`, `docs/planning/ROADMAP.md`,
  `docs/planning/TASK_BOARD.md`, `docs/planning/OWNERSHIP.md`,
  `docs/planning/HANDOFF_TEMPLATE.md`.
- Constraints recorded: local Ensembl has candidate trees and sequence
  likelihood artifacts but not saved 1280D hidden-state embeddings; local
  TreeFam has pooled embeddings but not the same candidate-tree cloud.
- Do not edit source code or data for this task.
- Validation: read back all five planning docs and confirmed expected files
  exist under `docs/planning/`.

## Blockers and Constraints

- Local Ensembl Compara candidate-tree artifacts cannot currently be paired
  with saved 1280D taxon-by-hidden-state embeddings.
- Local TreeFam pooled embeddings cannot substitute for Ensembl candidate-tree
  clouds in Phase 1 evaluation.
- Full ESM embedding generation is deferred to a remote H200 environment.
- Full IQ-TREE recomputation is out of scope for default local tasks.
