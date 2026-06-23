# Planning Docs

This directory is the operating surface for Khopesh / phyloX multi-agent work.
Agents should read these files before editing code, claim one task at a time,
and leave a concise handoff when stopping.

## Files

- `ROADMAP.md`: milestone-level plan for Khopesh Phase 1 and follow-on work.
- `TASK_BOARD.md`: current task status, ownership, and acceptance criteria.
- `OWNERSHIP.md`: file and component ownership rules, including temporary locks.
- `HANDOFF_TEMPLATE.md`: required structure for agent handoffs.

## Current Direction

Khopesh Phase 1 is an infrastructure-first prototype for joint sequence plus
ESM embedding tree likelihood reranking. Local work should build parsers,
contracts, small smoke tests, CLI surfaces, and output schemas. Full science
runs, ESM regeneration, and IQ-TREE recomputation are out of scope by default.

## Planning Constraints

- Do not fabricate missing likelihoods or embeddings.
- Do not recompute ESM or IQ-TREE locally unless a task explicitly allows it.
- Treat ESM hidden-state embeddings as continuous evolutionary traits.
- Do not collapse this work into ESM-20/profile-mixture modeling.
- Keep dummy or synthetic inputs limited to narrow unit tests.
- Ensembl Compara local data has candidate trees and sequence likelihood
  artifacts, but not saved 1280D ESM hidden-state embeddings.
- TreeFam local benchmark inputs have pooled embeddings, but not the same
  candidate-tree cloud.
- The Ensembl/TreeFam artifact mismatch is a first-class planning constraint,
  not something to paper over in local benchmarks.

## Start-of-Task Flow

1. Read `TASK_BOARD.md` and pick one unclaimed task.
2. Confirm the expected file scope in `OWNERSHIP.md`.
3. Create a branch named `codex/<agent>/<task-id-short>`.
4. Mark the task `In Progress` with owner, branch, scope, and expected files.
5. Add or update temporary locks before editing shared files.
6. Validate the change with the smallest useful tests or smoke checks.
7. Complete a handoff using `HANDOFF_TEMPLATE.md`.

