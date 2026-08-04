# Agent Goal: Build the Repository Pool Harness

Read `Documentation.md` and `Objective.md` as the source of truth.

Build the simplest reliable implementation of the repository-pool agent harness described in those documents.

## Operating rules

For each pass:

1. Inspect the current repository, Git status, existing implementation, and tests.
2. Identify the single highest-priority unfinished harness milestone.
3. Implement that milestone completely.
4. Run all relevant tests, lint checks, type checks, and smoke checks.
5. Fix failures caused by the changes.
6. Leave the repository in a working state.
7. Make only meaningful changes. Do not rewrite working code unnecessarily.
8. Continue from existing work rather than recreating files or architecture.

## Scope

The harness should eventually support:

- repository acquisition from a source manifest;
- exact commit pinning;
- immutable source snapshots;
- repository inspection;
- repository-manifest generation;
- structured verification results;
- optional isolated install, build, test, and browser checks;
- tokenizer-based statistics;
- one unified raw-pool manifest;
- resumable execution;
- concise logs and clear failure states.

## Constraints

- Keep the architecture small and understandable.
- Prefer standard Python and existing project dependencies.
- Add dependencies only when clearly necessary.
- Do not build a complex multi-agent framework.
- Do not perform dataset filtering or deduplication.
- Do not add screenshot generation, storage, or visual scoring.
- Do not begin large-scale repository acquisition.
- Use small local fixtures or a minimal smoke repository for tests.
- Never execute acquired repository code directly on the host.
- Do not modify `Documentation.md`, `Objective.md`, or `AGENT_GOAL.md`.
- Do not add placeholders presented as completed functionality.
- Do not weaken tests to make failures disappear.
- Do not commit credentials, tokens, caches, downloaded repositories, build output, or model files.

## Completion behavior

If the documented harness is not complete, make one concrete implementation step and verify it.

If all documented requirements are already implemented and checks pass, make no file changes and report:

`HARNESS_COMPLETE`

If progress is blocked by missing external information or infrastructure, make no speculative changes and clearly report the blocker.
