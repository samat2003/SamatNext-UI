# Luna repository-pool harness overnight report

Date: 2026-08-03

## Scope and status

- Starting branch: `luna/pool-harness-overnight`
- Starting commit: `5a853c2`
- Ending implementation commit: `c70d831`
- Working tree before this report: clean
- Source-of-truth planning documents were read and left unchanged.
- Remote `Documentation.md` fetch was attempted, but GitHub returned a cache miss; the complete local source-of-truth files were authoritative.

The repository-pool harness implementation is complete. `HARNESS_COMPLETE` applies to the
harness, not to full catalog acquisition or future dataset preparation.

## Commits created

- `350ab51` — `feat: add official frontend source catalog`
- `bc362e4` — `feat: harden immutable repository acquisition`
- `2056ff3` — `feat: expand repository inspection metadata`
- `c1933a0` — `feat: add isolated verification planning`
- `fa51f85` — `feat: add role-aware tokenizer statistics`
- `c0ccd7a` — `feat: make pool outputs traceable and atomic`
- `3f97406` — `feat: add pool harness operator CLI`
- `8d78903` — `fix: preserve source review metadata`
- `ed0b9a5` — `feat: execute verification in isolated containers`
- `e491ffc` — `fix: export isolated verifier`
- `c70d831` — `feat: record verification logs and state totals`

## Features implemented

- Added the 18-record official source catalog with stable IDs, URL/ref fields, expected licenses, review states, related-source notes, planning token ranges, enablement, and unresolved commit fields. Strict schema validation rejects malformed entries.
- Added exact branch/tag/SHA resolution, detached Git snapshots, removed clone remotes, read-only snapshot permissions, staged acquisition cleanup, submodule recording, clear failure manifests, and duplicate-safe resume behavior.
- Expanded inspection for npm, pnpm, Yarn, Bun, workspaces, Nx, Turborepo, React, Next.js, Vite, Storybook, approved component systems, scripts, runtime declarations, package licenses, license files, asset-sensitive paths, and repository role paths.
- Added typed verification plans/results with command categories, timestamps, exit codes, durations, timeout/error fields, bounded output, log paths, repair-patch fields, isolation requirements, and unsupported states.
- Added a Docker/Podman executor that uses pre-existing local images only; it runs planned argv commands in a read-only-source, separate-writable-workspace container with network disabled, dropped capabilities, resource limits, no credential environment, and no Docker socket mount.
- Added optional tokenizer accounting through a small injected tokenizer protocol. No legacy SamatNext tokenizer is used. Unavailable counting is represented as unavailable, and true zero counts remain distinct.
- Added role-aware file/byte/token statistics for source, documentation, examples, stories, tests, fixtures, applications, configuration, and other files.
- Added atomic per-repository manifests, acquisition and verification indexes, copied license evidence, verification logs, deterministic unified pool output, group/state aggregates, and malformed-manifest reporting.
- Added the standalone `pool-harness` CLI and [`docs/POOL_HARNESS.md`](../docs/POOL_HARNESS.md) covering validation, acquisition/resume, planning, isolated execution, unsupported isolation results, layout, safety, and checks.

## Files changed

```text
configs/frontend_source_catalog.json
docs/POOL_HARNESS.md
pyproject.toml
src/pool_harness/__init__.py
src/pool_harness/acquisition.py
src/pool_harness/catalog.py
src/pool_harness/cli.py
src/pool_harness/inspector.py
src/pool_harness/models.py
src/pool_harness/runner.py
src/pool_harness/statistics.py
src/pool_harness/verification.py
tests/test_pool_harness.py
reports/luna-pool-harness-overnight.md
```

## Checks and exact results

Preflight:

- `python --version` → `Python 3.12.3`
- `ruff --version` → `ruff 0.16.1`
- `mypy --version` → `mypy 2.3.0 (compiled: yes)`
- `pytest --version` → `pytest 9.1.1`
- Initial focused baseline → Ruff passed, mypy passed, `7 passed`

Final gates:

- `ruff format --check src/pool_harness tests/test_pool_harness.py` → `10 files already formatted`
- `ruff check src/pool_harness tests/test_pool_harness.py` → `All checks passed!`
- `mypy src/pool_harness` → `Success: no issues found in 9 source files`
- `pytest -q tests/test_pool_harness.py` → `23 passed`
- `pytest -q` → `57 passed`
- `python -m pool_harness.cli validate-catalog configs/frontend_source_catalog.json` → `{"sources": 18, "valid": true}`

Isolation validation:

- Docker server: `29.1.3`; Podman: `4.9.3`.
- Pre-existing local Node image: `node:22-bookworm-slim`; no image was pulled.
- Disposable local-fixture container smoke: `npm install` exited `0`; declared test exited `0`; overall state `verified`.
- No acquired public repository code was executed on the host. Full catalog acquisition, public-repository builds, browser checks, model downloads, and dataset downloads were not launched.

## Safety decisions

- No branch push, history rewrite, credential change, destructive Git command, model download, large dataset download, or unbounded acquisition was performed.
- Source snapshots are staged, detached, remote-free, and read-only; verification workspaces are separate and writable.
- Container execution passes only a minimal PATH/runtime environment, disables network, drops capabilities, applies CPU/memory/process/time limits, and does not mount SSH keys, provider credentials, model credentials, or a Docker socket.
- The exact future Qwen tokenizer was not available as a configured asset. Counts therefore remain explicitly unavailable in normal acquisition runs rather than being fabricated.
- License metadata is evidence collection only. Expected licenses are not classified as legal or training approval.

## Remaining milestones and limitations

No harness implementation milestone remains. The following are intentionally operational follow-ups:

- Run a bounded Phase-1 acquisition using the approved five-source validation plan only after the operator chooses exact refs and permits that bounded acquisition.
- Resolve and record exact catalog commit SHAs during that acquisition.
- Provide the exact future-pipeline Qwen tokenizer adapter/configuration to produce measured token totals.
- Perform human license review for missing/conflicting package and asset evidence.
- Run repository-specific verification/browser checks only through the isolated executor and only when local images and declared commands are available.

Blockers: none for the harness implementation. Exact tokenizer assets and pinned catalog SHAs are intentionally external operational inputs, not silently substituted.

Recommended next command:

```bash
pool-harness validate-catalog configs/frontend_source_catalog.json
```

Final working-tree status after the implementation commits: clean on
`luna/pool-harness-overnight`.

HARNESS_COMPLETE
