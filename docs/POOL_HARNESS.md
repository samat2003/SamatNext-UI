# Repository-pool harness

The pool harness prepares an auditable raw source pool for the future Qwen3.5-2B
pipeline. It is separate from the legacy SamatNext model and training CLI.

## Configuration

The approved official-library catalog is
[`configs/frontend_source_catalog.json`](../configs/frontend_source_catalog.json).
It is a versioned JSON object with strict schema validation. Its commit fields are
initially `null`; acquisition must resolve and record the exact pinned commit. Token
ranges are planning metadata, not quotas or measured results.

## Layout and commands

Use a disposable pool directory outside the repository when acquiring sources:

```text
pool/
  sources/<acquisition-group>/<source-id>/       # read-only snapshots
  manifests/repositories/<source-id>.json
  manifests/acquisition-index.jsonl
  manifests/verification-index.jsonl
  licenses/repository-license-files/<source-id>/
  verification/summaries/<attempt-id>.json
  pool-manifest.json
```

Validate a catalog without network access or acquisition:

```bash
pool-harness validate-catalog configs/frontend_source_catalog.json
```

Acquire a deliberately bounded JSON or JSONL source manifest. Re-running the same
command resumes by URL and does not duplicate records:

```bash
pool-harness acquire --source-manifest path/to/sources.jsonl --pool-dir /tmp/frontend-pool
```

Regenerate aggregate outputs, or plan verification commands without executing them:

```bash
pool-harness pool-manifest --pool-dir /tmp/frontend-pool
pool-harness plan-verification /tmp/frontend-pool/manifests/repositories/source.json
```

## Verification safety

Repository commands are never run directly on the host. The planner selects the
detected package manager and only declared package scripts. The container executor
provides a disposable writable workspace, read-only source access, disabled network,
CPU/memory/process/time limits, dropped capabilities, and no SSH keys, provider tokens,
model credentials, or Docker socket inside the container. It uses a pre-existing local
image and never pulls an image automatically:

```bash
pool-harness run-verification \
  /tmp/frontend-pool/manifests/repositories/source.json \
  --pool-dir /tmp/frontend-pool \
  --runtime docker
```

If the runtime or image is unavailable, record an explicit unsupported result:

```bash
pool-harness record-isolation-unavailable \
  /tmp/frontend-pool/manifests/repositories/source.json \
  --pool-dir /tmp/frontend-pool \
  --workspace /tmp/frontend-verification/source-attempt \
  --reason 'no approved container runtime is available'
```

This records planned commands and the reason without running install scripts, builds,
tests, Storybook, browser checks, or any other acquired repository code.

## Statistics and limitations

File and byte statistics classify source, documentation, examples, stories, tests,
fixtures, applications, configuration, and other files. Token counting is unavailable
unless an exact future-pipeline tokenizer adapter is explicitly supplied in Python;
the legacy SamatNext tokenizer is never used. A real zero-token count remains distinct
from unavailable counting.

License files are copied to evidence storage while source snapshots remain unchanged.
Missing or conflicting evidence remains review-required; the harness does not make legal
or training-approval decisions. Full catalog acquisition is intentionally not performed
by unit tests or this documentation.

## Checks

```bash
ruff format --check src/pool_harness tests/test_pool_harness.py
ruff check src/pool_harness tests/test_pool_harness.py
mypy src/pool_harness
pytest -q tests/test_pool_harness.py
```
