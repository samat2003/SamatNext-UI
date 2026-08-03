# Smoke validation

Smoke tests validate implementation plumbing only. They do **not** answer the scientific
question of whether DeltaNet recurrence improves UI-design sequence consistency.

## Data and supervision

Each run creates the complete deterministic synthetic split (4,096 training and 512
held-out validation examples, seed 31,415, sequence length 256). The prompt is encoded as
`<user>...</user><assistant>` and the target is the complete `<design>...</design>` graph.
Packing keeps labels aligned with input IDs and masks the prompt, so the model applies the
single causal shift and learns only target tokens. The complete training split is packed in
a seeded order and consumed by deterministic batches of 64. A 100-step run traverses every
packed training row before wrapping. Held-out loss is computed over
the complete validation split and is never used for optimization.

Generation begins with a held-out prompt plus the assistant/design opening. It does not use
the completed target as context. The smoke decoder forces the JSON grammar and greedily
selects each synthetic attribute from its legal domain with the model's next-token logits.
This schema-constrained decode always emits a complete graph while still exposing model
attribute errors. The generated graph is parsed, validated against
`schemas/design_graph_v1.schema.json`, and compared with the held-out target attributes.
Metrics that lack a meaningful synthetic implementation return `meaningful: false` and a
reason instead of a fabricated score.

## Gates

Every run requires finite loss and gradients, exact checkpoint/reload logits, preserved tied
weights, deterministic generation, parseable/schema-valid output, and successful held-out
evaluation. The convergence gate is applicable only to runs of at least 100 completed steps:

```text
mean(losses[90:100]) < 0.80 * mean(losses[0:10])
```

Runs shorter than 100 steps report `applicable: false`, `passed: false`, and null window
statistics. They can pass the smoke job because the convergence claim is inapplicable.

## Evidence retention

Use `--retain-evidence` for CI or archival runs:

```bash
python scripts/run_smoke.py --model hybrid --steps 5 --device cpu --dtype float32 \
  --output artifacts/cpu/hybrid --retain-evidence
```

It retains only:

- `report.json`
- `telemetry-summary.json`
- `generated-example.json`
- `environment.json`

The reload checkpoint and full JSONL/CSV telemetry are created and verified during the run,
then deleted. Without the flag they remain locally for debugging. All artifact directories,
checkpoints, and full telemetry are gitignored.

CI runs both CPU models and uploads the four-file evidence directories. A suitable CUDA host
can run `scripts/run_cuda_smoke.sh artifacts/cuda`; it refuses to run without CUDA and executes
both 100-step BF16 jobs. Upload the compact directory to an approved artifact store, for
example a pre-created GitHub release:

```bash
gh release upload <release-tag> artifacts/cuda/hybrid/*.json artifacts/cuda/transformer/*.json
```

Do not report a CUDA result unless both retained `report.json` and `environment.json` files
come from the actual GPU run.
