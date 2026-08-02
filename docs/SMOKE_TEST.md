# Smoke test

Smoke tests exercise implementation, checkpointing, telemetry, deterministic generation,
and report creation. They do **not** answer whether recurrence improves UI-design
consistency.

Each run constructs the deterministic 4,096/512 synthetic corpus (seed 31,415), trains
an architecture-preserving parameter-matched tiny model, writes JSONL and CSV telemetry,
saves and reloads an atomic checkpoint, verifies exact logits, runs greedy generation
twice, parses a design graph, evaluates registered metrics, and writes `report.json`.

For runs of at least 20 steps, success requires:

```text
mean(last 10 losses) / mean(first 10 losses) < 0.80
```

Short CPU jobs report the ratio but mark the gate not applicable. A failed finite check,
checkpoint comparison, generation comparison, parse, or applicable convergence gate
returns nonzero. Checkpoints and all artifact directories are gitignored.
