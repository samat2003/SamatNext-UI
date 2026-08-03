# Phase 2 launch report

> Historical note: this report records the original 32K tokenizer gate. It was
> superseded on 2026-08-03 by the documented 24K provisional-screening
> amendment and completed matched runs. See `SCREENING_PROTOCOL_AMENDMENT_24K.md`
> and `../reports/phase2_screening/REPORT.md`.

Status: **stopped at the tokenizer integrity gate; Phase 2 was not launched**.

## Phase 1

The bounded H100 benchmark completed from frozen base commit
`27fd8db4b329f07bec8a5f67b43c4c043132c744`. Each measurement used five
warmup iterations and twenty measured iterations. The capacity search tested
only practical microbatches and selected the largest common stable batch with
at least 10% memory headroom for both models.

| Sequence length | Common microbatch | Hybrid tokens/s | Transformer tokens/s | Hybrid reserved GiB | Transformer reserved GiB |
|---:|---:|---:|---:|---:|---:|
| 512 | 58 | 21,385.41 | 28,784.44 | 70.64 | 54.01 |
| 1024 | 28 | 19,607.60 | 25,984.47 | 68.59 | 53.18 |
| 2048 | 14 | 16,497.95 | 21,469.49 | 69.40 | 54.49 |

The model parameter counts remained matched at 432,534,720 for Hybrid and
432,522,240 for Transformer. Full raw measurements and environment telemetry
are stored under `artifacts/phase1` on the H100 host and in the exported run
bundle.

## Dataset build

`design-graph-v2` and the extraction pipeline were implemented for eight
direct upstream MIT-licensed repositories pinned to exact commits and license
hashes. The build extracted 2,719 candidates and retained 2,009 after removing
15 exact-source, 274 canonical-graph, and 421 structural duplicates.

The final grouped splits contained:

| Split | Records | Supervised target tokens |
|---|---:|---:|
| Train core | 1,088 | 1,000,804 |
| Tokenizer train pool | 1,773 | 1,605,333 |
| Validation | 170 | 149,957 |
| Test | 164 | 137,774 |
| Challenge | 112 | 95,341 |

Held-out splits were not included in tokenizer training. The canonical
train-only corpus SHA-256 was
`d59e61021b6afdc4ba2550f00a6620bade37d9ee0aed0ada9642fcd55e1ba173`.

## Blocking integrity failure

The required frozen vocabulary size is 32,000. Training byte-level BPE from
the canonical train-only prompt/target corpus stopped with:

```text
ValueError: corpus produced 23844 tokens, fewer than requested 32000
```

The corpus had already undergone the bounded, legitimate expansion to include
short literal UI copy present in the pinned upstream source. Metadata,
provenance, held-out examples, synthetic text, and duplicate padding were not
used to inflate vocabulary diversity.

Because the tokenizer could not be frozen at the required size, the manifests
could not be validly frozen and automated release validation could not pass.
In accordance with the data-integrity stop rule, neither model was trained and
no architecture, vocabulary requirement, or per-model setting was changed.

## Unblock condition

Phase 2 requires either additional licensed direct-source UI corpora that
produce at least 32,000 legitimate tokenizer entries after deduplication, or
an explicit protocol amendment changing the frozen vocabulary size. Either
change requires a new dataset build, tokenizer freeze, fixed-point manifest
generation, and validation before matched training may launch.
