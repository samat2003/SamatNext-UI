# SamatNext-UI

SamatNext-UI is a reproducible Python 3.11+ PyTorch research package for a controlled
comparison of two decoder-only causal language models trained on serialized UI design
graphs:

- **SamatNext-UI Hybrid:** 12 DeltaNet and 12 compressed-attention blocks in strict
  alternation, beginning with DeltaNet.
- **Dense Transformer:** 24 standard causal self-attention blocks with an adjusted FFN
  width for parameter matching.

The experiment asks whether DeltaNet recurrence improves UI-design sequence
consistency. The included synthetic smoke runs validate software behavior only. They
are not scientific evidence and do not answer that question.

## Qwen3.5-2B product direction

The primary product roadmap now specializes Qwen3.5-2B as a UI planner and visual
critic. The target system converts a user prompt into a validated design graph,
compiles it into a React project, verifies and renders the project, inspects desktop
and mobile screenshots, and applies a bounded graph or code repair before presenting
a verified live preview.

Planning documents:

- [`docs/PRODUCT_VISION_QWEN35.md`](docs/PRODUCT_VISION_QWEN35.md)
- [`docs/QWEN35_FINETUNING_PLAN.md`](docs/QWEN35_FINETUNING_PLAN.md)
- [`docs/UI_GENERATION_SYSTEM.md`](docs/UI_GENERATION_SYSTEM.md)
- [`docs/FIRST_CREDIBLE_TARGET.md`](docs/FIRST_CREDIBLE_TARGET.md)
- [`docs/BENCHMARK_QUANTIZATION_DEPLOYMENT.md`](docs/BENCHMARK_QUANTIZATION_DEPLOYMENT.md)

The in-repository SamatNext hybrid and Transformer models remain research baselines;
they are not presented as the primary product checkpoint.

## Architecture

Both official research-baseline models use a 32,000-token vocabulary, 24 layers,
`d_model=1024`, 16 64-dimensional heads, RMSNorm pre-normalization, RoPE, bias-free
dense SwiGLU FFNs, tied token embeddings/LM heads, the same initialization, and exact
streamed vocabulary cross-entropy. The Hybrid uses a 4096-wide FFN; the Transformer
uses 4016.

DeltaNet holds `[batch, heads, 64, 64]` recurrent state in FP32, including under BF16
autocast. It exposes a readable sequential recurrence and a mathematically equivalent
chunk path. The latter solves all token errors within each chunk using a causal
lower-triangular system; only chunk handoff is sequential. Keys are normalized and a
learned sigmoid residual gate controls the projected update.

Compressed attention computes Q directly and K/V through a 512-dimensional
compression, applies RoPE, then uses causal PyTorch SDPA. See
[`docs/PARAMETER_MATCHING.md`](docs/PARAMETER_MATCHING.md) for the exact count.

## Install and verify

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
ruff check .
mypy src
pytest -q
python scripts/count_parameters.py
python scripts/run_smoke.py --model hybrid --steps 5 --device cpu --dtype float32
python scripts/run_smoke.py --model transformer --steps 5 --device cpu --dtype float32
```

CI uses architecture-preserving tiny configs and never instantiates the official 429M
models on CPU; parameter tests instantiate them on the meta device. CUDA BF16 smoke
runs are intentionally manual and should only be reported when suitable hardware is
actually present.

## Production data and training

Production data is ordered UTF-8 JSONL described in [`docs/DATA.md`](docs/DATA.md) and
validated against UI graph invariants. Train a local tokenizer without GPT-2 assets or
any remote download:

```bash
python scripts/train_tokenizer.py \
  --data-manifest path/to/manifest.json \
  --output path/to/tokenizer.json \
  --vocab-size 32000
```

Then train either research-baseline model:

```bash
samatnext-train \
  --model hybrid \
  --data-manifest path/to/manifest.json \
  --device cuda \
  --dtype bfloat16 \
  --steps 1000 \
  --telemetry hybrid-telemetry.jsonl
```

The production CLI requires `--data-manifest`. The only bypass,
`--allow-synthetic-smoke`, selects tiny architecture-preserving configs and is visibly
named to prevent synthetic results from being confused with the research experiment.

## Reproducibility boundaries

The package shares model initialization, tokenizer format, deterministic packing,
AdamW trainer, seeding, exact loss, and greedy generation across architectures.
Checkpoint reload tests require bit-identical logits. Deterministic algorithms are
required from PyTorch and cuBLAS receives a deterministic workspace configuration;
cross-platform numerical identity still depends on the installed PyTorch/CUDA stack.
Real research runs must record corpus identity, tokenizer artifact hash, dependency
versions, hardware, seeds, and telemetry; none of these can be inferred from a smoke
test.

The project does not include corpora, checkpoints, admitted benchmark claims, or
pretrained weights.
