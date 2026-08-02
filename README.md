# SamatNext-UI

SamatNext-UI is a reproducible Python 3.11+ PyTorch package for comparing an alternating
DeltaNet/compressed-attention causal LM with a parameter-matched dense Transformer on
serialized UI-design sequences.

The official Hybrid has 12 DeltaNet and 12 compressed-attention blocks. The baseline has
24 dense attention blocks. Both use a 32K vocabulary, `d_model=1024`, 16 heads, RoPE,
RMSNorm pre-normalization, tied embeddings, dense bias-free SwiGLU, shared training/data
infrastructure, and exact streamed causal cross-entropy.

Exact unique counts are 432,534,720 (Hybrid) and 432,522,240 (Transformer), a
0.00288537% difference. See [parameter matching](docs/PARAMETER_MATCHING.md) and the
[architecture](docs/ARCHITECTURE.md).

## Verification

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
ruff check .
mypy src
pytest -q
python scripts/validate_environment.py
python scripts/count_parameters.py
python scripts/run_smoke.py --model hybrid --steps 5 --device cpu --dtype float32 --output artifacts/cpu/hybrid
python scripts/run_smoke.py --model transformer --steps 5 --device cpu --dtype float32 --output artifacts/cpu/transformer
```

On a suitable CUDA BF16 GPU, replace the smoke arguments with `--steps 100 --device
cuda --dtype bfloat16 --output artifacts/smoke/<model>`.

## Production workflow

Production data uses the [normalized format](docs/DATA_FORMAT.md). Train the fully local
byte-BPE tokenizer, then invoke the shared trainer:

```bash
python scripts/train_tokenizer.py \
  --data-manifest path/to/manifest.json \
  --output path/to/tokenizer \
  --vocab-size 32000

python scripts/train.py \
  --model hybrid \
  --data-manifest path/to/manifest.json \
  --device cuda \
  --dtype bfloat16 \
  --steps 1000
```

The normal training CLI requires a production manifest. Synthetic data is reachable only
through explicit smoke-only paths and is not imported into the production data package.

Read the [tokenizer](docs/TOKENIZER.md), [smoke test](docs/SMOKE_TEST.md), and
[experiment protocol](docs/EXPERIMENT_PROTOCOL.md) documentation before running a
comparison.

Synthetic smoke tests validate implementation behavior only. They do not answer whether
DeltaNet recurrence improves UI-design sequence consistency and must not be reported as
scientific evidence.
