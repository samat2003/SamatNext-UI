#!/usr/bin/env bash
set -euo pipefail

output_root="${1:-artifacts/cuda}"

python - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable; no smoke result was produced")
print(torch.cuda.get_device_name(0))
PY

python scripts/run_smoke.py --model hybrid --steps 100 --device cuda --dtype bfloat16 \
  --output "${output_root}/hybrid" --retain-evidence
python scripts/run_smoke.py --model transformer --steps 100 --device cuda --dtype bfloat16 \
  --output "${output_root}/transformer" --retain-evidence
