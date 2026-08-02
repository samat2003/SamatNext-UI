#!/usr/bin/env python3
"""Validate required runtime capabilities without fabricating availability."""

from __future__ import annotations

import json
import platform
import sys

import tokenizers  # type: ignore[import-untyped]
import torch
import yaml


def main() -> int:
    python_supported = sys.version_info >= (3, 11)
    report = {
        "python": platform.python_version(),
        "python_3_11_or_newer": python_supported,
        "pytorch": torch.__version__,
        "tokenizers": tokenizers.__version__,
        "pyyaml": yaml.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "cuda_bf16_supported": torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
    }
    if torch.cuda.is_available():
        report["cuda_device"] = torch.cuda.get_device_name(0)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if python_supported else 1


if __name__ == "__main__":
    raise SystemExit(main())
