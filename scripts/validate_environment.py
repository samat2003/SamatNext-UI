#!/usr/bin/env python3
"""Validate required runtime capabilities without fabricating availability."""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import tokenizers  # type: ignore[import-untyped]
import torch
import yaml

from samatnext_ui.config import ModelConfig, hybrid_config, transformer_config


def load_config(path: Path) -> ModelConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    aliases = {
        "ffn_hidden_size": "ffn_dim",
        "max_sequence_length": "max_seq_len",
        "delta_chunk_size": "chunk_size",
    }
    normalized = {aliases.get(key, key): value for key, value in raw.items()}
    return ModelConfig(**normalized)


def main() -> int:
    python_supported = sys.version_info >= (3, 11)
    repository = Path(__file__).parents[1]
    yaml_hybrid = load_config(repository / "configs" / "hybrid_432m.yaml")
    yaml_transformer = load_config(repository / "configs" / "transformer_432m.yaml")
    configs_valid = yaml_hybrid == hybrid_config() and yaml_transformer == transformer_config()
    report = {
        "python": platform.python_version(),
        "python_3_11_or_newer": python_supported,
        "pytorch": torch.__version__,
        "tokenizers": tokenizers.__version__,
        "pyyaml": yaml.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "cuda_bf16_supported": torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        "official_yaml_configs_valid": configs_valid,
    }
    if torch.cuda.is_available():
        report["cuda_device"] = torch.cuda.get_device_name(0)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if python_supported and configs_valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
