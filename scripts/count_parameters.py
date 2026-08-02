#!/usr/bin/env python3
"""Construct official/smoke models on meta and emit exact categorized reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from torch import nn

from samatnext_ui.config import (
    hybrid_config,
    smoke_hybrid_config,
    smoke_transformer_config,
    transformer_config,
)
from samatnext_ui.modeling import HybridCausalLM, TransformerCausalLM


def parameter_report(model: nn.Module, model_type: str) -> dict[str, Any]:
    categories = {"embedding": 0, "sequence_mixer": 0, "ffn": 0, "normalization": 0}
    seen: set[int] = set()
    trainable = 0
    for name, parameter in model.named_parameters():
        identity = id(parameter)
        if identity in seen:
            continue
        seen.add(identity)
        count = parameter.numel()
        trainable += count if parameter.requires_grad else 0
        if name == "token_embeddings.weight":
            categories["embedding"] += count
        elif "ffn." in name:
            categories["ffn"] += count
        elif "norm" in name:
            categories["normalization"] += count
        else:
            categories["sequence_mixer"] += count
    unique = sum(categories.values())
    if model.lm_head.weight is not model.token_embeddings.weight:  # type: ignore[attr-defined]
        raise RuntimeError("token embedding and LM head are not tied")
    return {
        "model_type": model_type,
        "total_parameters": unique,
        "trainable_parameters": trainable,
        "unique_parameters": unique,
        "embedding_parameters": categories["embedding"],
        "sequence_mixer_parameters": categories["sequence_mixer"],
        "ffn_parameters": categories["ffn"],
        "normalization_parameters": categories["normalization"],
        "tied_weight_aliases": ["lm_head.weight -> token_embeddings.weight"],
    }


def build_reports() -> dict[str, Any]:
    specs = (
        ("hybrid", HybridCausalLM, hybrid_config()),
        ("transformer", TransformerCausalLM, transformer_config()),
        ("smoke_hybrid", HybridCausalLM, smoke_hybrid_config()),
        ("smoke_transformer", TransformerCausalLM, smoke_transformer_config()),
    )
    reports = {
        name: parameter_report(model_class(config, device="meta"), name)
        for name, model_class, config in specs
    }
    for name in ("hybrid", "transformer"):
        count = reports[name]["unique_parameters"]
        if not 428_000_000 <= count <= 437_000_000:
            raise RuntimeError(f"{name} outside official parameter range")
    for prefix in ("", "smoke_"):
        left = reports[f"{prefix}hybrid"]["unique_parameters"]
        right = reports[f"{prefix}transformer"]["unique_parameters"]
        relative = abs(left - right) / ((left + right) / 2)
        if relative > 0.005:
            raise RuntimeError(f"{prefix or 'official '}parameter difference exceeds 0.5%")
    return reports


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    reports = build_reports()
    rendered = json.dumps(reports, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
        for name, report in reports.items():
            path = args.output.parent / f"{name}_parameters.json"
            path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
