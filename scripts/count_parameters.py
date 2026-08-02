#!/usr/bin/env python3
"""Emit and optionally persist exact unique parameter reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from samatnext_ui.config import hybrid_config, transformer_config
from samatnext_ui.models import HybridCausalLM, TransformerCausalLM


def report() -> dict[str, object]:
    counts: dict[str, int] = {}
    tied: dict[str, bool] = {}
    configs = (
        ("hybrid", HybridCausalLM, hybrid_config()),
        ("transformer", TransformerCausalLM, transformer_config()),
    )
    for name, model_class, config in configs:
        model = model_class(config, device="meta")
        counts[name] = sum(parameter.numel() for parameter in model.parameters())
        tied[name] = model.lm_head.weight is model.token_embeddings.weight
    mean = (counts["hybrid"] + counts["transformer"]) / 2
    difference = abs(counts["hybrid"] - counts["transformer"])
    result: dict[str, object] = {
        "schema_version": 1,
        "unique_parameters": counts,
        "absolute_difference": difference,
        "relative_difference": difference / mean,
        "percentage_difference": 100 * difference / mean,
        "tied_embedding_identity": tied,
        "constraints": {
            "minimum_parameters": 428_000_000,
            "maximum_parameters": 437_000_000,
            "maximum_relative_difference": 0.005,
        },
    }
    if not all(428_000_000 <= count <= 437_000_000 for count in counts.values()):
        raise SystemExit("official model outside required parameter interval")
    if difference / mean > 0.005 or not all(tied.values()):
        raise SystemExit("parameter-match or tied-weight constraint failed")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rendered = json.dumps(report(), indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
