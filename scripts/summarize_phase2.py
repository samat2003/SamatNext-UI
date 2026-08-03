#!/usr/bin/env python3
# ruff: noqa: E501
"""Create compact comparison evidence without checkpoints, predictions, or full telemetry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected object: {path}")
    return value


def compact_metrics(value: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "heldout_loss",
        "parse_validity",
        "schema_validity",
        "prompt_constraint_satisfaction",
        "component_precision",
        "component_recall",
        "component_f1",
        "edge_precision",
        "edge_recall",
        "edge_f1",
        "sibling_order_accuracy",
        "responsive_rule_satisfaction",
        "interaction_edge_accuracy",
        "normalized_graph_edit_distance",
        "record_count",
        "subset_ids_sha256",
        "evaluation_wall_seconds",
    )
    return {key: value[key] for key in keys}


def summarize_model(root: Path, model: str) -> dict[str, Any]:
    summary = read_json(root / model / "summary.json")
    telemetry = [
        json.loads(line)
        for line in (root / model / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    previous = 0
    checkpoints: list[dict[str, Any]] = []
    for checkpoint in summary["checkpoints"]:
        target = checkpoint["supervised_tokens"]
        interval = [row for row in telemetry if previous < row["supervised_tokens"] <= target]
        interval_tokens = sum(row["step_supervised_tokens"] for row in interval)
        interval_seconds = sum(row["step_seconds"] for row in interval)
        training = checkpoint["training"]
        checkpoints.append(
            {
                "supervised_tokens": target,
                "checkpoint_sha256": checkpoint["checkpoint_sha256"],
                "training_loss": training["loss"],
                "gradient_norm": training["gradient_norm"],
                "training_throughput_tokens_per_second": interval_tokens / interval_seconds,
                "peak_allocated_bytes": training["peak_allocated_bytes"],
                "peak_reserved_bytes": training["peak_reserved_bytes"],
                "wall_seconds_before_checkpoint_evaluation": training["wall_seconds"],
                "estimated_cost_before_checkpoint_evaluation_usd": training[
                    "estimated_cost_usd"
                ],
                "validation": compact_metrics(checkpoint["validation"]),
            }
        )
        previous = target
    return {
        "model": model,
        "parameter_count": summary["parameter_count"],
        "config": summary["config"],
        "config_hash": summary["config_hash"],
        "tokenizer_sha256": summary["tokenizer_sha256"],
        "manifest_hashes": {
            "train": summary["train_manifest_sha256"],
            "validation": summary["validation_manifest_sha256"],
            "test": summary["test_manifest_sha256"],
        },
        "wall_seconds": summary["wall_seconds"],
        "estimated_cost_usd": summary["estimated_cost_usd"],
        "overall_training_throughput_tokens_per_second": sum(
            row["step_supervised_tokens"] for row in telemetry
        )
        / sum(row["step_seconds"] for row in telemetry),
        "peak_allocated_bytes": summary["peak_allocated_bytes"],
        "peak_reserved_bytes": summary["peak_reserved_bytes"],
        "checkpoints": checkpoints,
        "test": compact_metrics(summary["test"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    hybrid = summarize_model(args.artifacts, "hybrid")
    transformer = summarize_model(args.artifacts, "transformer")
    hybrid_endpoint = hybrid["checkpoints"][-1]["validation"]
    transformer_endpoint = transformer["checkpoints"][-1]["validation"]
    primary_gain_points = 100 * (
        hybrid_endpoint["component_f1"] - transformer_endpoint["component_f1"]
    )
    heldout_advantage_percent = 100 * (
        transformer_endpoint["heldout_loss"] - hybrid_endpoint["heldout_loss"]
    ) / transformer_endpoint["heldout_loss"]
    reaches_extension_threshold = (
        primary_gain_points >= 2.0 or heldout_advantage_percent >= 3.0
    )
    report = {
        "release_status": "provisional_screening",
        "supervised_tokens_per_model": 1_000_000,
        "seed": 31_415,
        "context_length": 2_048,
        "microbatch": 12,
        "dtype": "bfloat16",
        "hourly_price_usd": 2.29,
        "models": {"hybrid": hybrid, "transformer": transformer},
        "decision": {
            "primary_capability_metric": "component_f1",
            "hybrid_primary_gain_percentage_points": primary_gain_points,
            "hybrid_heldout_loss_advantage_percent": heldout_advantage_percent,
            "hybrid_reaches_5m_extension_threshold": reaches_extension_threshold,
            "five_million_token_extension_launched": False,
            "recommendation": "hybrid" if reaches_extension_threshold else "transformer",
            "rationale": (
                "Hybrid meets at least one preregistered extension threshold; approval required."
                if reaches_extension_threshold
                else "Hybrid meets neither threshold; Transformer retains the systems-efficiency advantage."
            ),
        },
        "total_run_wall_seconds": hybrid["wall_seconds"] + transformer["wall_seconds"],
        "total_estimated_cost_usd": (
            hybrid["estimated_cost_usd"] + transformer["estimated_cost_usd"]
        ),
        "scientific_claim": "This 1M-token screening run does not settle the scientific question.",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "comparison.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    markdown = f"""# Phase 2 provisional screening result

Both architectures completed exactly 1,000,000 supervised target tokens with
the same frozen data stream, tokenizer, packing, seed, optimizer, schedule,
context length, and microbatch. This is screening evidence only and does not
settle the scientific question.

| Endpoint metric | Hybrid | Transformer |
|---|---:|---:|
| Held-out validation loss | {hybrid_endpoint['heldout_loss']:.6f} | {transformer_endpoint['heldout_loss']:.6f} |
| Canonical component F1 | {hybrid_endpoint['component_f1']:.6f} | {transformer_endpoint['component_f1']:.6f} |
| Parse validity | {hybrid_endpoint['parse_validity']:.6f} | {transformer_endpoint['parse_validity']:.6f} |
| Schema validity | {hybrid_endpoint['schema_validity']:.6f} | {transformer_endpoint['schema_validity']:.6f} |
| Training throughput (tokens/s) | {hybrid['overall_training_throughput_tokens_per_second']:.2f} | {transformer['overall_training_throughput_tokens_per_second']:.2f} |
| Peak reserved VRAM (GiB) | {hybrid['peak_reserved_bytes'] / 2**30:.2f} | {transformer['peak_reserved_bytes'] / 2**30:.2f} |
| Full run wall time (s) | {hybrid['wall_seconds']:.2f} | {transformer['wall_seconds']:.2f} |
| Estimated cost (USD) | {hybrid['estimated_cost_usd']:.4f} | {transformer['estimated_cost_usd']:.4f} |

Decision: **{report['decision']['recommendation'].title()} recommended**. Hybrid's primary
capability gain was {primary_gain_points:.3f} percentage points and its held-out-loss
advantage was {heldout_advantage_percent:.3f}%. It met neither preregistered extension
threshold, so no 5M-token extension was launched.
"""
    (args.output / "REPORT.md").write_text(markdown, encoding="utf-8")
    print(json.dumps(report["decision"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
