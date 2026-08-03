#!/usr/bin/env python3
"""Deterministic Phase 1 systems benchmark for the frozen official models."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import statistics
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import yaml

from samatnext_ui.config import (
    ModelConfig,
    hybrid_config,
    smoke_hybrid_config,
    smoke_transformer_config,
    transformer_config,
)
from samatnext_ui.modeling import BaseCausalLM, HybridCausalLM, TransformerCausalLM
from samatnext_ui.training.trainer import recurrent_state_norm, unique_parameter_count

FROZEN_SHA = "27fd8db4b329f07bec8a5f67b43c4c043132c744"
EXPECTED_COUNTS = {"hybrid": 432_534_720, "transformer": 432_522_240}


def git_sha() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()


def frozen_base_is_ancestor() -> bool:
    return (
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", FROZEN_SHA, "HEAD"], check=False
        ).returncode
        == 0
    )


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


def config_hash(config: ModelConfig) -> str:
    payload = json.dumps(asdict(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def sdpa_report() -> dict[str, Any]:
    backends: dict[str, Any] = {
        "api_available": hasattr(torch.nn.functional, "scaled_dot_product_attention")
    }
    if torch.cuda.is_available():
        backends.update(
            {
                "flash_enabled": torch.backends.cuda.flash_sdp_enabled(),  # type: ignore[no-untyped-call]
                "memory_efficient_enabled": torch.backends.cuda.mem_efficient_sdp_enabled(),  # type: ignore[no-untyped-call]
                "math_enabled": torch.backends.cuda.math_sdp_enabled(),  # type: ignore[no-untyped-call]
                "cudnn_enabled": (
                    torch.backends.cuda.cudnn_sdp_enabled()  # type: ignore[no-untyped-call]
                    if hasattr(torch.backends.cuda, "cudnn_sdp_enabled")
                    else None
                ),
            }
        )
    return backends


def environment(status: str) -> dict[str, Any]:
    packages: dict[str, str] = {}
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata["Name"]
        if name is not None:
            packages[name] = distribution.version
    cuda = torch.cuda.is_available()
    devices = []
    for index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(index)
        devices.append(
            {
                "index": index,
                "name": properties.name,
                "total_memory_bytes": properties.total_memory,
                "compute_capability": [properties.major, properties.minor],
            }
        )
    return {
        "status": status,
        "git_sha": git_sha(),
        "frozen_base_sha": FROZEN_SHA,
        "os": platform.platform(),
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),  # type: ignore[no-untyped-call]
        "cuda_available": cuda,
        "gpu_count": torch.cuda.device_count(),
        "gpus": devices,
        "driver_version": torch.cuda.driver_version()
        if cuda and hasattr(torch.cuda, "driver_version")
        else _driver_version(),
        "bf16_supported": cuda and torch.cuda.is_bf16_supported(),
        "sdpa": sdpa_report(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "dependencies": dict(sorted(packages.items(), key=lambda item: item[0].lower())),
    }


def _driver_version() -> str | None:
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        return output[0].strip() if output else None
    except (OSError, subprocess.CalledProcessError):
        return None


def make_batch(
    batch: int, sequence: int, vocab: int, seed: int, device: torch.device
) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator(device="cpu").manual_seed(seed + sequence * 10_000 + batch)
    input_ids = torch.randint(0, vocab, (batch, sequence), generator=generator)
    labels = input_ids.clone()
    target_selector = torch.rand((batch, sequence), generator=generator)
    labels[target_selector >= 0.75] = -100
    labels[:, 0] = -100
    attention_mask = torch.ones((batch, sequence), dtype=torch.bool)
    positions = torch.arange(sequence).expand(batch, -1).clone()
    return tuple(value.to(device) for value in (input_ids, labels, attention_mask, positions))


def build_model(model_type: str, *, dry_run: bool, device: torch.device) -> BaseCausalLM:
    if model_type == "hybrid":
        config = smoke_hybrid_config(max_seq_len=64) if dry_run else hybrid_config()
        return HybridCausalLM(config).to(device)
    config = smoke_transformer_config(max_seq_len=64) if dry_run else transformer_config()
    return TransformerCausalLM(config).to(device)


def cleanup(device: torch.device) -> int:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        return torch.cuda.memory_allocated(device)
    return 0


def run_trial(
    model_type: str,
    sequence: int,
    microbatch: int,
    *,
    warmup: int,
    measured: int,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
    dry_run: bool,
    trial_kind: str,
) -> dict[str, Any]:
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = None
    optimizer = None
    batch_values: tuple[torch.Tensor, ...] | None = None
    record: dict[str, Any] = {
        "model_type": model_type,
        "sequence_length": sequence,
        "microbatch": microbatch,
        "tokens_per_optimizer_step": microbatch * max(0, sequence - 1),
        "warmup_iterations": warmup,
        "measured_iterations": measured,
        "trial_kind": trial_kind,
        "oom": False,
        "dtype": str(dtype).removeprefix("torch."),
        "sdpa_backend": sdpa_report(),
        "deterministic_mode": torch.are_deterministic_algorithms_enabled(),
        "gpu_model": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "git_sha": git_sha(),
    }
    try:
        model = build_model(model_type, dry_run=dry_run, device=device)
        model.train()
        count = unique_parameter_count(model)
        expected = None if dry_run else EXPECTED_COUNTS[model_type]
        if expected is not None and count != expected:
            raise RuntimeError(f"{model_type} parameter count changed: {count} != {expected}")
        record["parameter_count"] = count
        record["config_hash"] = config_hash(model.config)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1
        )
        batch_values = make_batch(microbatch, sequence, model.config.vocab_size, seed, device)
        input_ids, labels, attention_mask, positions = batch_values
        times: list[dict[str, float]] = []
        losses: list[float] = []
        gradients: list[float] = []
        states: list[float] = []
        finite_gradients = True
        for iteration in range(warmup + measured):
            optimizer.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            total_start = time.perf_counter()
            forward_start = total_start
            with torch.autocast(
                device_type=device.type, dtype=dtype, enabled=dtype != torch.float32
            ):
                output = model(
                    input_ids,
                    labels=labels,
                    attention_mask=attention_mask,
                    position_ids=positions,
                    return_logits=False,
                )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            forward_stop = time.perf_counter()
            if output.loss is None or not bool(torch.isfinite(output.loss)):
                raise FloatingPointError("non-finite loss")
            output.loss.backward()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            backward_stop = time.perf_counter()
            finite = all(
                parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
                for parameter in model.parameters()
            )
            finite_gradients &= finite
            if not finite:
                raise FloatingPointError("non-finite gradient")
            gradient = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            optimizer_start = time.perf_counter()
            optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            optimizer_stop = time.perf_counter()
            if iteration >= warmup:
                times.append(
                    {
                        "forward": forward_stop - forward_start,
                        "backward": backward_stop - forward_stop,
                        "optimizer": optimizer_stop - optimizer_start,
                        "total": optimizer_stop - total_start,
                    }
                )
                losses.append(float(output.loss.detach()))
                gradients.append(gradient)
                state_norm = recurrent_state_norm(output.recurrent_state)
                if state_norm is not None:
                    states.append(state_norm)
            # Do not retain an autograd graph while allocating the next iteration.
            del output
        totals = [item["total"] for item in times]
        token_count = int(labels[:, 1:].ne(-100).sum())
        record.update(
            {
                "forward_time": statistics.median(item["forward"] for item in times),
                "backward_time": statistics.median(item["backward"] for item in times),
                "optimizer_step_time": statistics.median(item["optimizer"] for item in times),
                "total_step_time": statistics.median(totals),
                "median_step_time": statistics.median(totals),
                "p90_step_time": percentile(totals, 0.90),
                "tokens_per_second": token_count / statistics.median(totals),
                "supervised_tokens_per_step": token_count,
                "peak_allocated_vram": torch.cuda.max_memory_allocated(device)
                if device.type == "cuda"
                else 0,
                "peak_reserved_vram": torch.cuda.max_memory_reserved(device)
                if device.type == "cuda"
                else 0,
                "gradient_norm": statistics.median(gradients),
                "recurrent_state_norm": statistics.median(states) if states else None,
                "finite_loss": all(math.isfinite(value) for value in losses),
                "finite_gradients": finite_gradients,
                "loss": statistics.median(losses),
            }
        )
    except torch.OutOfMemoryError as error:
        record.update(
            {"oom": True, "error": str(error), "finite_loss": None, "finite_gradients": None}
        )
    finally:
        del batch_values, optimizer, model
        record["current_allocated_vram_after_cleanup"] = cleanup(device)
    return record


def priced(record: dict[str, Any], hourly_price: float | None) -> dict[str, Any]:
    if record.get("oom") or not record.get("tokens_per_second"):
        return record
    hours = 1_000_000 / float(record["tokens_per_second"]) / 3600
    record["estimated_gpu_hours_per_1m_supervised_tokens"] = hours
    record["estimated_cost_per_1m_supervised_tokens"] = (
        hours * hourly_price if hourly_price is not None else None
    )
    record["gpu_hourly_price"] = hourly_price
    return record


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def comparison_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Phase 1 benchmark comparison",
        "",
        f"Status: `{summary['status']}`. Frozen Git SHA: `{summary['git_sha']}`.",
        "",
        "| Sequence | Common microbatch | Model | tokens/s | median step (s) | "
        "forward (s) | backward (s) | optimizer (s) | peak allocated GiB | "
        "peak reserved GiB |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in summary.get("common_comparisons", []):
        for model_type in ("hybrid", "transformer"):
            record = result[model_type]
            gib = 1024**3
            lines.append(
                f"| {result['sequence_length']} | {result['common_microbatch']} | {model_type} | "
                f"{record['tokens_per_second']:.2f} | {record['median_step_time']:.4f} | "
                f"{record['forward_time']:.4f} | {record['backward_time']:.4f} | "
                f"{record['optimizer_step_time']:.4f} | "
                f"{record['peak_allocated_vram'] / gib:.2f} | "
                f"{record['peak_reserved_vram'] / gib:.2f} |"
            )
    lines.extend(
        [
            "",
            "Capacity-search OOMs are expected and are not benchmark failures. "
            "Measurements are hardware-system results only; they do not answer "
            "the scientific model-comparison question.",
            "",
        ]
    )
    return "\n".join(lines)


def recommendation(
    summary: dict[str, Any], total_memory: int, raw: list[dict[str, Any]]
) -> dict[str, Any]:
    candidates: list[tuple[int, int, dict[str, Any]]] = []
    for comparison in summary["common_comparisons"]:
        max_reserved = max(
            comparison["hybrid"]["peak_reserved_vram"],
            comparison["transformer"]["peak_reserved_vram"],
        )
        if max_reserved <= total_memory * 0.90:
            candidates.append(
                (comparison["sequence_length"], comparison["common_microbatch"], comparison)
            )
    source = "common_measured"
    if candidates:
        _, _, selected = max(candidates, key=lambda item: (item[0], item[1]))
    else:
        source = "capacity_search"
        indexed = {
            (row["sequence_length"], row["microbatch"], row["model_type"]): row
            for row in raw
            if row.get("trial_kind") == "capacity_search" and not row.get("oom")
        }
        safe: list[tuple[int, int, dict[str, Any]]] = []
        for sequence in summary["individual_maximum_microbatches"]:
            maximum = min(summary["individual_maximum_microbatches"][sequence].values())
            for microbatch in range(1, maximum + 1):
                hybrid = indexed.get((int(sequence), microbatch, "hybrid"))
                transformer = indexed.get((int(sequence), microbatch, "transformer"))
                if hybrid is None or transformer is None:
                    continue
                if (
                    max(hybrid["peak_reserved_vram"], transformer["peak_reserved_vram"])
                    <= total_memory * 0.90
                ):
                    safe.append(
                        (
                            int(sequence),
                            microbatch,
                            {
                                "sequence_length": int(sequence),
                                "common_microbatch": microbatch,
                                "hybrid": hybrid,
                                "transformer": transformer,
                            },
                        )
                    )
        if not safe:
            raise RuntimeError("no empirical common configuration retains 10% VRAM headroom")
        _, _, selected = max(safe, key=lambda item: (item[0], item[1]))
    sequence = selected["sequence_length"]
    microbatch = selected["common_microbatch"]
    accumulation = max(1, math.ceil(8192 / (sequence * microbatch)))
    result: dict[str, Any] = {
        "schema_version": 1,
        "sequence_length": sequence,
        "microbatch": microbatch,
        "gradient_accumulation": accumulation,
        "effective_batch_size": microbatch * accumulation,
        "effective_tokens_per_optimizer_update": sequence * microbatch * accumulation,
        "vram_headroom_requirement": 0.10,
        "measurement_source": source,
        "models": {},
    }
    for model_type in ("hybrid", "transformer"):
        record = selected[model_type]
        speed = float(record["tokens_per_second"])
        result["models"][model_type] = {
            "expected_tokens_per_second": speed,
            "expected_peak_allocated_vram_bytes": record["peak_allocated_vram"],
            "expected_peak_reserved_vram_bytes": record["peak_reserved_vram"],
            "estimated_hours": {
                label: tokens / speed / 3600
                for label, tokens in (("1m", 1_000_000), ("5m", 5_000_000), ("10m", 10_000_000))
            },
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--sequence-lengths", nargs="+", type=int, default=[512, 1024, 2048])
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase1"))
    parser.add_argument("--gpu-hourly-price", type=float)
    parser.add_argument("--warmup-iterations", type=int, default=5)
    parser.add_argument("--measured-iterations", type=int, default=20)
    parser.add_argument("--max-microbatch", type=int, default=128)
    parser.add_argument(
        "--fixed-microbatches",
        nargs="+",
        type=int,
        help="bounded common microbatch for each --sequence-lengths entry; skips capacity search",
    )
    parser.add_argument("--seed", type=int, default=20260802)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--resume-capacity",
        action="store_true",
        help="reuse completed capacity_search rows from the output JSONL",
    )
    args = parser.parse_args()
    if not frozen_base_is_ancestor():
        raise SystemExit(f"benchmark branch is not based on frozen SHA {FROZEN_SHA}")
    if args.gpu_hourly_price is not None and args.gpu_hourly_price < 0:
        raise SystemExit("--gpu-hourly-price must be non-negative")
    if args.fixed_microbatches is not None:
        if len(args.fixed_microbatches) != len(args.sequence_lengths):
            raise SystemExit("--fixed-microbatches must match --sequence-lengths")
        if any(value <= 0 for value in args.fixed_microbatches):
            raise SystemExit("fixed microbatches must be positive")
        if args.resume_capacity:
            raise SystemExit("--fixed-microbatches and --resume-capacity are mutually exclusive")
    if args.warmup_iterations < 5 and not args.dry_run:
        raise SystemExit("official benchmark requires at least 5 warmup iterations")
    if args.measured_iterations < 20 and not args.dry_run:
        raise SystemExit("official benchmark requires at least 20 measured iterations")
    requested_cuda = args.device.startswith("cuda")
    suitable = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    status = "executed" if requested_cuda and suitable and not args.dry_run else "dry_run"
    if requested_cuda and not suitable and not args.dry_run:
        status = "not_executed_no_gpu"
        args.dry_run = True
        args.device = "cpu"
        args.dtype = "float32"
        args.sequence_lengths = [32]
        args.warmup_iterations = 1
        args.measured_iterations = 1
        args.max_microbatch = 2
    device = torch.device(args.device)
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    args.output.mkdir(parents=True, exist_ok=True)
    raw_path = args.output / "raw_measurements.jsonl"
    if args.resume_capacity:
        if not raw_path.exists():
            raise SystemExit("--resume-capacity requires an existing raw_measurements.jsonl")
        raw = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines()]
        raw = [row for row in raw if row.get("trial_kind") == "capacity_search"]
        raw_path.write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in raw), encoding="utf-8"
        )
    else:
        raw_path.write_text("", encoding="utf-8")
        raw = []
    write_json(args.output / "environment.json", environment(status))
    maximums: dict[int, dict[str, int]] = {}
    for sequence in args.sequence_lengths:
        maximums[sequence] = {}
        for model_type in ("hybrid", "transformer"):
            if args.fixed_microbatches is not None:
                maximums[sequence][model_type] = args.fixed_microbatches[
                    args.sequence_lengths.index(sequence)
                ]
                continue
            if args.resume_capacity:
                candidates = [
                    row
                    for row in raw
                    if row.get("sequence_length") == sequence
                    and row.get("model_type") == model_type
                    and row.get("dtype") == str(dtype).removeprefix("torch.")
                    and row.get("git_sha") == git_sha()
                ]
                stable_rows = [row for row in candidates if not row.get("oom")]
                oom_rows = [row for row in candidates if row.get("oom")]
                if not stable_rows or (not oom_rows and not args.dry_run):
                    raise SystemExit(
                        "incomplete resumable capacity evidence for "
                        f"{model_type} sequence {sequence}"
                    )
                stable = max(int(row["microbatch"]) for row in stable_rows)
                first_oom = min((int(row["microbatch"]) for row in oom_rows), default=stable + 1)
                if first_oom != stable + 1:
                    raise SystemExit(
                        "non-contiguous resumable capacity evidence for "
                        f"{model_type} sequence {sequence}"
                    )
                maximums[sequence][model_type] = stable
                continue
            stable = 0
            for microbatch in range(1, args.max_microbatch + 1):
                trial = priced(
                    run_trial(
                        model_type,
                        sequence,
                        microbatch,
                        warmup=0,
                        measured=1,
                        device=device,
                        dtype=dtype,
                        seed=args.seed,
                        dry_run=args.dry_run,
                        trial_kind="capacity_search",
                    ),
                    args.gpu_hourly_price,
                )
                raw.append(trial)
                with raw_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(trial, sort_keys=True) + "\n")
                if trial["oom"]:
                    break
                stable = microbatch
            if stable == args.max_microbatch and not args.dry_run:
                raise RuntimeError("capacity search reached --max-microbatch without OOM")
            if stable == 0:
                raise RuntimeError(f"{model_type} cannot fit microbatch 1 at sequence {sequence}")
            maximums[sequence][model_type] = stable
    validated: dict[tuple[int, str, int], dict[str, Any]] = {}
    for sequence in args.sequence_lengths:
        for model_type in ("hybrid", "transformer"):
            candidate = maximums[sequence][model_type]
            while candidate > 0:
                trial = priced(
                    run_trial(
                        model_type,
                        sequence,
                        candidate,
                        warmup=args.warmup_iterations,
                        measured=args.measured_iterations,
                        device=device,
                        dtype=dtype,
                        seed=args.seed,
                        dry_run=args.dry_run,
                        trial_kind="stability_validation",
                    ),
                    args.gpu_hourly_price,
                )
                raw.append(trial)
                with raw_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(trial, sort_keys=True) + "\n")
                if not trial["oom"]:
                    validated[(sequence, model_type, candidate)] = trial
                    maximums[sequence][model_type] = candidate
                    break
                candidate -= 1
            if candidate == 0:
                raise RuntimeError(
                    f"{model_type} cannot complete the measured protocol at sequence {sequence}"
                )

    common_comparisons = []
    for sequence in args.sequence_lengths:
        common = min(maximums[sequence].values())
        comparison: dict[str, Any] = {"sequence_length": sequence, "common_microbatch": common}
        for model_type in ("hybrid", "transformer"):
            common_trial = validated.get((sequence, model_type, common))
            if common_trial is None:
                common_trial = priced(
                    run_trial(
                        model_type,
                        sequence,
                        common,
                        warmup=args.warmup_iterations,
                        measured=args.measured_iterations,
                        device=device,
                        dtype=dtype,
                        seed=args.seed,
                        dry_run=args.dry_run,
                        trial_kind="common_measured",
                    ),
                    args.gpu_hourly_price,
                )
                raw.append(common_trial)
                with raw_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(common_trial, sort_keys=True) + "\n")
            if common_trial["oom"]:
                raise RuntimeError(
                    "common microbatch unexpectedly OOMed during measured comparison"
                )
            comparison[model_type] = common_trial
        common_comparisons.append(comparison)
    summary = {
        "schema_version": 1,
        "status": status,
        "git_sha": git_sha(),
        "individual_maximum_microbatches": maximums,
        "common_comparisons": common_comparisons,
        "gpu_hourly_price": args.gpu_hourly_price,
        "selection_basis": (
            "bounded_fixed_microbatches_with_at_least_10_percent_empirical_headroom"
            if args.fixed_microbatches is not None
            else "incremental_capacity_search"
        ),
    }
    write_json(args.output / "summary.json", summary)
    (args.output / "comparison.md").write_text(comparison_markdown(summary), encoding="utf-8")
    total_memory = (
        torch.cuda.get_device_properties(device).total_memory if device.type == "cuda" else 1 << 60
    )
    (args.output / "recommended_pilot_config.yaml").write_text(
        yaml.safe_dump(recommendation(summary, total_memory, raw), sort_keys=False),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
