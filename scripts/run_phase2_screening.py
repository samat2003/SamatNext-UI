#!/usr/bin/env python3
"""Matched provisional Phase 2 screening with exact supervised-token gates."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import platform
import random
import subprocess
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from samatnext_ui.config import ModelConfig, hybrid_config, transformer_config
from samatnext_ui.data import UIRecord, read_manifest
from samatnext_ui.data.design_graph_v2 import validate_graph
from samatnext_ui.modeling import BaseCausalLM, HybridCausalLM, TransformerCausalLM
from samatnext_ui.tokenization import ByteBPETokenizer, canonical_hash
from samatnext_ui.training import save_checkpoint, seed_everything
from samatnext_ui.training.trainer import unique_parameter_count

SEED = 31_415
CONTEXT = 2_048
MICROBATCH = 12
EVAL_BATCH = 4
TARGET_TOKENS = 1_000_000
CHECKPOINTS = (250_000, 500_000, 750_000, 1_000_000)
HOURLY_PRICE_USD = 2.29


@dataclass(frozen=True)
class PackedRows:
    input_ids: Tensor
    labels: Tensor
    attention_mask: Tensor
    position_ids: Tensor


@dataclass(frozen=True)
class BatchPiece:
    row: int
    labels: Tensor
    token_count: int
    checkpoint: int | None


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def screening_config(model_type: str) -> ModelConfig:
    return hybrid_config() if model_type == "hybrid" else transformer_config()


def model_class(model_type: str) -> type[BaseCausalLM]:
    return HybridCausalLM if model_type == "hybrid" else TransformerCausalLM


def build_stream(
    records: list[UIRecord], tokenizer: ByteBPETokenizer, target_budget: int
) -> PackedRows:
    if not records or target_budget <= 0:
        raise ValueError("records and target budget must be non-empty")
    bos = tokenizer.token_id("<bos>")
    eos = tokenizer.token_id("<eos>")
    sep = tokenizer.token_id("<sep>")
    pad = tokenizer.token_id("<pad>")
    stream: list[int] = []
    trainable: list[bool] = []
    positions: list[int] = []
    supervised = 0
    record_index = 0
    while supervised < target_budget:
        record = records[record_index % len(records)]
        record_index += 1
        source = tokenizer.encode(record.source_text())
        target = tokenizer.encode(record.target_text())
        remaining = target_budget - supervised
        selected_target = target[:remaining]
        tokens = [bos, *source, *selected_target]
        flags = [False] * (1 + len(source)) + [True] * len(selected_target)
        if len(selected_target) == len(target):
            tokens.extend((eos, sep))
            flags.extend((False, False))
        for offset, (token, flag) in enumerate(zip(tokens, flags, strict=True)):
            stream.append(token)
            trainable.append(flag)
            positions.append(offset)
        supervised += len(selected_target)
    rows: list[list[int]] = []
    labels: list[list[int]] = []
    masks: list[list[bool]] = []
    position_rows: list[list[int]] = []
    stride = CONTEXT - 1
    for start in range(0, len(stream) - 1, stride):
        stop = min(start + CONTEXT, len(stream))
        valid = stop - start
        padding = CONTEXT - valid
        row = stream[start:stop]
        row_labels = [token if trainable[index] else -100 for index, token in enumerate(row, start)]
        row_labels[0] = -100
        rows.append(row + [pad] * padding)
        labels.append(row_labels + [-100] * padding)
        masks.append([True] * valid + [False] * padding)
        position_rows.append(positions[start:stop] + [0] * padding)
    packed = PackedRows(
        torch.tensor(rows, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
        torch.tensor(masks, dtype=torch.bool),
        torch.tensor(position_rows, dtype=torch.long),
    )
    actual = int(packed.labels[:, 1:].ne(-100).sum())
    if actual != target_budget:
        raise RuntimeError(f"packed target count {actual} != exact budget {target_budget}")
    return packed


def split_at_checkpoints(packed: PackedRows) -> list[BatchPiece]:
    pieces: list[BatchPiece] = []
    processed = 0
    milestone_index = 0
    for row in range(packed.labels.shape[0]):
        valid = torch.nonzero(packed.labels[row].ne(-100), as_tuple=False).flatten().tolist()
        offset = 0
        while offset < len(valid):
            milestone = CHECKPOINTS[milestone_index]
            allowance = milestone - processed
            take = min(allowance, len(valid) - offset)
            selected = valid[offset : offset + take]
            labels = torch.full_like(packed.labels[row], -100)
            labels[selected] = packed.labels[row, selected]
            processed += take
            offset += take
            reached = milestone if processed == milestone else None
            pieces.append(BatchPiece(row, labels, take, reached))
            if reached is not None and milestone_index + 1 < len(CHECKPOINTS):
                milestone_index += 1
    if processed != TARGET_TOKENS or pieces[-1].checkpoint != TARGET_TOKENS:
        raise RuntimeError("checkpoint partition did not end at exactly one million tokens")
    return pieces


def iter_microbatches(
    packed: PackedRows, pieces: list[BatchPiece]
) -> list[tuple[PackedRows, int, int | None]]:
    result: list[tuple[PackedRows, int, int | None]] = []
    pending: list[BatchPiece] = []
    for piece in pieces:
        pending.append(piece)
        if len(pending) == MICROBATCH or piece.checkpoint is not None:
            checkpoint = piece.checkpoint
            token_count = sum(item.token_count for item in pending)
            rows = [item.row for item in pending]
            label_rows = [item.labels for item in pending]
            while len(rows) < MICROBATCH:
                rows.append(pending[-1].row)
                label_rows.append(torch.full_like(pending[-1].labels, -100))
            indices = torch.tensor(rows, dtype=torch.long)
            result.append(
                (
                    PackedRows(
                        packed.input_ids.index_select(0, indices),
                        torch.stack(label_rows),
                        packed.attention_mask.index_select(0, indices),
                        packed.position_ids.index_select(0, indices),
                    ),
                    token_count,
                    checkpoint,
                )
            )
            pending = []
    if pending:
        raise RuntimeError("final checkpoint must flush the last microbatch")
    return result


def optimizer_for(model: BaseCausalLM) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1, fused=True
    )


def train_step(
    model: BaseCausalLM,
    optimizer: torch.optim.Optimizer,
    batch: PackedRows,
    step: int,
    device: torch.device,
) -> tuple[float, float, float]:
    model.train()
    learning_rate = 3e-4 * min(1.0, step / 10)
    for group in optimizer.param_groups:
        group["lr"] = learning_rate
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        output = model(
            batch.input_ids.to(device),
            labels=batch.labels.to(device),
            attention_mask=batch.attention_mask.to(device),
            position_ids=batch.position_ids.to(device),
            return_logits=False,
        )
    if output.loss is None or not bool(torch.isfinite(output.loss)):
        raise FloatingPointError(f"non-finite loss at step {step}")
    output.loss.backward()
    if not all(
        parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
        for parameter in model.parameters()
    ):
        raise FloatingPointError(f"non-finite gradient at step {step}")
    gradient_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
    optimizer.step()
    torch.cuda.synchronize(device)
    return float(output.loss.detach()), gradient_norm, learning_rate


def parse_graph(text: str) -> dict[str, Any] | None:
    start, stop = text.find("<design>"), text.find("</design>")
    if start < 0 or stop < 0 or stop <= start:
        return None
    try:
        graph = json.loads(text[start + len("<design>") : stop])
    except json.JSONDecodeError:
        return None
    return graph if isinstance(graph, dict) else None


def prf(predicted: Counter[str], gold: Counter[str]) -> tuple[float, float, float]:
    true_positive = sum((predicted & gold).values())
    precision = true_positive / max(1, sum(predicted.values()))
    recall = true_positive / max(1, sum(gold.values()))
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    return precision, recall, f1


def graph_items(graph: dict[str, Any], key: str) -> Counter[str]:
    return Counter(json.dumps(item, sort_keys=True, separators=(",", ":")) for item in graph[key])


def score_prediction(record: UIRecord, prediction: str) -> dict[str, float]:
    gold_text = record.target_text()
    gold = parse_graph(gold_text)
    predicted = parse_graph(prediction)
    parse_valid = float(predicted is not None)
    schema_valid = 0.0
    if predicted is not None:
        try:
            validate_graph(predicted)
            schema_valid = 1.0
        except ValueError:
            pass
    if predicted is None or gold is None:
        return {
            "parse_validity": parse_valid,
            "schema_validity": schema_valid,
            "prompt_constraint_satisfaction": 0.0,
            "component_precision": 0.0,
            "component_recall": 0.0,
            "component_f1": 0.0,
            "edge_precision": 0.0,
            "edge_recall": 0.0,
            "edge_f1": 0.0,
            "sibling_order_accuracy": 0.0,
            "responsive_rule_satisfaction": 0.0,
            "interaction_edge_accuracy": 0.0,
            "normalized_graph_edit_distance": 1.0,
        }
    predicted_components = Counter(node.get("component", "") for node in predicted.get("nodes", []))
    gold_components = Counter(node["component"] for node in gold["nodes"])
    component_precision, component_recall, component_f1 = prf(
        predicted_components, gold_components
    )
    predicted_edges = (
        graph_items(predicted, "edges")
        if isinstance(predicted.get("edges"), list)
        else Counter()
    )
    gold_edges = graph_items(gold, "edges")
    edge_precision, edge_recall, edge_f1 = prf(predicted_edges, gold_edges)
    constraints = record.input.get("constraints", {})
    required_components = set(constraints.get("required_components", []))
    component_set = set(predicted_components)
    responsive_ok = not constraints.get("responsive") or bool(predicted.get("responsive"))
    constraint_parts = [required_components.issubset(component_set), responsive_ok]
    gold_order = {(edge["source"], edge["target"]): edge["order"] for edge in gold["edges"]}
    predicted_order = {
        (edge.get("source"), edge.get("target")): edge.get("order")
        for edge in predicted.get("edges", [])
        if isinstance(edge, dict)
    }
    sibling = sum(predicted_order.get(key) == value for key, value in gold_order.items()) / max(
        1, len(gold_order)
    )
    gold_responsive = graph_items(gold, "responsive")
    pred_responsive = (
        graph_items(predicted, "responsive")
        if isinstance(predicted.get("responsive"), list)
        else Counter()
    )
    responsive_score = sum((gold_responsive & pred_responsive).values()) / max(
        1, sum(gold_responsive.values())
    )
    gold_interactions = graph_items(gold, "interactions")
    pred_interactions = (
        graph_items(predicted, "interactions")
        if isinstance(predicted.get("interactions"), list)
        else Counter()
    )
    interaction_score = sum((gold_interactions & pred_interactions).values()) / max(
        1, sum(gold_interactions.values())
    )
    item_pairs = (
        (Counter(json.dumps(node, sort_keys=True) for node in predicted.get("nodes", [])),
         Counter(json.dumps(node, sort_keys=True) for node in gold["nodes"])),
        (predicted_edges, gold_edges),
        (pred_responsive, gold_responsive),
        (pred_interactions, gold_interactions),
    )
    edits = sum(
        sum((left - right).values()) + sum((right - left).values())
        for left, right in item_pairs
    )
    total = sum(sum(left.values()) + sum(right.values()) for left, right in item_pairs)
    return {
        "parse_validity": parse_valid,
        "schema_validity": schema_valid,
        "prompt_constraint_satisfaction": sum(constraint_parts) / len(constraint_parts),
        "component_precision": component_precision,
        "component_recall": component_recall,
        "component_f1": component_f1,
        "edge_precision": edge_precision,
        "edge_recall": edge_recall,
        "edge_f1": edge_f1,
        "sibling_order_accuracy": sibling,
        "responsive_rule_satisfaction": responsive_score,
        "interaction_edge_accuracy": interaction_score,
        "normalized_graph_edit_distance": min(1.0, edits / max(1, total)),
    }


def evaluation_subset(records: list[UIRecord], size: int = 24) -> list[UIRecord]:
    buckets: dict[tuple[str, str], list[UIRecord]] = defaultdict(list)
    for record in records:
        key = (str(record.metadata["source"]), str(record.metadata["page_category"]))
        buckets[key].append(record)
    selected: dict[str, UIRecord] = {}
    for key in sorted(buckets):
        item = sorted(buckets[key], key=lambda value: value.record_id)[0]
        selected[item.record_id] = item
    remaining = sorted(
        (item for item in records if item.record_id not in selected),
        key=lambda item: item.record_id,
    )
    random.Random(SEED).shuffle(remaining)
    for item in remaining:
        if len(selected) >= size:
            break
        selected[item.record_id] = item
    return sorted(selected.values(), key=lambda item: item.record_id)[:size]


@torch.no_grad()
def generate(
    model: BaseCausalLM,
    records: list[UIRecord],
    tokenizer: ByteBPETokenizer,
    device: torch.device,
    max_new_tokens: int = 128,
) -> list[str]:
    outputs: list[str] = []
    close_id = tokenizer.token_id("</design>")
    pad_id = tokenizer.token_id("<pad>")
    bos_id = tokenizer.token_id("<bos>")
    model.eval()
    for start in range(0, len(records), EVAL_BATCH):
        group = records[start : start + EVAL_BATCH]
        prompts = [[bos_id, *tokenizer.encode(record.source_text())] for record in group]
        maximum = max(len(prompt) for prompt in prompts)
        ids = torch.full((len(group), maximum), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(group), maximum), dtype=torch.bool, device=device)
        positions = torch.zeros((len(group), maximum), dtype=torch.long, device=device)
        for index, prompt in enumerate(prompts):
            offset = maximum - len(prompt)
            ids[index, offset:] = torch.tensor(prompt, device=device)
            mask[index, offset:] = True
            positions[index, offset:] = torch.arange(len(prompt), device=device)
        generated: list[list[int]] = [[] for _ in group]
        finished = [False] * len(group)
        lengths = [len(prompt) for prompt in prompts]
        for _ in range(max_new_tokens):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                result = model(ids, attention_mask=mask, position_ids=positions, return_logits=True)
            assert result.logits is not None
            next_ids = result.logits[:, -1].argmax(dim=-1)
            active = torch.tensor([not value for value in finished], device=device)
            appended = torch.where(active, next_ids, torch.full_like(next_ids, pad_id))
            ids = torch.cat((ids, appended[:, None]), dim=1)
            mask = torch.cat((mask, active[:, None]), dim=1)
            next_positions = torch.tensor(lengths, device=device)
            positions = torch.cat((positions, next_positions[:, None]), dim=1)
            for index, token in enumerate(appended.tolist()):
                if finished[index]:
                    continue
                generated[index].append(token)
                lengths[index] += 1
                if token == close_id:
                    finished[index] = True
            if all(finished):
                break
        outputs.extend(tokenizer.decode(tokens) for tokens in generated)
        del result, ids, mask, positions, next_ids, appended
        gc.collect()
        torch.cuda.empty_cache()
    return outputs


@torch.no_grad()
def heldout_loss(
    model: BaseCausalLM,
    records: list[UIRecord],
    tokenizer: ByteBPETokenizer,
    device: torch.device,
) -> float:
    budget = sum(len(tokenizer.encode(record.target_text())) for record in records)
    packed = build_stream(records, tokenizer, budget)
    model.eval()
    weighted = 0.0
    count = 0
    for start in range(0, packed.input_ids.shape[0], EVAL_BATCH):
        stop = min(start + EVAL_BATCH, packed.input_ids.shape[0])
        labels = packed.labels[start:stop].to(device)
        valid = int(labels[:, 1:].ne(-100).sum())
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            output = model(
                packed.input_ids[start:stop].to(device),
                labels=labels,
                attention_mask=packed.attention_mask[start:stop].to(device),
                position_ids=packed.position_ids[start:stop].to(device),
                return_logits=False,
            )
        assert output.loss is not None
        weighted += float(output.loss) * valid
        count += valid
        del output, labels
        gc.collect()
        torch.cuda.empty_cache()
    return weighted / max(1, count)


def evaluate(
    model: BaseCausalLM,
    records: list[UIRecord],
    tokenizer: ByteBPETokenizer,
    device: torch.device,
) -> dict[str, Any]:
    started = time.perf_counter()
    memory_before = torch.cuda.memory_allocated(device)
    loss = heldout_loss(model, records, tokenizer, device)
    predictions = generate(model, records, tokenizer, device)
    scores = [
        score_prediction(record, prediction)
        for record, prediction in zip(records, predictions, strict=True)
    ]
    metric_names = list(scores[0])
    metrics = {name: sum(score[name] for score in scores) / len(scores) for name in metric_names}
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "heldout_loss": loss,
        **metrics,
        "primary_capability_metric": "component_f1",
        "primary_capability_value": metrics["component_f1"],
        "record_count": len(records),
        "subset_ids_sha256": hashlib.sha256(
            "\n".join(record.record_id for record in records).encode()
        ).hexdigest(),
        "evaluation_wall_seconds": time.perf_counter() - started,
        "cuda_allocated_before_bytes": memory_before,
        "cuda_allocated_after_bytes": torch.cuda.memory_allocated(device),
        "predictions": [
            {"id": record.record_id, "prediction": prediction}
            for record, prediction in zip(records, predictions, strict=True)
        ],
    }


def environment() -> dict[str, Any]:
    gpu = torch.cuda.get_device_properties(0)
    return {
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "cuda": torch.version.cuda,
        "driver": subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip(),
        "gpu": gpu.name,
        "gpu_total_memory_bytes": gpu.total_memory,
        "bf16_supported": torch.cuda.is_bf16_supported(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "hourly_price_usd": HOURLY_PRICE_USD,
        "hourly_price_source": "https://lambda.ai/instances",
    }


def make_model(model_type: str, device: torch.device) -> BaseCausalLM:
    seed_everything(SEED)
    model = model_class(model_type)(screening_config(model_type))
    return model.to(device=device, dtype=torch.bfloat16)


def run_sanity(args: argparse.Namespace, packed: PackedRows) -> dict[str, Any]:
    device = torch.device("cuda")
    model = make_model(args.model, device)
    optimizer = optimizer_for(model)
    batch = PackedRows(*(value[:MICROBATCH] for value in (
        packed.input_ids, packed.labels, packed.attention_mask, packed.position_ids
    )))
    torch.cuda.reset_peak_memory_stats(device)
    measured: list[dict[str, float]] = []
    for step in range(1, 11):
        started = time.perf_counter()
        loss, gradient_norm, _ = train_step(model, optimizer, batch, step, device)
        elapsed = time.perf_counter() - started
        if step > 5:
            measured.append({"loss": loss, "gradient_norm": gradient_norm, "step_seconds": elapsed})
    allocated = torch.cuda.max_memory_allocated(device)
    reserved = torch.cuda.max_memory_reserved(device)
    total = torch.cuda.get_device_properties(device).total_memory
    headroom = (total - reserved) / total
    report = {
        "model": args.model,
        "status": "passed" if headroom >= 0.10 else "failed",
        "warmup_iterations": 5,
        "measured_iterations": 5,
        "context_length": CONTEXT,
        "microbatch": MICROBATCH,
        "dtype": "bfloat16",
        "finite_losses": all(math.isfinite(item["loss"]) for item in measured),
        "finite_gradients": all(math.isfinite(item["gradient_norm"]) for item in measured),
        "median_step_seconds": sorted(item["step_seconds"] for item in measured)[2],
        "mean_loss": sum(item["loss"] for item in measured) / len(measured),
        "peak_allocated_bytes": allocated,
        "peak_reserved_bytes": reserved,
        "vram_headroom_fraction": headroom,
        "measurements": measured,
    }
    if not report["finite_losses"] or not report["finite_gradients"] or headroom < 0.10:
        report["status"] = "failed"
    write_json(args.output / args.model / "sanity.json", report)
    del optimizer, model
    torch.cuda.empty_cache()
    if report["status"] != "passed":
        raise RuntimeError(f"{args.model} sanity gate failed")
    return report


def run_training(
    args: argparse.Namespace,
    packed: PackedRows,
    validation: list[UIRecord],
    test: list[UIRecord],
    tokenizer: ByteBPETokenizer,
) -> dict[str, Any]:
    device = torch.device("cuda")
    model = make_model(args.model, device)
    optimizer = optimizer_for(model)
    pieces = split_at_checkpoints(packed)
    batches = iter_microbatches(packed, pieces)
    model_dir = args.output / args.model
    checkpoint_dir = args.checkpoints / args.model
    model_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    telemetry_path = model_dir / "telemetry.jsonl"
    telemetry = telemetry_path.open("w", encoding="utf-8")
    processed = 0
    started = time.perf_counter()
    checkpoint_reports: list[dict[str, Any]] = []
    torch.cuda.reset_peak_memory_stats(device)
    try:
        for step, (batch, token_count, checkpoint) in enumerate(batches, 1):
            step_started = time.perf_counter()
            loss, gradient_norm, learning_rate = train_step(model, optimizer, batch, step, device)
            processed += token_count
            wall = time.perf_counter() - started
            row = {
                "step": step,
                "model": args.model,
                "loss": loss,
                "gradient_norm": gradient_norm,
                "learning_rate": learning_rate,
                "supervised_tokens": processed,
                "step_supervised_tokens": token_count,
                "tokens_per_second": processed / wall,
                "step_seconds": time.perf_counter() - step_started,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
                "wall_seconds": wall,
                "estimated_cost_usd": wall / 3600 * HOURLY_PRICE_USD,
            }
            telemetry.write(json.dumps(row, sort_keys=True) + "\n")
            telemetry.flush()
            if checkpoint is not None:
                optimizer.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
                checkpoint_path = checkpoint_dir / f"supervised-{checkpoint:07d}.pt"
                save_checkpoint(
                    checkpoint_path,
                    model,
                    optimizer,
                    step=checkpoint,
                    tokenizer_identity=tokenizer.identity_hash(),
                    tokenizer_hash=sha256(args.tokenizer),
                    seeds={"python": SEED, "torch": SEED, "cuda": SEED},
                )
                eval_report = evaluate(model, validation, tokenizer, device)
                gc.collect()
                torch.cuda.empty_cache()
                checkpoint_report = {
                    "supervised_tokens": checkpoint,
                    "checkpoint": str(checkpoint_path),
                    "checkpoint_sha256": sha256(checkpoint_path),
                    "training": row,
                    "validation": eval_report,
                }
                checkpoint_reports.append(checkpoint_report)
                write_json(model_dir / f"validation-{checkpoint:07d}.json", checkpoint_report)
    finally:
        telemetry.close()
    if processed != TARGET_TOKENS:
        raise RuntimeError(f"processed {processed}, expected exactly {TARGET_TOKENS}")
    test_report = evaluate(model, test, tokenizer, device)
    write_json(model_dir / "test-1000000.json", test_report)
    total_wall = time.perf_counter() - started
    summary = {
        "release_status": "provisional_screening",
        "model": args.model,
        "seed": SEED,
        "supervised_tokens": processed,
        "context_length": CONTEXT,
        "microbatch": MICROBATCH,
        "dtype": "bfloat16",
        "parameter_count": unique_parameter_count(model),
        "config": model.config.to_dict(),
        "config_hash": canonical_hash(model.config.to_dict()),
        "tokenizer_sha256": sha256(args.tokenizer),
        "train_manifest_sha256": sha256(args.train_manifest),
        "validation_manifest_sha256": sha256(args.validation_manifest),
        "test_manifest_sha256": sha256(args.test_manifest),
        "wall_seconds": total_wall,
        "estimated_cost_usd": total_wall / 3600 * HOURLY_PRICE_USD,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "checkpoints": checkpoint_reports,
        "test": test_report,
        "scientific_claim": "screening evidence only; does not settle the scientific question",
    }
    write_json(model_dir / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("hybrid", "transformer"), required=True)
    parser.add_argument("--mode", choices=("sanity", "train"), required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument("--test-manifest", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints/phase2"))
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Phase 2 screening requires a BF16-capable CUDA GPU")
    torch.set_float32_matmul_precision("high")
    seed_everything(SEED)
    train, train_manifest = read_manifest(args.train_manifest)
    validation_all, _ = read_manifest(args.validation_manifest)
    test_all, _ = read_manifest(args.test_manifest)
    tokenizer = ByteBPETokenizer.load(args.tokenizer)
    if tokenizer.vocab_size != 24_000:
        raise RuntimeError("screening tokenizer must contain exactly 24000 entries")
    if train_manifest.get("screening_supervised_token_budget") != TARGET_TOKENS:
        raise RuntimeError("train manifest does not freeze the exact one-million-token budget")
    packed = build_stream(train, tokenizer, TARGET_TOKENS)
    validation = evaluation_subset(validation_all)
    test = evaluation_subset(test_all)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "environment.json", environment())
    write_json(
        args.output / "frozen_evaluation_subsets.json",
        {
            "seed": SEED,
            "validation_ids": [record.record_id for record in validation],
            "test_ids": [record.record_id for record in test],
        },
    )
    result = (
        run_sanity(args, packed)
        if args.mode == "sanity"
        else run_training(args, packed, validation, test, tokenizer)
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
