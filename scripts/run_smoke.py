#!/usr/bin/env python3
"""Run an implementation-only smoke job and persist validation artifacts."""

from __future__ import annotations

import argparse
import itertools
import json
import platform
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from samatnext_ui.config import smoke_hybrid_config, smoke_transformer_config
from samatnext_ui.data import PackedBatch, UIRecord, pack_causal_sequences
from samatnext_ui.evaluation import evaluate_metrics, parse_design
from samatnext_ui.modeling import BaseCausalLM, HybridCausalLM, TransformerCausalLM
from samatnext_ui.tokenization import ByteBPETokenizer, canonical_hash
from samatnext_ui.training import (
    TelemetryWriter,
    Trainer,
    load_checkpoint,
    save_checkpoint,
    seed_everything,
)

SEED = 31_415
ATTRIBUTE_OPTIONS: dict[str, list[object]] = {
    "accent": ["blue", "amber", "violet", "green", "coral"],
    "component_count": [2, 3, 4, 5, 6],
    "density": ["compact", "comfortable", "spacious"],
    "layout": ["grid", "stack", "sidebar", "split"],
    "motion": ["none", "subtle", "spring", "fade"],
    "page_type": ["landing", "dashboard", "portfolio", "store", "documentation"],
    "responsive": ["mobile-first", "desktop-first", "fluid"],
    "section_order": [
        ["header", *middle, "footer"]
        for middle in itertools.permutations(("hero", "features", "content"))
    ],
    "theme": ["light", "dark", "high-contrast"],
    "typography": ["sans", "serif", "mono"],
}


def _context(record: UIRecord) -> str:
    return f"<user>{record.input['prompt']}</user><assistant>"


def _pack(records: list[UIRecord], tokenizer: ByteBPETokenizer, *, shuffle: bool) -> PackedBatch:
    contexts = [tokenizer.encode(_context(record)) for record in records]
    sequences = [
        [*context, *tokenizer.encode(record.target_text())]
        for context, record in zip(contexts, records, strict=True)
    ]
    return pack_causal_sequences(
        sequences,
        sequence_length=256,
        bos_id=tokenizer.token_id("<bos>"),
        eos_id=tokenizer.token_id("<eos>"),
        pad_id=tokenizer.token_id("<pad>"),
        sep_id=tokenizer.token_id("<sep>"),
        mask_user_tokens=True,
        user_lengths=[len(value) for value in contexts],
        seed=SEED,
        shuffle=shuffle,
    )


@torch.no_grad()
def _validation_loss(
    model: BaseCausalLM,
    batch: PackedBatch,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> float:
    was_training = model.training
    weighted_loss = 0.0
    target_count = 0
    try:
        model.eval()
        for start in range(0, batch.input_ids.shape[0], 32):
            stop = start + 32
            inputs = batch.input_ids[start:stop].to(device)
            labels = batch.labels[start:stop].to(device)
            masks = batch.attention_mask[start:stop].to(device)
            positions = batch.position_ids[start:stop].to(device)
            count = int((labels[:, 1:].ne(-100) & masks[:, :-1]).sum())
            with torch.autocast(
                device_type=device.type,
                dtype=dtype if dtype != torch.float32 else torch.bfloat16,
                enabled=dtype != torch.float32,
            ):
                loss = model(
                    inputs,
                    labels=labels,
                    attention_mask=masks,
                    position_ids=positions,
                    return_logits=False,
                ).loss
            if loss is None or not bool(torch.isfinite(loss)):
                raise FloatingPointError("non-finite held-out validation loss")
            weighted_loss += float(loss) * count
            target_count += count
    finally:
        model.train(was_training)
    return weighted_loss / target_count


@torch.no_grad()
def _score_option(
    model: BaseCausalLM,
    tokenizer: ByteBPETokenizer,
    prefix: str,
    option: object,
    device: torch.device,
) -> float:
    option_ids = tokenizer.encode(json.dumps(option, separators=(",", ":")))
    prefix_ids = tokenizer.encode(prefix)
    if not option_ids or len(prefix_ids) >= model.config.max_sequence_length:
        raise ValueError("schema-constrained generation exceeded model context")
    input_ids = torch.tensor([prefix_ids[-model.config.max_sequence_length :]], device=device)
    logits = model(input_ids, return_logits=True).logits
    if logits is None:
        raise RuntimeError("generation requested logits but model returned none")
    return float(logits[0, -1, option_ids[0]])


def _generate_graph(
    model: BaseCausalLM,
    tokenizer: ByteBPETokenizer,
    record: UIRecord,
    device: torch.device,
) -> tuple[str, dict[str, object]]:
    # Grammar tokens are forced; every attribute value is selected greedily from its
    # legal domain using the model's next-token logits. The target is never a prefix.
    from samatnext_ui.data.synthetic import graph_from_attributes

    context = _context(record)
    partial = context + '<design>{"attributes":{'
    selected: dict[str, object] = {}
    was_training = model.training
    try:
        model.eval()
        for index, key in enumerate(ATTRIBUTE_OPTIONS):
            if index:
                partial += ","
            partial += json.dumps(key) + ":"
            scored = [
                (_score_option(model, tokenizer, partial, option, device), option)
                for option in ATTRIBUTE_OPTIONS[key]
            ]
            option = max(enumerate(scored), key=lambda item: (item[1][0], -item[0]))[1][1]
            selected[key] = option
            partial += json.dumps(option, separators=(",", ":"))
    finally:
        model.train(was_training)
    graph = graph_from_attributes(selected)
    design = f"<design>{json.dumps(graph, sort_keys=True, separators=(',', ':'))}</design>"
    if len(tokenizer.encode(context + design)) > model.config.max_sequence_length:
        raise ValueError("generated design graph exceeds maximum context length")
    return context + design, selected


def _convergence(losses: list[float], requested_steps: int) -> dict[str, object]:
    applicable = requested_steps >= 100 and len(losses) >= 100
    first = sum(losses[0:10]) / 10 if applicable else None
    last = sum(losses[90:100]) / 10 if applicable else None
    ratio = last / first if first is not None and last is not None and first != 0 else None
    return {
        "applicable": applicable,
        "steps_1_10_mean": first,
        "steps_91_100_mean": last,
        "ratio": ratio,
        "threshold": 0.80,
        "passed": ratio < 0.80 if applicable and ratio is not None else False,
    }


def _environment(args: argparse.Namespace, git_sha: str) -> dict[str, object]:
    return {
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "platform": platform.platform(),
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device": args.device,
        "dtype": args.dtype,
        "git_commit_sha": git_sha,
    }


def _comparison(directory: Path) -> None:
    reports: dict[str, dict[str, Any]] = {}
    for model_type in ("hybrid", "transformer"):
        path = directory / model_type / "report.json"
        if path.exists():
            report = json.loads(path.read_text(encoding="utf-8"))
            if report.get("schema_version") == 2:
                reports[model_type] = report
    if len(reports) != 2:
        return
    lines = [
        "# Smoke implementation comparison",
        "",
        "Smoke runs validate infrastructure only; they are not scientific evidence.",
        "",
        "| Model | Final train loss | Held-out loss | Convergence ratio | Parameters |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in ("hybrid", "transformer"):
        report = reports[name]
        ratio = report["convergence"]["ratio"]
        lines.append(
            f"| {name} | {report['final_loss']:.6f} | {report['heldout_validation_loss']:.6f} | "
            f"{ratio if ratio is not None else 'n/a'} | {report['parameter_count']} |"
        )
    (directory / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> int:
    if args.steps <= 0:
        raise ValueError("steps must be positive")
    seed_everything(SEED)
    from samatnext_ui.data.synthetic import generate_synthetic_corpus

    corpus = generate_synthetic_corpus(4096, 512, seed=SEED, sequence_length=256)
    fixture = Path(__file__).parents[1] / "tests" / "fixtures" / "tiny_tokenizer.json"
    tokenizer = ByteBPETokenizer.load(fixture)
    training_batch = _pack(corpus.training, tokenizer, shuffle=True)
    validation_batch = _pack(corpus.validation, tokenizer, shuffle=False)
    config = smoke_hybrid_config() if args.model == "hybrid" else smoke_transformer_config()
    model_class = HybridCausalLM if args.model == "hybrid" else TransformerCausalLM
    model = model_class(config)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    telemetry_jsonl = output / "telemetry.jsonl"
    telemetry_csv = output / "telemetry.csv"
    telemetry = TelemetryWriter(telemetry_jsonl, telemetry_csv)
    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    effective_steps = min(args.steps, 2) if args.failure_injection == "convergence" else args.steps
    trainer = Trainer(
        model,
        device=args.device,
        dtype=dtype,
        telemetry=telemetry,
        batch_size=64,
    )
    if args.failure_injection == "nan-loss":
        next(model.parameters()).data.fill_(float("nan"))
    if args.failure_injection == "nonfinite-gradient":
        next(model.parameters()).register_hook(  # type: ignore[no-untyped-call]
            lambda gradient: torch.full_like(gradient, float("inf"))
        )
    try:
        result = trainer.train(training_batch, effective_steps)
    finally:
        telemetry.close()
    losses = [1.0] * 100 if args.failure_injection == "convergence" else result.losses
    heldout_loss = _validation_loss(
        model, validation_batch, device=torch.device(args.device), dtype=dtype
    )

    checkpoint = output / "checkpoint.pt"
    save_checkpoint(
        checkpoint,
        model,
        trainer.optimizer,
        step=args.steps,
        tokenizer_identity="tests/fixtures/tiny_tokenizer.json",
        tokenizer_hash=tokenizer.identity_hash(),
        seeds={"global": SEED, "data": SEED},
    )
    sample = validation_batch.input_ids[:1].to(args.device)
    sample_mask = validation_batch.attention_mask[:1].to(args.device)
    sample_positions = validation_batch.position_ids[:1].to(args.device)
    model.eval()
    expected = model(sample, attention_mask=sample_mask, position_ids=sample_positions).logits
    restored = model_class(config)
    restored_step = load_checkpoint(checkpoint, restored)
    restored = restored.to(args.device).eval()
    actual = restored(sample, attention_mask=sample_mask, position_ids=sample_positions).logits
    checkpoint_match = expected is not None and actual is not None and torch.equal(expected, actual)
    if args.failure_injection == "checkpoint":
        checkpoint_match = False

    validation_record = corpus.validation[0]
    first, selected = _generate_graph(
        restored, tokenizer, validation_record, torch.device(args.device)
    )
    second, _ = _generate_graph(restored, tokenizer, validation_record, torch.device(args.device))
    deterministic_generation = first == second
    generated_text = (
        "<design>not-json</design>" if args.failure_injection == "unparseable" else first
    )
    graph = parse_design(generated_text)
    expected_graph = parse_design(validation_record.target_text())
    if expected_graph is None:
        raise RuntimeError("held-out target graph is invalid")
    expected_attributes = expected_graph["attributes"]
    metrics = evaluate_metrics(
        generated_text,
        prompt=str(validation_record.input["prompt"]),
        expected_attributes=expected_attributes,
    )
    convergence = _convergence(losses, args.steps)
    report: dict[str, Any] = {
        "schema_version": 2,
        "model": args.model,
        "steps": args.steps,
        "device": args.device,
        "dtype": args.dtype,
        "dataset": {
            "training_examples": len(corpus.training),
            "validation_examples": len(corpus.validation),
            "seed": corpus.seed,
            "sequence_length": corpus.sequence_length,
            "training_packed_rows": int(training_batch.input_ids.shape[0]),
            "validation_packed_rows": int(validation_batch.input_ids.shape[0]),
            "training_token_utilization": training_batch.token_utilization,
            "target_only_labels": True,
            "deterministic_batch_size": trainer.batch_size,
            "full_training_pass_completed": (
                args.steps * trainer.batch_size >= training_batch.input_ids.shape[0]
            ),
            "validation_used_for_optimization": False,
        },
        "parameter_count": trainer.parameter_count,
        "config_hash": trainer.config_hash,
        "git_commit_sha": trainer.git_sha,
        "final_loss": result.losses[-1],
        "heldout_validation_loss": heldout_loss,
        "finite_losses": all(torch.isfinite(torch.tensor(result.losses))),
        "finite_gradients": all(record.finite_gradient for record in result.records),
        "convergence": convergence,
        "checkpoint": {
            "restored_step": restored_step,
            "logits_exact": checkpoint_match,
            "tied_weight_preserved": restored.lm_head.weight is restored.token_embeddings.weight,
            "retained": not args.retain_evidence,
        },
        "generation": {
            "deterministic": deterministic_generation,
            "mode": "schema_constrained_greedy",
            "prompt_record_id": validation_record.record_id,
            "starts_from_prompt_not_target": True,
            "parseable": graph is not None,
        },
        "metrics": metrics,
        "scientific_evidence": False,
    }
    generated_example = {
        "record_id": validation_record.record_id,
        "prompt": validation_record.input["prompt"],
        "target": validation_record.target_text(),
        "generated": generated_text,
        "model_selected_attributes": selected,
        "metrics": metrics,
    }
    telemetry_summary = {
        "steps": len(result.records),
        "first": asdict(result.records[0]),
        "last": asdict(result.records[-1]),
        "losses": result.losses,
        "heldout_validation_loss": heldout_loss,
        "telemetry_schema_hash": canonical_hash(sorted(asdict(result.records[0]))),
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    if args.retain_evidence:
        (output / "telemetry-summary.json").write_text(
            json.dumps(telemetry_summary, indent=2, sort_keys=True) + "\n"
        )
        (output / "generated-example.json").write_text(
            json.dumps(generated_example, indent=2, sort_keys=True) + "\n"
        )
        (output / "environment.json").write_text(
            json.dumps(_environment(args, trainer.git_sha), indent=2, sort_keys=True) + "\n"
        )
        checkpoint.unlink(missing_ok=True)
        telemetry_jsonl.unlink(missing_ok=True)
        telemetry_csv.unlink(missing_ok=True)
    _comparison(output.parent)
    valid = (
        report["finite_losses"]
        and report["finite_gradients"]
        and checkpoint_match
        and deterministic_generation
        and graph is not None
        and metrics["schema_validity"]["value"] == 1.0
        and (not convergence["applicable"] or convergence["passed"])
    )
    print(
        f"model={args.model} steps={args.steps} final_loss={result.losses[-1]:.6f} "
        f"heldout_loss={heldout_loss:.6f} convergence_ratio={convergence['ratio']} "
        f"passed={convergence['passed']}"
    )
    return 0 if valid else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("hybrid", "transformer"), required=True)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--retain-evidence", action="store_true")
    parser.add_argument(
        "--failure-injection",
        choices=("nan-loss", "nonfinite-gradient", "checkpoint", "unparseable", "convergence"),
        help=argparse.SUPPRESS,
    )
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FloatingPointError, RuntimeError, ValueError) as error:
        print(f"smoke failure: {error}", file=sys.stderr)
        raise SystemExit(1) from error
