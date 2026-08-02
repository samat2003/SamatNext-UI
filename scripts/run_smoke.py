#!/usr/bin/env python3
"""Run an implementation-only smoke job and persist validation artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

from samatnext_ui.config import smoke_hybrid_config, smoke_transformer_config
from samatnext_ui.data import pack_causal_sequences
from samatnext_ui.evaluation import evaluate_metrics, greedy_generate, parse_design
from samatnext_ui.modeling import HybridCausalLM, TransformerCausalLM
from samatnext_ui.tokenization import ByteBPETokenizer
from samatnext_ui.training import (
    TelemetryWriter,
    Trainer,
    load_checkpoint,
    save_checkpoint,
    seed_everything,
)


def _comparison(directory: Path) -> None:
    reports: dict[str, dict[str, Any]] = {}
    for model_type in ("hybrid", "transformer"):
        path = directory / model_type / "report.json"
        if path.exists():
            reports[model_type] = json.loads(path.read_text(encoding="utf-8"))
    if len(reports) != 2:
        return
    lines = [
        "# Smoke implementation comparison",
        "",
        "Smoke runs validate infrastructure only; they are not scientific evidence.",
        "",
        "| Model | Final loss | Convergence ratio | Parameters |",
        "|---|---:|---:|---:|",
    ]
    for name in ("hybrid", "transformer"):
        report = reports[name]
        convergence = report["convergence"]
        ratio = convergence["ratio"]
        lines.append(
            f"| {name} | {report['final_loss']:.6f} | "
            f"{ratio if ratio is not None else 'n/a'} | {report['parameter_count']} |"
        )
    (directory / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> int:
    seed_everything(31_415)
    # Delayed smoke-only import keeps synthetic code out of production import paths.
    from samatnext_ui.data.synthetic import generate_synthetic_corpus

    corpus = generate_synthetic_corpus(4096, 512, seed=31_415, sequence_length=128)
    fixture = Path(__file__).parents[1] / "tests" / "fixtures" / "tiny_tokenizer.json"
    tokenizer = ByteBPETokenizer.load(fixture)
    target_text = corpus.training[0].target_text()
    calibration = tokenizer.encode(target_text)[:126]
    batch = pack_causal_sequences(
        [calibration],
        sequence_length=128,
        bos_id=tokenizer.token_id("<bos>"),
        eos_id=tokenizer.token_id("<eos>"),
        pad_id=tokenizer.token_id("<pad>"),
        sep_id=tokenizer.token_id("<sep>"),
        seed=31_415,
    )
    config = smoke_hybrid_config() if args.model == "hybrid" else smoke_transformer_config()
    model_class = HybridCausalLM if args.model == "hybrid" else TransformerCausalLM
    model = model_class(config)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    telemetry = TelemetryWriter(output / "telemetry.jsonl", output / "telemetry.csv")
    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    try:
        trainer = Trainer(model, device=args.device, dtype=dtype, telemetry=telemetry)
        result = trainer.train(batch, args.steps)
    finally:
        telemetry.close()

    checkpoint = output / "checkpoint.pt"
    save_checkpoint(
        checkpoint,
        model,
        trainer.optimizer,
        step=args.steps,
        tokenizer_identity="tests/fixtures/tiny_tokenizer.json",
        tokenizer_hash=tokenizer.identity_hash(),
        seeds={"global": 31_415, "data": 31_415},
    )
    sample = batch.input_ids[:1].to(args.device)
    sample_mask = batch.attention_mask[:1].to(args.device)
    sample_positions = batch.position_ids[:1].to(args.device)
    model.eval()
    expected = model(
        sample, attention_mask=sample_mask, position_ids=sample_positions, return_logits=True
    ).logits
    restored = model_class(config)
    restored_step = load_checkpoint(checkpoint, restored)
    restored = restored.to(args.device).eval()
    actual = restored(
        sample, attention_mask=sample_mask, position_ids=sample_positions, return_logits=True
    ).logits
    checkpoint_match = expected is not None and actual is not None and torch.equal(expected, actual)

    generation_prompt = torch.tensor([tokenizer.encode(target_text)], device=args.device)
    first = greedy_generate(restored, generation_prompt, 1, eos_id=tokenizer.token_id("<eos>"))
    second = greedy_generate(restored, generation_prompt, 1, eos_id=tokenizer.token_id("<eos>"))
    deterministic_generation = torch.equal(first, second)
    generated_text = tokenizer.decode(first[0].tolist(), skip_special_tokens=False)
    graph = parse_design(generated_text)
    expected_graph = parse_design(target_text)
    expected_attributes = expected_graph.get("attributes", {}) if expected_graph else {}
    metrics = evaluate_metrics(generated_text, expected_attributes=expected_attributes)

    first_mean = sum(result.losses[:10]) / min(10, len(result.losses))
    last_mean = sum(result.losses[-10:]) / min(10, len(result.losses))
    ratio = last_mean / first_mean
    convergence_applicable = args.steps >= 20
    convergence_passed = ratio < 0.80 if convergence_applicable else None
    report: dict[str, Any] = {
        "schema_version": 1,
        "model": args.model,
        "steps": args.steps,
        "device": args.device,
        "dtype": args.dtype,
        "dataset": {
            "training_examples": len(corpus.training),
            "validation_examples": len(corpus.validation),
            "seed": corpus.seed,
            "sequence_length": corpus.sequence_length,
        },
        "parameter_count": trainer.parameter_count,
        "config_hash": trainer.config_hash,
        "git_commit_sha": trainer.git_sha,
        "final_loss": result.losses[-1],
        "finite_losses": all(torch.isfinite(torch.tensor(result.losses))),
        "finite_gradients": all(record.finite_gradient for record in result.records),
        "convergence": {
            "applicable": convergence_applicable,
            "first_10_mean": first_mean,
            "last_10_mean": last_mean,
            "ratio": ratio,
            "threshold": 0.80,
            "passed": convergence_passed,
        },
        "checkpoint": {
            "path": str(checkpoint),
            "restored_step": restored_step,
            "logits_exact": checkpoint_match,
        },
        "generation": {
            "deterministic": deterministic_generation,
            "text": generated_text,
            "graph": graph,
            "parseable": graph is not None,
        },
        "metrics": metrics,
        "telemetry": {
            "jsonl": str(output / "telemetry.jsonl"),
            "csv": str(output / "telemetry.csv"),
        },
        "scientific_evidence": False,
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _comparison(output.parent)
    valid = (
        report["finite_losses"]
        and report["finite_gradients"]
        and checkpoint_match
        and deterministic_generation
        and graph is not None
        and (convergence_passed is not False)
    )
    print(
        f"model={args.model} steps={args.steps} final_loss={result.losses[-1]:.6f} "
        f"convergence_ratio={ratio:.6f} passed={convergence_passed}"
    )
    return 0 if valid else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("hybrid", "transformer"), required=True)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--output", type=Path, required=True)
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FloatingPointError, RuntimeError, ValueError) as error:
        print(f"smoke failure: {error}", file=sys.stderr)
        raise SystemExit(1) from error
