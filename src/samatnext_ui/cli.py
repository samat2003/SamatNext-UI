"""Production training CLI with explicit synthetic-smoke isolation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from samatnext_ui.config import (
    hybrid_config,
    smoke_hybrid_config,
    smoke_transformer_config,
    transformer_config,
)
from samatnext_ui.data import pack_causal_sequences, read_manifest
from samatnext_ui.modeling import HybridCausalLM, TransformerCausalLM
from samatnext_ui.tokenization import ByteBPETokenizer
from samatnext_ui.training import TelemetryWriter, Trainer, seed_everything


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("hybrid", "transformer"), required=True)
    parser.add_argument("--data-manifest", type=Path)
    parser.add_argument("--allow-synthetic-smoke", action="store_true")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--seed", type=int, default=31_415)
    parser.add_argument("--telemetry", type=Path, default=Path("telemetry.jsonl"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.data_manifest is None and not args.allow_synthetic_smoke:
        print(
            "error: --data-manifest is required unless --allow-synthetic-smoke is passed",
            file=sys.stderr,
        )
        return 2
    if args.data_manifest is not None and args.allow_synthetic_smoke:
        print("error: use production or synthetic data, not both", file=sys.stderr)
        return 2
    seed_everything(args.seed)
    if args.allow_synthetic_smoke:
        from samatnext_ui.data.synthetic import generate_synthetic_corpus

        records = generate_synthetic_corpus(64, 8, seed=args.seed).training
        fixture = Path(__file__).parents[2] / "tests" / "fixtures" / "tiny_tokenizer.json"
        tokenizer = ByteBPETokenizer.load(fixture)
        config = smoke_hybrid_config() if args.model == "hybrid" else smoke_transformer_config()
    else:
        assert args.data_manifest is not None
        records, manifest = read_manifest(args.data_manifest)
        tokenizer_path = args.tokenizer or args.data_manifest.parent / str(manifest["tokenizer"])
        tokenizer = ByteBPETokenizer.load(tokenizer_path)
        config = hybrid_config() if args.model == "hybrid" else transformer_config()
        if tokenizer.vocab_size != 32_000:
            raise ValueError("production tokenizer must contain exactly 32000 tokens")
    sequences: list[list[int]] = []
    user_lengths: list[int] = []
    for record in records:
        source = tokenizer.encode(record.source_text())
        target = tokenizer.encode(record.target_text())
        sequences.append([*source, *target])
        user_lengths.append(len(source))
    batch = pack_causal_sequences(
        sequences,
        sequence_length=args.sequence_length,
        bos_id=tokenizer.token_id("<bos>"),
        eos_id=tokenizer.token_id("<eos>"),
        pad_id=tokenizer.token_id("<pad>"),
        sep_id=tokenizer.token_id("<sep>"),
        mask_user_tokens=True,
        user_lengths=user_lengths,
        seed=args.seed,
    )
    model_class = HybridCausalLM if args.model == "hybrid" else TransformerCausalLM
    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    writer = TelemetryWriter(args.telemetry, args.telemetry.with_suffix(".csv"))
    try:
        result = Trainer(
            model_class(config), device=args.device, dtype=dtype, telemetry=writer
        ).train(batch, args.steps)
    finally:
        writer.close()
    print(f"model={args.model} steps={args.steps} final_loss={result.losses[-1]:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
