"""Production training entry point with explicit synthetic-data opt-in."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from samatnext_ui.config import hybrid_config, tiny_config, transformer_config
from samatnext_ui.data import pack_causal_sequences, read_manifest, tokenize_records
from samatnext_ui.models import HybridCausalLM, TransformerCausalLM
from samatnext_ui.synthetic import synthetic_ui_texts
from samatnext_ui.tokenizer import ByteBPETokenizer, train_byte_bpe
from samatnext_ui.training import TelemetryWriter, Trainer, seed_everything


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("hybrid", "transformer"), required=True)
    parser.add_argument("--data-manifest", type=Path)
    parser.add_argument("--allow-synthetic-smoke", action="store_true")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--sequence-length", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--seed", type=int, default=17)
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
        print(
            "error: choose production manifest or synthetic smoke data, not both", file=sys.stderr
        )
        return 2
    seed_everything(args.seed)
    if args.data_manifest is not None:
        records, manifest = read_manifest(args.data_manifest)
        tokenizer_path = args.tokenizer or args.data_manifest.parent / str(
            manifest.get("tokenizer", "tokenizer.json")
        )
        tokenizer = ByteBPETokenizer.load(tokenizer_path)
        sequences = tokenize_records(records, tokenizer)
        config = hybrid_config() if args.model == "hybrid" else transformer_config()
        if tokenizer.vocab_size != config.vocab_size:
            message = (
                f"production tokenizer has {tokenizer.vocab_size} tokens; "
                f"expected {config.vocab_size}"
            )
            raise ValueError(message)
    else:
        texts = synthetic_ui_texts(16, seed=args.seed)
        tokenizer = train_byte_bpe(texts, 320)
        sequences = [tokenizer.encode(text) for text in texts]
        config = tiny_config(args.model)
        config = type(config)(**{**config.to_dict(), "vocab_size": tokenizer.vocab_size})
    model = HybridCausalLM(config) if args.model == "hybrid" else TransformerCausalLM(config)
    batch = pack_causal_sequences(
        sequences,
        sequence_length=args.sequence_length,
        bos_id=tokenizer.token_id("<bos>"),
        eos_id=tokenizer.token_id("<eos>"),
        pad_id=tokenizer.token_id("<pad>"),
    )
    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    writer = TelemetryWriter(args.telemetry)
    try:
        losses = Trainer(model, device=args.device, dtype=dtype, telemetry=writer).train(
            batch, args.steps
        )
    finally:
        writer.close()
    print(f"model={args.model} steps={args.steps} final_loss={losses[-1]:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
