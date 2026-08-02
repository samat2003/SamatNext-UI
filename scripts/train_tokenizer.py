#!/usr/bin/env python3
"""Train a deterministic byte-level BPE tokenizer from a production manifest."""

from __future__ import annotations

import argparse
from pathlib import Path

from samatnext_ui.data import read_manifest
from samatnext_ui.tokenizer import train_byte_bpe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=32_000)
    parser.add_argument("--min-frequency", type=int, default=2)
    args = parser.parse_args()
    records, _ = read_manifest(args.data_manifest)
    tokenizer = train_byte_bpe(
        (record.canonical_text() for record in records),
        args.vocab_size,
        min_frequency=args.min_frequency,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(args.output)
    print(f"saved deterministic {tokenizer.vocab_size}-token byte BPE to {args.output}")


if __name__ == "__main__":
    main()
