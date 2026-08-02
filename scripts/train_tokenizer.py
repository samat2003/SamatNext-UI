#!/usr/bin/env python3
"""Train deterministic local byte-BPE artifacts from ordered manifest shards."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from samatnext_ui.tokenization import TokenizerConfig, train_tokenizer_artifacts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=32_000)
    parser.add_argument("--min-frequency", type=int, default=2)
    args = parser.parse_args()
    manifest = json.loads(args.data_manifest.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("shards"), list):
        raise ValueError("manifest must contain an ordered shards list")
    paths = [args.data_manifest.parent / shard for shard in manifest["shards"]]
    config = TokenizerConfig(args.vocab_size, args.min_frequency)
    result = train_tokenizer_artifacts(paths, args.output, config)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
