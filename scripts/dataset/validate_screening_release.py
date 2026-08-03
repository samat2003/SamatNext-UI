#!/usr/bin/env python3
"""Fail-closed validation for the provisional 24K screening release."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from samatnext_ui.data.design_graph_v2 import canonical_json, validate_graph
from samatnext_ui.data.schema import UIRecord
from samatnext_ui.tokenization import ByteBPETokenizer
from samatnext_ui.tokenization.byte_bpe import (
    SCREENING_LEGITIMATE_ENTRIES,
    SCREENING_RESERVED_TOKENS,
    SCREENING_VOCAB_SIZE,
    SPECIAL_TOKENS,
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected object: {path}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.dataset
    failures: list[str] = []
    checks: Counter[str] = Counter()

    def require(condition: bool, message: str) -> None:
        checks["total"] += 1
        if condition:
            checks["passed"] += 1
        else:
            failures.append(message)

    tokenizer_path = root / "tokenizer/tokenizer.json"
    tokenizer = ByteBPETokenizer.load(tokenizer_path)
    metadata = read_json(root / "tokenizer/vocab_metadata.json")
    require(tokenizer.vocab_size == SCREENING_VOCAB_SIZE, "tokenizer size is not 24000")
    require(
        metadata.get("legitimate_corpus_vocab_size") == SCREENING_LEGITIMATE_ENTRIES,
        "legitimate vocabulary size is not 23844",
    )
    require(metadata.get("reserved_token_count") == 156, "reserved token count is not 156")
    for token in SPECIAL_TOKENS:
        require(tokenizer.token_id(token) >= 0, f"missing required token: {token}")
    reserved_ids = set(range(SCREENING_LEGITIMATE_ENTRIES, SCREENING_VOCAB_SIZE))
    for offset, token in enumerate(SCREENING_RESERVED_TOKENS):
        require(
            tokenizer.token_id(token) == SCREENING_LEGITIMATE_ENTRIES + offset,
            f"reserved ID mismatch: {token}",
        )
        require(
            not reserved_ids.intersection(tokenizer.encode(token)),
            f"reserved ID reachable by normal encoding: {token}",
        )

    lock = read_json(root / "sources.lock.json")
    license_hashes = {sha256(path) for path in (root / "LICENSES").glob("*.txt")}
    require(len(lock.get("sources", [])) == 8, "source lock must contain exactly eight sources")
    for source in lock.get("sources", []):
        require(source.get("license") == "MIT", f"non-MIT source: {source.get('repository')}")
        require(
            source.get("license_sha256") in license_hashes,
            f"license hash not preserved: {source.get('repository')}",
        )

    all_families: dict[str, str] = {}
    split_counts: dict[str, int] = {}
    tokenizer_hash = sha256(tokenizer_path)
    for manifest_path in sorted((root / "manifests").glob("*.json")):
        if manifest_path.name == "tokenizer-training.json":
            continue
        manifest = read_json(manifest_path)
        split = str(manifest["split"])
        require(manifest.get("release_status") == "provisional_screening", f"bad status: {split}")
        require(
            manifest.get("tokenizer_sha256") == tokenizer_hash,
            f"tokenizer hash mismatch: {split}",
        )
        if split == "train":
            require(
                manifest.get("screening_supervised_token_budget") == 1_000_000,
                "train budget is not exactly 1000000",
            )
        records: list[dict[str, Any]] = []
        for relative in manifest["shards"]:
            shard = (manifest_path.parent / relative).resolve()
            require(
                sha256(shard) == manifest["shard_sha256"][relative],
                f"shard hash mismatch: {shard.name}",
            )
            for line_number, line in enumerate(shard.read_text(encoding="utf-8").splitlines(), 1):
                try:
                    record = json.loads(line)
                    parsed = UIRecord.from_json(record)
                    text = record["target"]["text"]
                    graph = json.loads(text[len("<design>") : -len("</design>")])
                    validate_graph(graph)
                    require(
                        canonical_json(graph) == text[len("<design>") : -len("</design>")],
                        f"noncanonical graph: {record['id']}",
                    )
                    encoded = tokenizer.encode(parsed.canonical_text())
                    require(
                        not reserved_ids.intersection(encoded),
                        f"reserved ID emitted for record: {record['id']}",
                    )
                    require(
                        len(encoded) <= 2048,
                        f"record exceeds context: {record['id']}",
                    )
                    records.append(record)
                except Exception as error:  # fail closed with record context
                    failures.append(f"{shard.name}:{line_number}: {error}")
        require(len(records) == manifest["record_count"], f"record count mismatch: {split}")
        split_counts[split] = len(records)
        for record in records:
            family = record["metadata"]["family_id"]
            previous = all_families.setdefault(family, split)
            require(previous == split, f"family leakage between {previous} and {split}: {family}")

    corpus = root / "tokenizer/training-corpus.txt"
    tokenizer_manifest = read_json(root / "manifests/tokenizer-training.json")
    require(
        sha256(corpus) == tokenizer_manifest["shard_sha256"]["../tokenizer/training-corpus.txt"],
        "canonical tokenizer corpus hash mismatch",
    )
    require(len(failures) == 0, "one or more validation failures occurred")
    report = {
        "release_status": "provisional_screening",
        "status": "passed" if not failures else "failed",
        "checks": dict(checks),
        "failures": failures,
        "split_record_counts": split_counts,
        "tokenizer_sha256": tokenizer_hash,
        "source_lock_sha256": sha256(root / "sources.lock.json"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
