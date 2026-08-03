#!/usr/bin/env python3
"""Build deterministic direct-source design-graph-v2 candidates."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).parents[2]))

from samatnext_ui.data.design_graph_v2 import ComponentMappings
from scripts.dataset.core import (
    assign_splits,
    cluster_near_duplicates,
    deduplicate,
    sha256_bytes,
)
from scripts.dataset.extractors import load_adapter
from scripts.dataset.fetch_sources import validate_lock


def matches(path: str, patterns: list[str]) -> bool:
    for pattern in patterns:
        expression: list[str] = []
        index = 0
        while index < len(pattern):
            if pattern.startswith("**/", index):
                expression.append("(?:.*/)?")
                index += 3
            elif pattern.startswith("**", index):
                expression.append(".*")
                index += 2
            elif pattern[index] == "*":
                expression.append("[^/]*")
                index += 1
            elif pattern[index] == "?":
                expression.append("[^/]")
                index += 1
            else:
                expression.append(re.escape(pattern[index]))
                index += 1
        if re.fullmatch("".join(expression), path):
            return True
    return False


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(json.dumps(record, sort_keys=True) + "\n" for record in records)
    path.write_text(content, encoding="utf-8")
    return sha256_bytes(content.encode())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--lock", type=Path, default=Path("datasets/ui_library_graph_v2/sources.lock.json")
    )
    args = parser.parse_args()
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    sources = validate_lock(lock)
    mappings = ComponentMappings(Path("configs"))
    records: list[dict[str, Any]] = []
    rejections: dict[str, Counter[str]] = {}
    extraction: dict[str, dict[str, int]] = {}
    for source in sources:
        repository = source["repository"]
        root = args.sources / repository.replace("/", "__")
        resolved = (
            __import__("subprocess")
            .run(
                ["git", "rev-parse", "HEAD"],
                cwd=root,
                check=True,
                capture_output=True,
                text=True,
            )
            .stdout.strip()
        )
        if resolved != source["commit"]:
            raise RuntimeError(f"source commit drift for {repository}")
        adapter = load_adapter(source["extractor"])
        rejected: Counter[str] = Counter()
        scanned = accepted = 0
        paths = sorted(path for path in root.rglob("*") if path.is_file())
        for path in paths:
            relative = path.relative_to(root).as_posix()
            if not matches(relative, source["included_paths"]):
                continue
            if matches(relative, source["excluded_paths"]):
                rejected["excluded_by_lock"] += 1
                continue
            scanned += 1
            result = adapter.extract(path, root, source, mappings)
            if result.record is None:
                rejected[result.rejection or "unknown_rejection"] += 1
            else:
                records.append(result.record)
                accepted += 1
        rejections[repository] = rejected
        extraction[repository] = {"scanned": scanned, "accepted_before_dedup": accepted}

    records, dedup_report = deduplicate(records)
    records, borderline = cluster_near_duplicates(records)
    splits = assign_splits(records)
    args.output.mkdir(parents=True, exist_ok=True)
    manifests: dict[str, Any] = {}
    for split, split_records in splits.items():
        path = args.output / "shards" / f"{split}-000.jsonl"
        digest = write_jsonl(path, split_records)
        manifest = {
            "schema_version": 1,
            "release": "ui-library-graph-v2-core1m",
            "split": split,
            "shards": [f"../shards/{split}-000.jsonl"],
            "shard_sha256": {f"../shards/{split}-000.jsonl": digest},
            "record_count": len(split_records),
        }
        name = "train-core1m" if split == "train" else split
        write_json(args.output / "manifests" / f"{name}.json", manifest)
        manifests[split] = manifest
    tokenizer_manifest = dict(manifests["train"])
    tokenizer_manifest["purpose"] = "tokenizer_training_train_split_only"
    write_json(args.output / "manifests" / "tokenizer-training.json", tokenizer_manifest)
    write_json(
        args.output / "reports" / "extraction_rejections.json",
        {
            "extraction": extraction,
            "rejections": {source: dict(counter) for source, counter in rejections.items()},
        },
    )
    write_json(args.output / "reports" / "deduplication.json", dedup_report)
    write_json(args.output / "reports" / "near_duplicate_borderline.json", borderline)
    write_json(
        args.output / "reports" / "source_distribution.json",
        dict(Counter(record["metadata"]["source"] for record in records)),
    )
    write_json(
        args.output / "reports" / "page_distribution.json",
        dict(Counter(record["metadata"]["page_category"] for record in records)),
    )
    write_json(
        args.output / "reports" / "quality_scores.json",
        {
            "minimum": min(
                (record["metadata"]["quality_score"] for record in records), default=None
            ),
            "records": len(records),
        },
    )
    print(
        json.dumps(
            {
                "accepted_after_dedup": len(records),
                "splits": {name: len(values) for name, values in splits.items()},
                "rejections": sum(sum(counter.values()) for counter in rejections.values()),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
