#!/usr/bin/env python3
"""Select and check a deterministic stratified 50-record screening audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from samatnext_ui.data.design_graph_v2 import validate_graph
from samatnext_ui.data.schema import UIRecord


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=31_415)
    args = parser.parse_args()
    records: list[dict[str, Any]] = []
    for path in sorted((args.dataset / "shards").glob("*-000.jsonl")):
        if path.name == "train-pool-000.jsonl":
            continue
        records.extend(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_page: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_source[record["metadata"]["source"]].append(record)
        by_page[record["metadata"]["page_category"]].append(record)
    rng = random.Random(args.seed)
    selected: dict[str, dict[str, Any]] = {}
    for groups in (by_source, by_page):
        for key in sorted(groups):
            candidates = sorted(groups[key], key=lambda item: item["id"])
            chosen = candidates[rng.randrange(len(candidates))]
            selected[chosen["id"]] = chosen
    remaining = sorted(
        (item for item in records if item["id"] not in selected),
        key=lambda item: item["id"],
    )
    rng.shuffle(remaining)
    for record in remaining:
        if len(selected) == 50:
            break
        selected[record["id"]] = record
    if len(selected) != 50:
        raise RuntimeError("could not select exactly 50 audit records")

    entries: list[dict[str, Any]] = []
    for record in sorted(selected.values(), key=lambda item: item["id"]):
        parsed = UIRecord.from_json(record)
        target = record["target"]["text"]
        graph = json.loads(target[len("<design>") : -len("</design>")])
        validate_graph(graph)
        constraints = record["input"]["constraints"]
        components = {node["component"] for node in graph["nodes"]}
        copy_values = {
            value
            for node in graph["nodes"]
            for value in node["props"].values()
            if isinstance(value, str)
        }
        checklist = {
            "record_schema": True,
            "graph_schema": True,
            "source_provenance_present": all(
                record["metadata"].get(key)
                for key in ("source", "source_commit", "source_path", "license_sha256")
            ),
            "required_components_satisfied": set(
                constraints.get("required_components", [])
            ).issubset(components),
            "required_copy_satisfied": set(constraints.get("required_copy", [])).issubset(
                copy_values
            ),
            "responsive_constraint_satisfied": (
                not constraints.get("responsive") or bool(graph["responsive"])
            ),
            "prompt_is_source_derived_description": (
                record["metadata"].get("prompt_origin")
                == "deterministic_source_description"
            ),
        }
        entries.append(
            {
                "id": record["id"],
                "source": record["metadata"]["source"],
                "page_category": record["metadata"]["page_category"],
                "source_path": record["metadata"]["source_path"],
                "prompt": parsed.input["prompt"],
                "checklist": checklist,
                "passed": all(checklist.values()),
            }
        )
    source_counts = Counter(entry["source"] for entry in entries)
    page_counts = Counter(entry["page_category"] for entry in entries)
    report = {
        "release_status": "provisional_screening",
        "audit_scope": "accelerated_50_record_spot_check",
        "formal_200_record_audit_status": "pending",
        "selection_seed": args.seed,
        "selection_sha256": hashlib.sha256(
            "\n".join(entry["id"] for entry in entries).encode()
        ).hexdigest(),
        "record_count": len(entries),
        "all_passed": all(entry["passed"] for entry in entries),
        "source_coverage": dict(sorted(source_counts.items())),
        "page_category_coverage": dict(sorted(page_counts.items())),
        "records": entries,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "records"}, indent=2))
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
