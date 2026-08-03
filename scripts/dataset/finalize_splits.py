#!/usr/bin/env python3
"""Apply the frozen tokenizer, context gate, quotas, and final split manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).parents[2]))

from samatnext_ui.data.design_graph_v2 import (
    canonicalize_graph,
    serialize_graph,
    sha256_text,
    structural_signature,
)
from samatnext_ui.data.schema import UIRecord
from samatnext_ui.tokenization import ByteBPETokenizer
from scripts.dataset.core import deduplicate, sha256_bytes


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> str:
    content = "".join(json.dumps(record, sort_keys=True) + "\n" for record in records)
    path.write_text(content, encoding="utf-8")
    return sha256_bytes(path.read_bytes())


def count_record(record: dict[str, Any], tokenizer: ByteBPETokenizer) -> tuple[int, int]:
    parsed = UIRecord.from_json(record)
    source = tokenizer.encode(parsed.source_text())
    target = tokenizer.encode(parsed.target_text())
    return len(source) + len(target) + 2, len(target)


def _subtree(node_id: str, children: dict[str, list[str]]) -> set[str]:
    result = {node_id}
    for child in children[node_id]:
        result.update(_subtree(child, children))
    return result


def _chunk_record(
    record: dict[str, Any], tokenizer: ByteBPETokenizer, maximum: int
) -> list[dict[str, Any]]:
    target = record["target"]["text"]
    graph = json.loads(target[len("<design>") : -len("</design>")])
    root = next(node["id"] for node in graph["nodes"] if node["kind"] == "page")
    children: dict[str, list[str]] = defaultdict(list)
    for edge in sorted(graph["edges"], key=lambda item: (item["source"], item["order"])):
        children[edge["source"]].append(edge["target"])
    split_parent = root
    ancestor_path: set[str] = set()
    while len(children[split_parent]) == 1:
        split_parent = children[split_parent][0]
        ancestor_path.add(split_parent)
    branches = [_subtree(child, children) for child in children[split_parent]]
    if len(branches) < 2:
        return []

    def make(selected: set[str], index: int) -> dict[str, Any] | None:
        included = selected | {root}
        if len(included) - 1 < 3:
            return None
        nodes = [node for node in graph["nodes"] if node["id"] in included]
        edges = [
            edge
            for edge in graph["edges"]
            if edge["source"] in included and edge["target"] in included
        ]
        edge_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for edge in edges:
            edge_groups[edge["source"]].append(edge)
        for siblings in edge_groups.values():
            for order, edge in enumerate(sorted(siblings, key=lambda item: item["order"])):
                edge["order"] = order
        interactions = [
            item
            for item in graph["interactions"]
            if item["source"] in included and item["target"] in included
        ]
        responsive = [item for item in graph["responsive"] if item["target"] in included]
        chunk_graph = canonicalize_graph(
            {
                **graph,
                "nodes": nodes,
                "edges": edges,
                "interactions": interactions,
                "responsive": responsive,
            }
        )
        graph_text = serialize_graph(chunk_graph)
        components = list(
            dict.fromkeys(
                node["component"] for node in chunk_graph["nodes"] if node["kind"] != "page"
            )
        )
        labels: list[str] = []
        copy_length = 0
        for node in chunk_graph["nodes"]:
            for key in ("label", "placeholder", "title", "alt", "aria-label"):
                value = node["props"].get(key)
                if (
                    isinstance(value, str)
                    and 3 <= len(value) <= 60
                    and value not in labels
                    and copy_length + len(value) <= 240
                ):
                    labels.append(value)
                    copy_length += len(value)
                    if len(labels) == 6:
                        break
            if len(labels) == 6:
                break
        chunk: dict[str, Any] = json.loads(json.dumps(record))
        chunk["id"] = f"{record['id']}-part-{index:03d}"
        chunk["input"]["prompt"] = (
            f"Create a {chunk_graph['page']['type']} React interface using "
            f"{chunk_graph['library']} components. Include {', '.join(components[:8])}."
        )
        if labels:
            quoted = ", ".join(f'"{label}"' for label in labels)
            chunk["input"]["prompt"] += f" Use interface copy including {quoted}."
        chunk["input"]["constraints"]["required_components"] = components[:12]
        chunk["input"]["constraints"]["required_copy"] = labels
        chunk["input"]["constraints"]["responsive"] = bool(responsive)
        chunk["target"]["text"] = f"<design>{graph_text}</design>"
        metadata = chunk["metadata"]
        metadata["source_ast_sha256"] = sha256_text(
            record["metadata"]["source_ast_sha256"] + "\n" + ",".join(sorted(selected))
        )
        metadata["canonical_graph_sha256"] = sha256_text(graph_text)
        metadata["structural_signature"] = structural_signature(chunk_graph)
        metadata["decomposition"] = "top_level_ast_subtrees"
        formatted, supervised = count_record(chunk, tokenizer)
        if formatted > maximum:
            return None
        metadata["formatted_tokens"] = formatted
        metadata["supervised_tokens"] = supervised
        return chunk

    chunks: list[dict[str, Any]] = []
    selected: set[str] = set(ancestor_path)
    chunk_index = 0
    for branch in branches:
        trial = make(selected | branch, chunk_index)
        if trial is not None:
            selected |= branch
            continue
        if selected:
            completed = make(selected, chunk_index)
            if completed is not None:
                chunks.append(completed)
                chunk_index += 1
            selected = set(ancestor_path)
        single = make(set(ancestor_path) | branch, chunk_index)
        if single is not None:
            selected = set(ancestor_path) | set(branch)
    if selected - ancestor_path:
        completed = make(selected, chunk_index)
        if completed is not None:
            chunks.append(completed)
    return chunks


def balanced_train(records: list[dict[str, Any]], target: int) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, str], deque[dict[str, Any]]] = defaultdict(deque)
    for record in sorted(records, key=lambda item: item["id"]):
        metadata = record["metadata"]
        buckets[(metadata["source"], metadata["page_category"])].append(record)
    selected: list[dict[str, Any]] = []
    supervised = 0
    active = deque(sorted(buckets))
    while active and supervised < target:
        key = active.popleft()
        bucket = buckets[key]
        record = bucket.popleft()
        selected.append(record)
        supervised += int(record["metadata"]["supervised_tokens"])
        if bucket:
            active.append(key)
    return selected if supervised >= target else sorted(records, key=lambda item: item["id"])


def bounded_holdout(records: list[dict[str, Any]], maximum: int) -> list[dict[str, Any]]:
    ordered = sorted(records, key=lambda item: item["id"])
    selected: list[dict[str, Any]] = []
    total = 0
    for record in ordered:
        if total >= maximum:
            break
        count = int(record["metadata"]["supervised_tokens"])
        if selected and total + count > maximum:
            continue
        selected.append(record)
        total += count
    return selected


def code_hash(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted((root / "scripts/dataset").rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--train-supervised-tokens", type=int, default=1_000_000)
    parser.add_argument("--maximum-context", type=int, default=2048)
    args = parser.parse_args()
    tokenizer_path = args.dataset / "tokenizer/tokenizer.json"
    tokenizer = ByteBPETokenizer.load(tokenizer_path)
    if tokenizer.vocab_size != 24_000:
        raise RuntimeError("screening tokenizer must have exactly 24000 tokens")
    context_rejections: list[dict[str, Any]] = []
    recovered_chunks = 0
    splits: dict[str, list[dict[str, Any]]] = {}
    for split in ("train", "validation", "test", "challenge"):
        source_shard = args.dataset / "shards" / f"{split}-000.jsonl"
        if split == "train" and (args.dataset / "shards/train-pool-000.jsonl").exists():
            source_shard = args.dataset / "shards/train-pool-000.jsonl"
        records = read_jsonl(source_shard)
        accepted = []
        for record in records:
            formatted, supervised = count_record(record, tokenizer)
            if formatted > args.maximum_context:
                chunks = _chunk_record(record, tokenizer, args.maximum_context)
                if chunks:
                    accepted.extend(chunks)
                    recovered_chunks += len(chunks)
                    continue
                context_rejections.append(
                    {"id": record["id"], "split": split, "formatted_tokens": formatted}
                )
                continue
            record["metadata"]["formatted_tokens"] = formatted
            record["metadata"]["supervised_tokens"] = supervised
            accepted.append(record)
        splits[split], _ = deduplicate(accepted)
    train_pool = sorted(splits["train"], key=lambda item: item["id"])
    pool_shard = args.dataset / "shards/train-pool-000.jsonl"
    pool_hash = write_jsonl(pool_shard, train_pool)
    corpus_path = args.dataset / "tokenizer/training-corpus.txt"
    corpus_text = "".join(
        UIRecord.from_json(record).canonical_text() + "\n" for record in train_pool
    )
    corpus_path.write_text(corpus_text, encoding="utf-8")
    corpus_hash = sha256_bytes(corpus_path.read_bytes())
    pool_total = sum(int(record["metadata"]["formatted_tokens"]) for record in train_pool)
    pool_supervised = sum(int(record["metadata"]["supervised_tokens"]) for record in train_pool)
    splits["train"] = balanced_train(train_pool, args.train_supervised_tokens)
    splits["validation"] = bounded_holdout(splits["validation"], 150_000)
    splits["test"] = bounded_holdout(splits["test"], 150_000)
    splits["challenge"] = bounded_holdout(splits["challenge"], 100_000)

    token_report: dict[str, Any] = {}
    source_report: dict[str, Any] = {}
    page_report: dict[str, Any] = {}
    component_report: dict[str, Any] = {}
    tokenizer_hash = sha256_bytes(tokenizer_path.read_bytes())
    for split, records in splits.items():
        shard = args.dataset / "shards" / f"{split}-000.jsonl"
        shard_hash = write_jsonl(shard, records)
        total = sum(int(record["metadata"]["formatted_tokens"]) for record in records)
        supervised = sum(int(record["metadata"]["supervised_tokens"]) for record in records)
        token_report[split] = {
            "records": len(records),
            "total_formatted_tokens": total,
            "supervised_target_tokens": supervised,
        }
        source_tokens: Counter[str] = Counter()
        page_tokens: Counter[str] = Counter()
        family_tokens: Counter[str] = Counter()
        for record in records:
            count = int(record["metadata"]["supervised_tokens"])
            source_tokens[record["metadata"]["source"]] += count
            page_tokens[record["metadata"]["page_category"]] += count
            family_tokens[record["metadata"]["family_id"]] += count
        source_report[split] = dict(source_tokens)
        page_report[split] = dict(page_tokens)
        component_report[split] = dict(family_tokens)
        manifest_name = "train-core1m" if split == "train" else split
        manifest = {
            "schema_version": 2,
            "release": "ui-library-graph-v2-provisional-screening-core1m",
            "release_status": "provisional_screening",
            "split": split,
            "shards": [f"../shards/{split}-000.jsonl"],
            "shard_sha256": {f"../shards/{split}-000.jsonl": shard_hash},
            "record_count": len(records),
            "total_formatted_tokens": total,
            "supervised_target_tokens": supervised,
            "record_order_sha256": sha256_bytes(
                "\n".join(record["id"] for record in records).encode()
            ),
            "tokenizer": "../tokenizer/tokenizer.json",
            "tokenizer_sha256": tokenizer_hash,
        }
        write_json(args.dataset / "manifests" / f"{manifest_name}.json", manifest)
        if split == "train":
            manifest["screening_supervised_token_budget"] = args.train_supervised_tokens
            manifest["record_stream_policy"] = "cycle_frozen_order_then_mask_at_exact_budget"
            manifest["minimum_stream_cycles"] = math.ceil(
                args.train_supervised_tokens / max(1, supervised)
            )
            write_json(args.dataset / "manifests" / f"{manifest_name}.json", manifest)
            tokenizer_manifest = {
                **manifest,
                "shards": ["../tokenizer/training-corpus.txt"],
                "shard_sha256": {"../tokenizer/training-corpus.txt": corpus_hash},
                "train_pool_shard": "../shards/train-pool-000.jsonl",
                "train_pool_shard_sha256": pool_hash,
                "record_count": len(train_pool),
                "total_formatted_tokens": pool_total,
                "supervised_target_tokens": pool_supervised,
                "purpose": "tokenizer_training_train_split_only_before_core1m_selection",
            }
            write_json(args.dataset / "manifests/tokenizer-training.json", tokenizer_manifest)
    train_tokens = token_report["train"]["supervised_target_tokens"]
    token_report["train_tokenizer_pool"] = {
        "records": len(train_pool),
        "total_formatted_tokens": pool_total,
        "supervised_target_tokens": pool_supervised,
    }
    status = "provisional_screening" if train_tokens > 0 else "insufficient_direct_examples"
    write_json(args.dataset / "reports/token_distribution.json", token_report)
    write_json(args.dataset / "reports/source_distribution.json", source_report)
    write_json(args.dataset / "reports/page_distribution.json", page_report)
    write_json(args.dataset / "reports/component_distribution.json", component_report)
    write_json(
        args.dataset / "reports/context_lengths.json",
        {
            "maximum": args.maximum_context,
            "rejected_count": len(context_rejections),
            "recovered_chunks": recovered_chunks,
            "rejections": context_rejections,
        },
    )
    root = Path(__file__).parents[2]
    reproducibility_path = args.dataset / "tokenizer/reproducibility_manifest.json"
    reproducibility = json.loads(reproducibility_path.read_text(encoding="utf-8"))
    reproducibility.update(
        {
            "training_record_count": len(train_pool),
            "training_total_token_count": pool_total,
            "training_supervised_token_count": pool_supervised,
            "source_lock_sha256": sha256_bytes((args.dataset / "sources.lock.json").read_bytes()),
            "graph_schema_sha256": sha256_bytes(
                (root / "schemas/design_graph_v2.schema.json").read_bytes()
            ),
            "component_taxonomy_sha256": sha256_bytes(
                (root / "configs/component_taxonomy.yaml").read_bytes()
            ),
            "extractor_code_sha256": code_hash(root),
            "extractor_code_git_sha": subprocess.run(
                ["git", "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip(),
        }
    )
    write_json(reproducibility_path, reproducibility)
    result = {
        "release_status": status,
        "train_target": args.train_supervised_tokens,
        "train_supervised_tokens": train_tokens,
        "unique_train_supervised_tokens": train_tokens,
        "record_stream_policy": "cycle_frozen_order_then_mask_at_exact_budget",
        "minimum_stream_cycles": math.ceil(args.train_supervised_tokens / max(1, train_tokens)),
        "shortfall": 0 if train_tokens > 0 else args.train_supervised_tokens,
        "splits": token_report,
        "context_rejections": len(context_rejections),
        "recovered_chunks": recovered_chunks,
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
