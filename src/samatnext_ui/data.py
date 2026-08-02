"""Production UI graph validation and deterministic causal packing."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from samatnext_ui.tokenizer import ByteBPETokenizer


@dataclass(frozen=True)
class UIRecord:
    record_id: str
    prompt: str
    design: dict[str, Any]

    @classmethod
    def from_json(cls, value: dict[str, Any]) -> UIRecord:
        record_id, prompt, design = value.get("id"), value.get("prompt"), value.get("design")
        if not isinstance(record_id, str) or not record_id:
            raise ValueError("record id must be a non-empty string")
        if not isinstance(prompt, str):
            raise ValueError("record prompt must be a string")
        if not isinstance(design, dict):
            raise ValueError("record design must be an object")
        nodes, edges = design.get("nodes"), design.get("edges")
        if not isinstance(nodes, list) or not all(isinstance(node, dict) for node in nodes):
            raise ValueError("design.nodes must be a list of objects")
        if not isinstance(edges, list) or not all(isinstance(edge, dict) for edge in edges):
            raise ValueError("design.edges must be a list of objects")
        node_ids = {node.get("id") for node in nodes if isinstance(node.get("id"), str)}
        if len(node_ids) != len(nodes):
            raise ValueError("each node needs a unique string id")
        if not all(isinstance(node.get("type"), str) and node["type"] for node in nodes):
            raise ValueError("each node needs a non-empty string type")
        for edge in edges:
            if edge.get("source") not in node_ids or edge.get("target") not in node_ids:
                raise ValueError("edge endpoints must reference nodes")
        return cls(record_id, prompt, design)

    def canonical_text(self) -> str:
        graph = json.dumps(self.design, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return f"<ui_prompt>{self.prompt}</ui_prompt><ui_graph>{graph}</ui_graph>"


def read_manifest(path: str | Path) -> tuple[list[UIRecord], dict[str, Any]]:
    manifest_path = Path(path)
    with manifest_path.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("shards"), list):
        raise ValueError("manifest must contain a shards list")
    records: list[UIRecord] = []
    for shard_name in manifest["shards"]:
        if not isinstance(shard_name, str):
            raise ValueError("manifest shard paths must be strings")
        shard_path = manifest_path.parent / shard_name
        with shard_path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                try:
                    raw = json.loads(line)
                    if not isinstance(raw, dict):
                        raise ValueError("record must be an object")
                    records.append(UIRecord.from_json(raw))
                except (json.JSONDecodeError, ValueError) as error:
                    raise ValueError(f"invalid {shard_path}:{line_number}: {error}") from error
    return records, manifest


@dataclass(frozen=True)
class PackedBatch:
    input_ids: Tensor
    labels: Tensor
    attention_mask: Tensor


def pack_causal_sequences(
    sequences: list[list[int]],
    *,
    sequence_length: int,
    bos_id: int,
    eos_id: int,
    pad_id: int,
) -> PackedBatch:
    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    stream = [token for sequence in sequences for token in (bos_id, *sequence, eos_id)]
    rows: list[list[int]] = []
    labels: list[list[int]] = []
    masks: list[list[bool]] = []
    stride = sequence_length
    for start in range(0, len(stream), stride):
        window = stream[start : start + sequence_length + 1]
        if len(window) < 2:
            continue
        valid = len(window) - 1
        inputs = window[:-1] + [pad_id] * (sequence_length - valid)
        targets = window[1:] + [-100] * (sequence_length - valid)
        rows.append(inputs)
        labels.append(targets)
        masks.append([True] * valid + [False] * (sequence_length - valid))
    if not rows:
        raise ValueError("at least one sequence with a predictable token is required")
    return PackedBatch(torch.tensor(rows), torch.tensor(labels), torch.tensor(masks))


def tokenize_records(records: list[UIRecord], tokenizer: ByteBPETokenizer) -> list[list[int]]:
    return [tokenizer.encode(record.canonical_text()) for record in records]
