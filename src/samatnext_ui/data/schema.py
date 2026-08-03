"""Normalized production UI research record schema."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from samatnext_ui.data.design_graph_v2 import canonical_json, serialize_graph

TASKS = frozenset(
    {
        "prompt_to_design_graph",
        "graph_completion",
        "graph_infilling",
        "graph_repair",
        "instruction_to_graph_edit",
        "responsive_transformation",
        "animation_plan",
        "component_selection",
    }
)


def _mapping(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return value


@dataclass(frozen=True)
class UIRecord:
    record_id: str
    task: str
    input: dict[str, Any]
    target: dict[str, Any]
    metadata: dict[str, Any]

    @classmethod
    def from_json(cls, value: dict[str, Any]) -> UIRecord:
        if "task" not in value and "prompt" in value and "design" in value:
            design = value.get("design")
            if not isinstance(design, dict):
                raise ValueError("legacy design must be an object")
            value = {
                "id": value.get("id"),
                "task": "prompt_to_design_graph",
                "input": {"prompt": value.get("prompt"), "constraints": {}},
                "target": {
                    "serialization": "design-graph-v1",
                    "text": (
                        "<design>"
                        + json.dumps(design, sort_keys=True, separators=(",", ":"))
                        + "</design>"
                    ),
                },
                "metadata": {
                    "source": "legacy",
                    "license": "unspecified",
                    "quality_score": 0.0,
                    "split": "unspecified",
                },
            }
        record_id, task = value.get("id"), value.get("task")
        if not isinstance(record_id, str) or not record_id:
            raise ValueError("id must be a non-empty string")
        if task not in TASKS:
            raise ValueError(f"unsupported task: {task}")
        input_value = _mapping(value.get("input"), "input")
        target = _mapping(value.get("target"), "target")
        metadata = _mapping(value.get("metadata"), "metadata")
        if not isinstance(input_value.get("prompt"), str):
            raise ValueError("input.prompt must be a string")
        _mapping(input_value.get("constraints", {}), "input.constraints")
        serialization = target.get("serialization")
        if serialization not in ("design-graph-v1", "design-graph-v2"):
            raise ValueError("target.serialization must be design-graph-v1 or design-graph-v2")
        if not isinstance(target.get("text"), str):
            raise ValueError("target.text must be a string")
        if serialization == "design-graph-v2":
            text = target["text"]
            if not text.startswith("<design>") or not text.endswith("</design>"):
                raise ValueError("design-graph-v2 target must be wrapped in <design> tags")
            try:
                graph = json.loads(text[len("<design>") : -len("</design>")])
            except json.JSONDecodeError as error:
                raise ValueError("design-graph-v2 target must contain JSON") from error
            if not isinstance(graph, dict):
                raise ValueError("design-graph-v2 target must contain an object")
            canonical = serialize_graph(graph)
            if canonical_json(graph) != canonical:
                raise ValueError("design-graph-v2 target is not canonically serialized")
        score = metadata.get("quality_score")
        if score is not None and (not isinstance(score, (int, float)) or not 0 <= score <= 1):
            raise ValueError("metadata.quality_score must be in [0,1]")
        for field in ("source", "license", "split"):
            if not isinstance(metadata.get(field), str) or not metadata[field]:
                raise ValueError(f"metadata.{field} must be a non-empty string")
        return cls(record_id, str(task), input_value, target, metadata)

    def source_text(self) -> str:
        payload = json.dumps(self.input, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return f"<user>{self.task}:{payload}</user><assistant>"

    def target_text(self) -> str:
        return str(self.target["text"])

    def canonical_text(self) -> str:
        return self.source_text() + self.target_text()


def read_records(path: str | Path) -> list[UIRecord]:
    source = Path(path)
    if source.suffix == ".parquet":
        try:
            import pyarrow.parquet as parquet
        except ImportError as error:
            raise RuntimeError("Parquet support requires pyarrow") from error
        rows = parquet.read_table(source).to_pylist()
        return [UIRecord.from_json(row) for row in rows]
    records: list[UIRecord] = []
    with source.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            try:
                raw = json.loads(line)
                if not isinstance(raw, dict):
                    raise ValueError("record must be an object")
                records.append(UIRecord.from_json(raw))
            except (json.JSONDecodeError, ValueError) as error:
                raise ValueError(f"invalid {source}:{number}: {error}") from error
    return records


def read_manifest(path: str | Path) -> tuple[list[UIRecord], dict[str, Any]]:
    manifest_path = Path(path)
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("shards"), list):
        raise ValueError("manifest must be an object containing an ordered shards list")
    records: list[UIRecord] = []
    for shard in raw["shards"]:
        if not isinstance(shard, str):
            raise ValueError("manifest shard paths must be strings")
        records.extend(read_records(manifest_path.parent / shard))
    return records, raw
