from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from samatnext_ui.data.design_graph_v2 import (
    ComponentMappings,
    canonicalize_graph,
    enforce_context_length,
    serialize_graph,
    validate_graph,
)
from samatnext_ui.data.schema import UIRecord


def graph() -> dict[str, object]:
    return {
        "schema_version": "design-graph-v2",
        "framework": "react",
        "library": "mui",
        "page": {"type": "settings", "purpose": "account settings"},
        "tokens": {
            "theme": "dark",
            "accent": "blue",
            "density": "compact",
            "typography": "sans",
            "radius": "medium",
        },
        "nodes": [
            {
                "id": "n7",
                "kind": "page",
                "component": "Page",
                "library_component": None,
                "library": "mui",
                "props": {},
            },
            {
                "id": "n3",
                "kind": "tabs",
                "component": "Tabs",
                "library_component": "Tabs",
                "library": "mui",
                "props": {"orientation": "horizontal"},
            },
            {
                "id": "n9",
                "kind": "form",
                "component": "Form",
                "library_component": "FormControl",
                "library": "mui",
                "props": {},
            },
        ],
        "edges": [
            {"type": "contains", "source": "n7", "target": "n3", "order": 0},
            {"type": "contains", "source": "n3", "target": "n9", "order": 0},
        ],
        "interactions": [{"type": "selects", "source": "n3", "target": "n9", "event": "click"}],
        "responsive": [{"breakpoint": "mobile", "target": "n3", "change": "scroll"}],
    }


def test_v2_schema_semantics_and_canonicalization() -> None:
    value = graph()
    validate_graph(value)
    canonical = canonicalize_graph(value)
    assert [node["id"] for node in canonical["nodes"]] == ["n0", "n1", "n2"]
    assert serialize_graph(value) == serialize_graph(canonical)
    assert serialize_graph(value) == serialize_graph(deepcopy(value))


@pytest.mark.parametrize(
    "mutation", ["cycle", "duplicate", "endpoint", "responsive", "interaction"]
)
def test_invalid_graphs_are_rejected(mutation: str) -> None:
    value = graph()
    if mutation == "cycle":
        value["edges"].append({"type": "contains", "source": "n9", "target": "n7", "order": 0})  # type: ignore[union-attr]
    elif mutation == "duplicate":
        value["nodes"].append(deepcopy(value["nodes"][1]))  # type: ignore[index,union-attr]
    elif mutation == "endpoint":
        value["edges"][1]["target"] = "n404"  # type: ignore[index]
    elif mutation == "responsive":
        value["responsive"][0]["target"] = "n404"  # type: ignore[index]
    else:
        value["interactions"][0]["source"] = "n404"  # type: ignore[index]
    with pytest.raises(ValueError):
        validate_graph(value)


def test_component_mapping_is_explicit_and_library_neutral() -> None:
    mappings = ComponentMappings(Path(__file__).parents[1] / "configs")
    assert mappings.map("mui", "Stack") == ("Stack", "layout")
    assert mappings.map("mantine", "Stack") == ("Stack", "layout")
    with pytest.raises(ValueError, match="unmapped"):
        mappings.map("mui", "MadeUpWidget")


def test_context_length_enforcement() -> None:
    def encode(value: str) -> list[int]:
        return list(value.encode())

    assert enforce_context_length("settings", graph(), encode, maximum=4096) > 0
    with pytest.raises(ValueError, match="exceeding"):
        enforce_context_length("settings", graph(), encode, maximum=10)


def test_v2_record_rejects_v1_shape_and_requires_canonical_text() -> None:
    base = {
        "id": "record",
        "task": "prompt_to_design_graph",
        "input": {"prompt": "Build settings", "constraints": {}},
        "target": {"serialization": "design-graph-v2", "text": "<design>{}</design>"},
        "metadata": {
            "source": "mui/material-ui",
            "license": "MIT",
            "quality_score": 0.9,
            "split": "train",
        },
    }
    with pytest.raises(ValueError, match="schema"):
        UIRecord.from_json(base)
    base["target"]["text"] = f"<design>{serialize_graph(graph())}</design>"
    assert UIRecord.from_json(base).target["serialization"] == "design-graph-v2"


def test_v1_synthetic_smoke_remains_accepted() -> None:
    record = {
        "id": "smoke",
        "task": "prompt_to_design_graph",
        "input": {"prompt": "smoke", "constraints": {}},
        "target": {"serialization": "design-graph-v1", "text": "<design>{}</design>"},
        "metadata": {
            "source": "synthetic-smoke-only",
            "license": "MIT",
            "quality_score": 1.0,
            "split": "train",
        },
    }
    assert UIRecord.from_json(record).target["serialization"] == "design-graph-v1"
