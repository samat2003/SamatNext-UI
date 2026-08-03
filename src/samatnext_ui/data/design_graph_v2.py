"""Frozen production design-graph-v2 validation and canonicalization."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import jsonschema
import yaml

TAXONOMY = frozenset(
    [
        "page",
        "layout",
        "navigation",
        "content",
        "action",
        "form",
        "input",
        "selection",
        "data-display",
        "feedback",
        "overlay",
        "media",
        "chart",
        "table",
        "card",
        "dialog",
        "drawer",
        "menu",
        "tabs",
        "accordion",
        "tooltip",
        "toast",
        "pagination",
        "sidebar",
        "header",
        "footer",
        "hero",
        "section",
        "list",
        "breadcrumb",
        "avatar",
        "badge",
        "progress",
        "separator",
        "calendar",
        "command",
        "popover",
        "sheet",
        "carousel",
    ]
)
FORBIDDEN_PROP_KEYS = re.compile(
    r"^(?:class|className|style|css|sx|dangerouslySetInnerHTML|ref|key|testId|data-testid|id|"
    r"import|require|callback|handler|on[A-Z].*)$"
)
FORBIDDEN_TEXT = re.compile(
    r"(?:=>|\bfunction\b|\bimport\s+|\brequire\s*\(|<script\b|javascript:|\{\s*[A-Za-z_$][^}]*\})",
    re.IGNORECASE,
)


def _schema_path() -> Path:
    return Path(__file__).parents[3] / "schemas" / "design_graph_v2.schema.json"


def canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _walk_props(value: object, path: str = "props") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if FORBIDDEN_PROP_KEYS.match(str(key)):
                raise ValueError(f"forbidden executable or presentation prop at {path}.{key}")
            _walk_props(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _walk_props(child, f"{path}[{index}]")
    elif isinstance(value, str) and FORBIDDEN_TEXT.search(value):
        raise ValueError(f"executable or source-code content at {path}")


def validate_graph(graph: Mapping[str, Any]) -> None:
    schema = json.loads(_schema_path().read_text(encoding="utf-8"))
    try:
        jsonschema.Draft202012Validator(schema).validate(graph)
    except jsonschema.ValidationError as error:
        location = ".".join(str(part) for part in error.absolute_path)
        raise ValueError(
            f"design-graph-v2 schema error at {location or '<root>'}: {error.message}"
        ) from error

    nodes = list(graph["nodes"])
    identifiers = [node["id"] for node in nodes]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("duplicate node ID")
    by_id = {node["id"]: node for node in nodes}
    roots = [node for node in nodes if node["kind"] == "page"]
    if len(roots) != 1:
        raise ValueError("graph must contain exactly one page root")
    root = roots[0]["id"]
    if roots[0]["component"] != "Page":
        raise ValueError("page root component must be Page")
    if any(node["kind"] not in TAXONOMY for node in nodes):
        raise ValueError("unknown canonical component kind")
    for node in nodes:
        _walk_props(node["props"], f"node[{node['id']}].props")

    children: dict[str, list[tuple[int, str]]] = defaultdict(list)
    parent: dict[str, str] = {}
    seen_edges: set[tuple[str, str]] = set()
    for edge in graph["edges"]:
        source, target = edge["source"], edge["target"]
        if source not in by_id or target not in by_id:
            raise ValueError("contains edge has invalid endpoint")
        pair = (source, target)
        if pair in seen_edges:
            raise ValueError("duplicate containment edge")
        seen_edges.add(pair)
        if target in parent:
            raise ValueError("node has multiple containment parents")
        parent[target] = source
        children[source].append((edge["order"], target))
    if root in parent:
        raise ValueError("page root cannot have a containment parent")
    for node_id in identifiers:
        if node_id != root and node_id not in parent:
            raise ValueError("unreachable node without a containment parent")
    for source, ordered in children.items():
        orders = [order for order, _ in ordered]
        if len(orders) != len(set(orders)) or sorted(orders) != list(range(len(orders))):
            raise ValueError(f"sibling order for {source} must be unique and contiguous from zero")

    colors: dict[str, int] = {}

    def visit(node_id: str) -> None:
        if colors.get(node_id) == 1:
            raise ValueError("contains edges must be acyclic")
        if colors.get(node_id) == 2:
            return
        colors[node_id] = 1
        for _, child in sorted(children[node_id]):
            visit(child)
        colors[node_id] = 2

    visit(root)
    if len(colors) != len(nodes):
        raise ValueError("containment hierarchy is disconnected or contains unreachable nodes")
    for interaction in graph["interactions"]:
        if interaction["source"] not in by_id or interaction["target"] not in by_id:
            raise ValueError("interaction has invalid target")
    for rule in graph["responsive"]:
        if rule["target"] not in by_id:
            raise ValueError("responsive rule has invalid target")


def canonicalize_graph(graph: Mapping[str, Any]) -> dict[str, Any]:
    """Validate, deterministically renumber nodes by ordered containment DFS, and sort fields."""
    validate_graph(graph)
    nodes = {node["id"]: node for node in graph["nodes"]}
    root = next(node["id"] for node in graph["nodes"] if node["kind"] == "page")
    children: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for edge in graph["edges"]:
        children[edge["source"]].append((edge["order"], edge["target"]))
    order: list[str] = []
    pending = [root]
    while pending:
        current = pending.pop()
        order.append(current)
        pending.extend(child for _, child in sorted(children[current], reverse=True))
    rename = {old: f"n{index}" for index, old in enumerate(order)}
    canonical_nodes = []
    for old in order:
        node = nodes[old]
        canonical_nodes.append(
            {
                "id": rename[old],
                "kind": node["kind"],
                "component": node["component"],
                "library_component": node["library_component"],
                "library": node["library"],
                "props": json.loads(canonical_json(node["props"])),
            }
        )
    canonical_edges = sorted(
        (
            {
                "type": "contains",
                "source": rename[edge["source"]],
                "target": rename[edge["target"]],
                "order": edge["order"],
            }
            for edge in graph["edges"]
        ),
        key=lambda edge: (int(edge["source"][1:]), edge["order"]),
    )
    interactions = sorted(
        (
            {
                **interaction,
                "source": rename[interaction["source"]],
                "target": rename[interaction["target"]],
            }
            for interaction in graph["interactions"]
        ),
        key=lambda item: (item["source"], item["target"], item["type"], item["event"]),
    )
    responsive = sorted(
        ({**rule, "target": rename[rule["target"]]} for rule in graph["responsive"]),
        key=lambda item: (item["breakpoint"], item["target"], item["change"]),
    )
    result = {
        "schema_version": "design-graph-v2",
        "framework": graph["framework"],
        "library": graph["library"],
        "page": json.loads(canonical_json(graph["page"])),
        "tokens": json.loads(canonical_json(graph["tokens"])),
        "nodes": canonical_nodes,
        "edges": canonical_edges,
        "interactions": interactions,
        "responsive": responsive,
    }
    validate_graph(result)
    return result


def serialize_graph(graph: Mapping[str, Any]) -> str:
    return canonical_json(canonicalize_graph(graph))


def enforce_context_length(
    prompt: str,
    graph: Mapping[str, Any],
    encode: Callable[[str], list[int]],
    *,
    maximum: int = 2048,
) -> int:
    formatted = (
        f"<user>prompt_to_design_graph:{prompt}</user><assistant>"
        f"<design>{serialize_graph(graph)}</design>"
    )
    count = len(encode(formatted))
    if count > maximum:
        raise ValueError(f"formatted record has {count} tokens, exceeding {maximum}")
    return count


class ComponentMappings:
    def __init__(self, config_root: str | Path):
        root = Path(config_root)
        taxonomy = yaml.safe_load((root / "component_taxonomy.yaml").read_text(encoding="utf-8"))
        self.components: dict[str, str] = dict(taxonomy["components"])
        self.libraries: dict[str, dict[str, str]] = {}
        self.prefixes: dict[str, dict[str, str]] = {}
        self.ignored: dict[str, frozenset[str]] = {}
        for path in sorted((root / "library_component_mappings").glob("*.yaml")):
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
            library = str(raw["library"])
            self.libraries[library] = dict(raw["mappings"])
            self.prefixes[library] = dict(raw.get("prefix_mappings", {}))
            self.ignored[library] = frozenset(raw.get("ignored_components", []))
            referenced = set(self.libraries[library].values()) | set(
                self.prefixes[library].values()
            )
            unknown = referenced - self.components.keys()
            if unknown:
                raise ValueError(f"unknown canonical mappings for {library}: {sorted(unknown)}")

    def map(self, library: str, component: str) -> tuple[str, str] | None:
        if component in self.ignored.get(library, frozenset()):
            return None
        try:
            canonical = self.libraries[library].get(component)
            if canonical is None:
                matches = [
                    (prefix, value)
                    for prefix, value in self.prefixes.get(library, {}).items()
                    if component.startswith(prefix)
                ]
                if not matches:
                    raise KeyError(component)
                _, canonical = max(matches, key=lambda item: len(item[0]))
            kind = self.components[canonical]
        except KeyError as error:
            raise ValueError(f"unmapped component {library}:{component}") from error
        return canonical, kind


def containment_paths(graph: Mapping[str, Any]) -> list[str]:
    canonical = canonicalize_graph(graph)
    names = {node["id"]: node["component"] for node in canonical["nodes"]}
    parent = {edge["target"]: edge["source"] for edge in canonical["edges"]}
    result = []
    for node in canonical["nodes"]:
        path, current = [], node["id"]
        while True:
            path.append(names[current])
            if current not in parent:
                break
            current = parent[current]
        result.append("/".join(reversed(path)))
    return result


def structural_signature(graph: Mapping[str, Any]) -> str:
    canonical = canonicalize_graph(graph)
    payload = {
        "paths": containment_paths(canonical),
        "props": [
            {"component": node["component"], "props": node["props"]} for node in canonical["nodes"]
        ],
        "responsive": canonical["responsive"],
        "interactions": [
            {"type": item["type"], "event": item["event"]} for item in canonical["interactions"]
        ],
    }
    return sha256_text(canonical_json(payload))


def component_tokens(graph: Mapping[str, Any]) -> frozenset[str]:
    canonical = canonicalize_graph(graph)
    values = set(containment_paths(canonical))
    values.update(f"r:{item['breakpoint']}:{item['change']}" for item in canonical["responsive"])
    values.update(f"i:{item['type']}:{item['event']}" for item in canonical["interactions"])
    return frozenset(values)


def jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 1.0
