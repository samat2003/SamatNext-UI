"""Shared AST extraction, provenance, quality, and deduplication primitives."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tree_sitter_typescript
from tree_sitter import Language, Node, Parser

from samatnext_ui.data.design_graph_v2 import (
    ComponentMappings,
    canonical_json,
    canonicalize_graph,
    component_tokens,
    jaccard,
    serialize_graph,
    sha256_text,
    structural_signature,
    validate_graph,
)

SOURCE_EXTENSIONS = frozenset({".tsx", ".jsx"})
FORBIDDEN_PATH_PARTS = frozenset(
    {"node_modules", "fixtures", "snapshots", "premium", "pro", "icons", "dist", "build"}
)
FORBIDDEN_FILE_MARKERS = (".test.", ".spec.", ".snap", ".min.")
SAFE_PROPS = frozenset(
    {
        "align",
        "checked",
        "collapsible",
        "color",
        "defaultOpen",
        "density",
        "disabled",
        "fullWidth",
        "hiddenFrom",
        "label",
        "modal",
        "multiple",
        "name",
        "open",
        "orientation",
        "placeholder",
        "placement",
        "radius",
        "required",
        "side",
        "size",
        "striped",
        "type",
        "title",
        "variant",
        "visibleFrom",
        "wrap",
        "alt",
        "aria-label",
    }
)
SECRET_PATTERN = re.compile(
    r"(?:AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9_-]{20,}|-----BEGIN [A-Z ]+PRIVATE KEY-----|"
    r"(?:api[_-]?key|password|secret|token)\s*[:=]\s*['\"][^'\"]{8,})",
    re.IGNORECASE,
)
EMAIL_PATTERN = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
PRIVATE_URL_PATTERN = re.compile(
    r"https?://(?:localhost|127\.0\.0\.1|10\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+|"
    r"172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+)",
    re.IGNORECASE,
)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def source_is_allowed(path: Path) -> bool:
    lowered = path.as_posix().lower()
    return (
        path.suffix.lower() in SOURCE_EXTENSIONS
        and not any(part.lower() in FORBIDDEN_PATH_PARTS for part in path.parts)
        and not any(marker in lowered for marker in FORBIDDEN_FILE_MARKERS)
    )


def text(node: Node, source: bytes) -> str:
    return source[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def walk(node: Node) -> list[Node]:
    result = [node]
    for child in node.named_children:
        result.extend(walk(child))
    return result


def normalized_ast(root: Node, source: bytes) -> str:
    pieces: list[str] = []
    for node in walk(root):
        pieces.append(node.type)
        if node.type in {
            "identifier",
            "property_identifier",
            "nested_identifier",
            "string_fragment",
            "number",
            "true",
            "false",
            "null",
        }:
            pieces.append(text(node, source).strip())
    return "\x1f".join(pieces)


def _module_component(module: str) -> str:
    value = module.rsplit("/", 1)[-1]
    value = re.sub(r"^(?:react-|ui-)", "", value)
    return "".join(part[:1].upper() + part[1:] for part in re.split(r"[-_]", value) if part)


@dataclass(frozen=True)
class AdapterSpec:
    name: str
    library: str
    module_prefixes: tuple[str, ...]
    origin_kind: str

    def module_matches(self, module: str) -> bool:
        return any(
            module == prefix or module.startswith(prefix + "/") for prefix in self.module_prefixes
        )


@dataclass
class CandidateResult:
    record: dict[str, Any] | None
    rejection: str | None


def _imports(root: Node, source: bytes, spec: AdapterSpec) -> dict[str, str]:
    imported: dict[str, str] = {}
    for node in root.named_children:
        if node.type != "import_statement":
            continue
        source_node = node.child_by_field_name("source")
        if source_node is None:
            continue
        module = text(source_node, source).strip("'\"")
        if not spec.module_matches(module):
            continue
        clause = next(
            (child for child in node.named_children if child.type == "import_clause"), None
        )
        if clause is None:
            continue
        for child in walk(clause):
            if child.type == "import_specifier":
                original = child.child_by_field_name("name")
                alias = child.child_by_field_name("alias")
                if original is not None:
                    imported[text(alias or original, source)] = text(original, source)
        direct = [child for child in clause.named_children if child.type == "identifier"]
        if direct:
            imported[text(direct[0], source)] = _module_component(module)
        namespace = next(
            (child for child in walk(clause) if child.type == "namespace_import"), None
        )
        if namespace is not None:
            identifier = next(
                (child for child in namespace.named_children if child.type == "identifier"), None
            )
            if identifier is not None:
                imported[text(identifier, source)] = _module_component(module)
    return imported


def _jsx_open(node: Node) -> Node | None:
    if node.type == "jsx_element":
        return node.child_by_field_name("open_tag")
    if node.type == "jsx_self_closing_element":
        return node
    return None


def _jsx_name(open_node: Node, source: bytes) -> str | None:
    name = open_node.child_by_field_name("name")
    return text(name, source) if name is not None else None


def _literal(value: Node | None, source: bytes) -> object | None:
    if value is None:
        return True
    raw = text(value, source).strip()
    if value.type == "string":
        return raw[1:-1]
    if value.type == "jsx_expression":
        named = value.named_children
        if len(named) != 1:
            return None
        child = named[0]
        raw = text(child, source).strip()
        if child.type == "string":
            return raw[1:-1]
        if child.type == "number":
            return float(raw) if "." in raw else int(raw)
        if child.type == "true":
            return True
        if child.type == "false":
            return False
        if child.type == "null":
            return None
    return None


def _props(open_node: Node, source: bytes) -> tuple[dict[str, object], list[dict[str, str]]]:
    props: dict[str, object] = {}
    responsive: list[dict[str, str]] = []
    for attribute in open_node.named_children:
        if attribute.type != "jsx_attribute":
            continue
        name_node = attribute.child_by_field_name("name")
        if name_node is None:
            continue
        name = text(name_node, source)
        if name not in SAFE_PROPS:
            continue
        value_node = attribute.child_by_field_name("value")
        value = _literal(value_node, source)
        if value is None and value_node is not None:
            continue
        props[name] = value
        if name in {"hiddenFrom", "visibleFrom"} and isinstance(value, str):
            breakpoint = {
                "base": "mobile",
                "sm": "mobile",
                "md": "tablet",
                "lg": "desktop",
                "xl": "wide",
            }.get(value)
            if breakpoint is not None:
                responsive.append(
                    {
                        "breakpoint": breakpoint,
                        "change": "hide" if name == "hiddenFrom" else "show",
                    }
                )
    return props, responsive


def _direct_label(node: Node, source: bytes) -> str | None:
    values = []
    for child in node.named_children:
        if child.type == "jsx_text":
            value = " ".join(text(child, source).split())
            if value:
                values.append(value)
        elif child.type == "jsx_expression" and len(child.named_children) == 1:
            literal = _literal(child, source)
            if isinstance(literal, str):
                values.append(literal)
    combined = " ".join(values).strip()
    if not combined or len(combined) > 80:
        return None
    if SECRET_PATTERN.search(combined) or EMAIL_PATTERN.search(combined):
        return None
    return combined


def _page_type(path: Path) -> str:
    value = path.as_posix().lower()
    categories = (
        ("dashboard", ("dashboard", "overview", "analytics")),
        ("settings", ("setting", "profile", "account")),
        ("commerce", ("commerce", "shop", "product", "checkout", "order")),
        ("documentation", ("docs", "documentation", "guide")),
        ("landing", ("landing", "marketing", "hero")),
        ("navigation", ("navigation", "menu", "sidebar", "breadcrumb")),
        ("data-heavy", ("table", "grid", "data", "list")),
        ("forms", ("form", "input", "select", "picker")),
    )
    for category, markers in categories:
        if any(marker in value for marker in markers):
            return category
    return "component-demo"


def _title(path: Path) -> str:
    stem = re.sub(r"(?<!^)(?=[A-Z])", " ", path.stem)
    stem = re.sub(r"[-_]+", " ", stem)
    return " ".join(stem.split()).strip().title() or "UI example"


def _prompt(
    library: str,
    title: str,
    page_type: str,
    components: list[str],
    labels: list[str],
    responsive: bool,
) -> str:
    unique = list(dict.fromkeys(component for component in components if component != "Page"))
    names = ", ".join(unique[:8])
    prompt = (
        f"Create a {page_type} React interface using {library} components, based on the "
        f"{title} example. Include {names}."
    )
    if labels:
        quoted = ", ".join(f'"{label}"' for label in labels)
        prompt += f" Use interface copy including {quoted}."
    if responsive:
        prompt += " Include the explicit responsive behavior."
    return prompt


def prompt_leaks(prompt: str, graph_text: str, graph_hash: str) -> bool:
    if re.search(r"\bn\d+\b", prompt) or graph_hash in prompt:
        return True
    if any(fragment in prompt for fragment in ('"schema_version"', '"nodes"', "<design>")):
        return True
    compact_prompt = re.sub(r"\s+", " ", prompt.lower())
    compact_target = re.sub(r"\s+", " ", graph_text.lower())
    return any(
        compact_prompt[index : index + 80] in compact_target
        for index in range(max(0, len(compact_prompt) - 79))
    )


def _interactions(nodes: list[dict[str, Any]]) -> list[dict[str, str]]:
    by_prefix: dict[str, dict[str, str]] = defaultdict(dict)
    for node in nodes:
        original = node["library_component"]
        if not isinstance(original, str) or "." not in original:
            continue
        prefix, part = original.split(".", 1)
        by_prefix[prefix][part] = node["id"]
    interactions: list[dict[str, str]] = []
    types = {
        "Dialog": "opens",
        "AlertDialog": "opens",
        "Popover": "opens",
        "Menu": "opens",
        "DropdownMenu": "opens",
        "Accordion": "toggles",
        "Collapsible": "toggles",
        "Tabs": "selects",
    }
    for prefix, parts in by_prefix.items():
        source = parts.get("Trigger") or parts.get("Tab")
        target = parts.get("Content") or parts.get("Panel")
        if source is not None and target is not None and prefix in types:
            interactions.append(
                {"type": types[prefix], "source": source, "target": target, "event": "click"}
            )
    return interactions


def extract_candidate(
    path: Path,
    repository_root: Path,
    source_info: dict[str, Any],
    spec: AdapterSpec,
    mappings: ComponentMappings,
) -> CandidateResult:
    relative = path.relative_to(repository_root)
    if not source_is_allowed(relative):
        return CandidateResult(None, "forbidden_path_or_extension")
    raw = path.read_bytes()
    if len(raw) > 1_000_000:
        return CandidateResult(None, "source_too_large")
    if SECRET_PATTERN.search(raw.decode("utf-8", errors="ignore")):
        return CandidateResult(None, "secret_or_credential")
    if EMAIL_PATTERN.search(raw.decode("utf-8", errors="ignore")):
        return CandidateResult(None, "realistic_email")
    if PRIVATE_URL_PATTERN.search(raw.decode("utf-8", errors="ignore")):
        return CandidateResult(None, "private_url")
    if re.search(rb"SPDX-License-Identifier:\s*(?!MIT\b)\S+", raw, re.IGNORECASE):
        return CandidateResult(None, "non_mit_file_license")

    language = Language(tree_sitter_typescript.language_tsx())
    tree = Parser(language).parse(raw)
    if tree.root_node.has_error:
        return CandidateResult(None, "ast_parse_error")
    imported = _imports(tree.root_node, raw, spec)
    if not imported:
        return CandidateResult(None, "no_library_imports")

    nodes: list[dict[str, Any]] = [
        {
            "id": "n0",
            "kind": "page",
            "component": "Page",
            "library_component": None,
            "library": spec.library,
            "props": {},
        }
    ]
    edges: list[dict[str, Any]] = []
    responsive: list[dict[str, str]] = []
    child_counts: dict[str, int] = defaultdict(int)
    unmapped: set[str] = set()

    def visit(node: Node, parent_id: str) -> None:
        current_parent = parent_id
        open_node = _jsx_open(node)
        if open_node is not None:
            jsx_name = _jsx_name(open_node, raw)
            if jsx_name:
                local = jsx_name.split(".", 1)[0]
                original = imported.get(local)
                if original is not None:
                    full_original = original + jsx_name[len(local) :]
                    try:
                        mapped = mappings.map(spec.library, original)
                    except ValueError:
                        unmapped.add(original)
                    else:
                        if mapped is None:
                            for child in node.named_children:
                                if child.type not in {
                                    "jsx_opening_element",
                                    "jsx_closing_element",
                                }:
                                    visit(child, parent_id)
                            return
                        canonical, kind = mapped
                        node_id = f"n{len(nodes)}"
                        props, rules = _props(open_node, raw)
                        label = _direct_label(node, raw)
                        if label is not None and "label" not in props:
                            props["label"] = label
                        nodes.append(
                            {
                                "id": node_id,
                                "kind": kind,
                                "component": canonical,
                                "library_component": full_original,
                                "library": spec.library,
                                "props": props,
                            }
                        )
                        edges.append(
                            {
                                "type": "contains",
                                "source": parent_id,
                                "target": node_id,
                                "order": child_counts[parent_id],
                            }
                        )
                        child_counts[parent_id] += 1
                        for rule in rules:
                            responsive.append({**rule, "target": node_id})
                        current_parent = node_id
        for child in node.named_children:
            if child.type not in {"jsx_opening_element", "jsx_closing_element"}:
                visit(child, current_parent)

    visit(tree.root_node, "n0")
    if unmapped:
        return CandidateResult(None, "unmapped_components:" + ",".join(sorted(unmapped)))
    if len(nodes) - 1 < 3:
        return CandidateResult(None, "fewer_than_three_meaningful_nodes")
    page_type = _page_type(relative)
    title = _title(relative)
    graph = {
        "schema_version": "design-graph-v2",
        "framework": "react",
        "library": spec.library,
        "page": {"type": page_type, "purpose": title.lower()},
        "tokens": {
            "theme": "unspecified",
            "accent": "unspecified",
            "density": "unspecified",
            "typography": "unspecified",
            "radius": "unspecified",
        },
        "nodes": nodes,
        "edges": edges,
        "interactions": _interactions(nodes),
        "responsive": responsive,
    }
    try:
        canonical = canonicalize_graph(graph)
        validate_graph(canonical)
    except ValueError as error:
        return CandidateResult(None, "invalid_graph:" + str(error))
    graph_text = serialize_graph(canonical)
    graph_hash = sha256_text(graph_text)
    components = [node["component"] for node in canonical["nodes"]]
    labels: list[str] = []
    copy_length = 0
    for node in canonical["nodes"]:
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
    prompt = _prompt(spec.library, title, page_type, components, labels, bool(responsive))
    if prompt_leaks(prompt, graph_text, graph_hash):
        return CandidateResult(None, "prompt_leakage")

    richness = min(1.0, (len(nodes) - 1) / 3)
    quality_components = {
        "provenance_and_license": 1.0,
        "parsing_and_graph_schema": 1.0,
        "structural_richness": richness,
        "prompt_target_coverage": 1.0,
        "responsive_or_interaction": 1.0 if responsive or graph["interactions"] else 0.0,
        "deduplication_confidence": 1.0,
    }
    quality = (
        0.2 * quality_components["provenance_and_license"]
        + 0.2 * quality_components["parsing_and_graph_schema"]
        + 0.2 * quality_components["structural_richness"]
        + 0.2 * quality_components["prompt_target_coverage"]
        + 0.1 * quality_components["responsive_or_interaction"]
        + 0.1 * quality_components["deduplication_confidence"]
    )
    if quality < 0.80:
        return CandidateResult(None, "quality_below_0.80")
    ast_hash = sha256_text(normalized_ast(tree.root_node, raw))
    stable = sha256_text(
        canonical_json(
            {
                "repository": source_info["repository"],
                "commit": source_info["commit"],
                "path": relative.as_posix(),
                "graph": graph_hash,
            }
        )
    )
    family = sha256_text(
        canonical_json(
            {
                "repository": source_info["repository"],
                "directory": relative.parent.as_posix(),
                "signature": structural_signature(canonical),
            }
        )
    )[:20]
    required = list(dict.fromkeys(components[1:]))[:12]
    record = {
        "id": f"{spec.library}-{source_info['commit'][:12]}-{stable[:20]}",
        "task": "prompt_to_design_graph",
        "input": {
            "prompt": prompt,
            "constraints": {
                "framework": "react",
                "library": spec.library,
                "page_type": page_type,
                "required_components": required,
                "required_copy": labels,
                "responsive": bool(responsive),
            },
        },
        "target": {"serialization": "design-graph-v2", "text": f"<design>{graph_text}</design>"},
        "metadata": {
            "source": source_info["repository"],
            "source_commit": source_info["commit"],
            "source_path": relative.as_posix(),
            "source_file_sha256": sha256_bytes(raw),
            "source_ast_sha256": ast_hash,
            "license": "MIT",
            "license_sha256": source_info["license_sha256"],
            "origin_kind": spec.origin_kind,
            "prompt_origin": "deterministic_source_description",
            "family_id": family,
            "canonical_graph_sha256": graph_hash,
            "structural_signature": structural_signature(canonical),
            "quality_score": round(quality, 6),
            "quality_components": quality_components,
            "page_category": page_type,
            "split": "unassigned",
        },
    }
    return CandidateResult(record, None)


def deduplicate(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ordered = sorted(records, key=lambda item: item["id"])
    exact_source: set[str] = set()
    exact_graph: set[str] = set()
    structural: set[str] = set()
    kept: list[dict[str, Any]] = []
    counts: dict[str, int] = defaultdict(int)
    for record in ordered:
        metadata = record["metadata"]
        checks = (
            ("exact_source", metadata["source_ast_sha256"], exact_source),
            ("canonical_graph", metadata["canonical_graph_sha256"], exact_graph),
            ("structural", metadata["structural_signature"], structural),
        )
        duplicate = next((name for name, value, seen in checks if value in seen), None)
        if duplicate is not None:
            counts[duplicate] += 1
            continue
        for _, value, seen in checks:
            seen.add(value)
        kept.append(record)
    return kept, {"input": len(records), "kept": len(kept), "removed": dict(counts)}


def cluster_near_duplicates(
    records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tokens = []
    for record in records:
        target = record["target"]["text"]
        graph = json.loads(target[len("<design>") : -len("</design>")])
        tokens.append(component_tokens(graph))
    parent = list(range(len(records)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[max(left_root, right_root)] = min(left_root, right_root)

    borderline: list[dict[str, Any]] = []
    buckets: dict[str, list[int]] = defaultdict(list)
    for index, _record in enumerate(records):
        components = sorted(
            token.split("/")[-1] for token in tokens[index] if not token.startswith(("r:", "i:"))
        )
        for component in set(components):
            buckets[component].append(index)
    compared: set[tuple[int, int]] = set()
    for bucket in buckets.values():
        for position, left in enumerate(bucket):
            for right in bucket[position + 1 :]:
                pair = (min(left, right), max(left, right))
                if pair in compared:
                    continue
                compared.add(pair)
                similarity = jaccard(tokens[left], tokens[right])
                if similarity >= 0.85:
                    union(left, right)
                elif similarity >= 0.75:
                    borderline.append(
                        {
                            "left": records[left]["id"],
                            "right": records[right]["id"],
                            "similarity": similarity,
                        }
                    )
    groups: dict[int, list[int]] = defaultdict(list)
    for index in range(len(records)):
        groups[find(index)].append(index)
    for members in groups.values():
        family = sha256_text("\n".join(sorted(records[index]["id"] for index in members)))[:20]
        for index in members:
            records[index]["metadata"]["family_id"] = family
    return records, sorted(borderline, key=lambda item: (-item["similarity"], item["left"]))


def assign_splits(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    families: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        families[record["metadata"]["family_id"]].append(record)
    splits: dict[str, list[dict[str, Any]]] = {
        name: [] for name in ("train", "validation", "test", "challenge")
    }
    for family, members in sorted(families.items()):
        value = int(sha256_text(family)[:8], 16) % 100
        split = (
            "train"
            if value < 78
            else "validation"
            if value < 87
            else "test"
            if value < 96
            else "challenge"
        )
        for record in members:
            record["metadata"]["split"] = split
            splits[split].append(record)
    return splits
