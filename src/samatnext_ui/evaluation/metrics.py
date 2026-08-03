"""Deterministic UI consistency metric registry."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import jsonschema


@dataclass(frozen=True)
class MetricResult:
    value: float
    meaningful: bool = True
    detail: str = ""


@dataclass(frozen=True)
class MetricContext:
    generated: str
    prompt: str = ""
    expected_attributes: dict[str, Any] | None = None


Metric = Callable[[MetricContext], MetricResult]
METRICS: dict[str, Metric] = {}


def register_metric(name: str) -> Callable[[Metric], Metric]:
    def decorator(metric: Metric) -> Metric:
        if name in METRICS:
            raise ValueError(f"metric already registered: {name}")
        METRICS[name] = metric
        return metric

    return decorator


def parse_design(text: str) -> dict[str, Any] | None:
    if "<design>" not in text or "</design>" not in text:
        return None
    raw = text.split("<design>", 1)[1].split("</design>", 1)[0]
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


@lru_cache(maxsize=1)
def _schema() -> dict[str, Any]:
    path = Path(__file__).parents[3] / "schemas" / "design_graph_v1.schema.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError("design graph schema must be an object")
    return value


@register_metric("parse_validity")
def parse_validity(context: MetricContext) -> MetricResult:
    return MetricResult(float(parse_design(context.generated) is not None))


@register_metric("schema_validity")
def schema_validity(context: MetricContext) -> MetricResult:
    graph = parse_design(context.generated)
    if graph is None:
        return MetricResult(0.0)
    try:
        jsonschema.validate(graph, _schema())
    except jsonschema.ValidationError as error:
        return MetricResult(0.0, detail=error.message)
    return MetricResult(1.0)


def _expected(context: MetricContext) -> tuple[dict[str, Any] | None, MetricResult | None]:
    if not context.expected_attributes:
        return None, MetricResult(0.0, False, "requires known target attributes")
    graph = parse_design(context.generated)
    if graph is None or not isinstance(graph.get("attributes"), dict):
        return None, MetricResult(0.0, detail="generated graph has no attributes")
    return graph["attributes"], None


@register_metric("prompt_constraint_satisfaction")
def prompt_constraint_satisfaction(context: MetricContext) -> MetricResult:
    actual, unavailable = _expected(context)
    if unavailable is not None:
        return unavailable
    assert actual is not None and context.expected_attributes is not None
    matches = sum(actual.get(key) == value for key, value in context.expected_attributes.items())
    return MetricResult(matches / len(context.expected_attributes))


def _attribute_metric(key: str) -> Metric:
    def metric(context: MetricContext) -> MetricResult:
        actual, unavailable = _expected(context)
        if unavailable is not None:
            return unavailable
        assert actual is not None and context.expected_attributes is not None
        if key not in context.expected_attributes:
            return MetricResult(0.0, False, f"target does not define {key}")
        return MetricResult(float(actual.get(key) == context.expected_attributes[key]))

    return metric


for _name, _attribute in (
    ("global_theme_consistency", "theme"),
    ("typography_consistency", "typography"),
    ("spacing_consistency", "density"),
    ("animation_preset_consistency", "motion"),
    ("responsive_rule_completeness", "responsive"),
    ("section_order_correctness", "section_order"),
):
    register_metric(_name)(_attribute_metric(_attribute))


@register_metric("repeated_component_consistency")
def repeated_component_consistency(context: MetricContext) -> MetricResult:
    actual, unavailable = _expected(context)
    graph = parse_design(context.generated)
    if unavailable is not None:
        return unavailable
    assert actual is not None and context.expected_attributes is not None and graph is not None
    expected_count = context.expected_attributes.get("component_count")
    if not isinstance(expected_count, int):
        return MetricResult(0.0, False, "target does not define component_count")
    nodes = graph.get("nodes")
    edges = graph.get("edges")
    if not isinstance(nodes, list) or not isinstance(edges, list):
        return MetricResult(0.0)
    component_ids = {
        node.get("id")
        for node in nodes
        if isinstance(node, dict) and node.get("type") == "component"
    }
    targets = {
        edge.get("target")
        for edge in edges
        if isinstance(edge, dict) and edge.get("source") == "root"
    }
    valid = (
        actual.get("component_count") == expected_count
        and len(component_ids) == expected_count
        and targets == component_ids
    )
    return MetricResult(float(valid))


@register_metric("exact_synthetic_attribute_accuracy")
def exact_synthetic_attribute_accuracy(context: MetricContext) -> MetricResult:
    return prompt_constraint_satisfaction(context)


@register_metric("component_selection")
def component_selection(context: MetricContext) -> MetricResult:
    return MetricResult(0.0, False, "requires a real-corpus component catalog")


@register_metric("valid_json_graph")
def valid_json_graph(context: MetricContext) -> MetricResult:
    return parse_validity(context)


@register_metric("balanced_ui_tags")
def balanced_ui_tags(context: MetricContext) -> MetricResult:
    pairs = (("<user>", "</user>"), ("<design>", "</design>"))
    present = [
        (left, right)
        for left, right in pairs
        if left in context.generated or right in context.generated
    ]
    balanced = all(
        context.generated.count(left) == context.generated.count(right)
        for left, right in present
    )
    return MetricResult(float(bool(present) and balanced))


def evaluate_metrics(
    generated: str | list[str],
    *,
    prompt: str = "",
    expected_attributes: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    texts = [generated] if isinstance(generated, str) else generated
    if not texts:
        raise ValueError("at least one generated text is required")
    output: dict[str, dict[str, Any]] = {}
    for name, metric in METRICS.items():
        results = [metric(MetricContext(text, prompt, expected_attributes)) for text in texts]
        meaningful = all(result.meaningful for result in results)
        output[name] = {
            "value": sum(result.value for result in results) / len(results),
            "meaningful": meaningful,
            "detail": next((result.detail for result in results if result.detail), ""),
        }
    return output
