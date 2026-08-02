"""Deterministic UI consistency metric registry."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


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


@register_metric("parse_validity")
def parse_validity(context: MetricContext) -> MetricResult:
    return MetricResult(float(parse_design(context.generated) is not None))


@register_metric("schema_validity")
def schema_validity(context: MetricContext) -> MetricResult:
    graph = parse_design(context.generated)
    valid = (
        graph is not None
        and isinstance(graph.get("nodes"), list)
        and isinstance(graph.get("edges"), list)
    )
    return MetricResult(float(valid))


@register_metric("prompt_constraint_satisfaction")
def prompt_constraint_satisfaction(context: MetricContext) -> MetricResult:
    graph = parse_design(context.generated)
    expected = context.expected_attributes or {}
    if graph is None or not expected:
        return MetricResult(0.0, False, "requires expected prompt attributes")
    actual = graph.get("attributes", {})
    matches = sum(actual.get(key) == value for key, value in expected.items())
    return MetricResult(matches / len(expected))


def _attribute_metric(key: str) -> Metric:
    def metric(context: MetricContext) -> MetricResult:
        graph = parse_design(context.generated)
        if graph is None:
            return MetricResult(0.0)
        attributes = graph.get("attributes", {})
        return MetricResult(float(isinstance(attributes, dict) and key in attributes))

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
    graph = parse_design(context.generated)
    if graph is None or not isinstance(graph.get("nodes"), list):
        return MetricResult(0.0)
    nodes = graph["nodes"]
    ids = [node.get("id") for node in nodes if isinstance(node, dict)]
    return MetricResult(float(len(ids) == len(set(ids))))


@register_metric("exact_synthetic_attribute_accuracy")
def exact_synthetic_attribute_accuracy(context: MetricContext) -> MetricResult:
    result = prompt_constraint_satisfaction(context)
    return MetricResult(float(result.meaningful and result.value == 1.0), result.meaningful)


@register_metric("component_selection")
def component_selection(context: MetricContext) -> MetricResult:
    return MetricResult(0.0, False, "placeholder: requires real-corpus component catalog")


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
    return MetricResult(
        float(
            bool(present)
            and all(
                context.generated.count(left) == context.generated.count(right)
                for left, right in present
            )
        )
    )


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
