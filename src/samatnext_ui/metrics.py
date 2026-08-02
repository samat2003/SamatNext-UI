"""Registry for UI-design consistency metrics."""

from __future__ import annotations

import json
from collections.abc import Callable

Metric = Callable[[str], float]
METRICS: dict[str, Metric] = {}


def register_metric(name: str) -> Callable[[Metric], Metric]:
    def decorator(metric: Metric) -> Metric:
        if name in METRICS:
            raise ValueError(f"metric already registered: {name}")
        METRICS[name] = metric
        return metric

    return decorator


@register_metric("valid_json_graph")
def valid_json_graph(text: str) -> float:
    marker = "<ui_graph>"
    if marker not in text or "</ui_graph>" not in text:
        return 0.0
    raw = text.split(marker, 1)[1].split("</ui_graph>", 1)[0]
    try:
        graph = json.loads(raw)
    except json.JSONDecodeError:
        return 0.0
    return float(
        isinstance(graph, dict)
        and isinstance(graph.get("nodes"), list)
        and isinstance(graph.get("edges"), list)
    )


@register_metric("balanced_ui_tags")
def balanced_ui_tags(text: str) -> float:
    pairs = (("<ui_prompt>", "</ui_prompt>"), ("<ui_graph>", "</ui_graph>"))
    return float(all(text.count(left) == text.count(right) == 1 for left, right in pairs))


def evaluate_metrics(texts: list[str]) -> dict[str, float]:
    if not texts:
        raise ValueError("metrics require at least one text")
    return {
        name: sum(metric(text) for text in texts) / len(texts) for name, metric in METRICS.items()
    }
