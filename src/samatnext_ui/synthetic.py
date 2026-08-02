"""Deterministic synthetic UI grammar for tests and smoke runs only."""

from __future__ import annotations

import json
import random


def synthetic_ui_texts(count: int, *, seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    components = ("button", "card", "input", "nav", "modal")
    colors = ("blue", "slate", "amber", "green")
    texts: list[str] = []
    for index in range(count):
        child = rng.choice(components)
        color = rng.choice(colors)
        graph = {
            "edges": [{"source": "root", "target": f"node-{index}", "relation": "contains"}],
            "nodes": [
                {"id": "root", "type": "screen"},
                {"id": f"node-{index}", "type": child, "color": color},
            ],
        }
        encoded = json.dumps(graph, sort_keys=True, separators=(",", ":"))
        texts.append(
            f"<ui_prompt>Build a {color} {child}</ui_prompt><ui_graph>{encoded}</ui_graph>"
        )
    return texts
