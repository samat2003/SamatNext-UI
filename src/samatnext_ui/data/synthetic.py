"""Deterministic smoke-only UI corpus generator."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from typing import cast

from samatnext_ui.data.schema import UIRecord

PAGE_TYPES = ("landing", "dashboard", "portfolio", "store", "documentation")
THEMES = ("light", "dark", "high-contrast")
LAYOUTS = ("grid", "stack", "sidebar", "split")
DENSITIES = ("compact", "comfortable", "spacious")
TYPOGRAPHY = ("sans", "serif", "mono")
ACCENTS = ("blue", "amber", "violet", "green", "coral")
MOTIONS = ("none", "subtle", "spring", "fade")
RESPONSIVE = ("mobile-first", "desktop-first", "fluid")
SECTIONS = ("header", "hero", "features", "content", "footer")


def graph_from_attributes(attributes: dict[str, object]) -> dict[str, object]:
    """Build the canonical smoke graph for a recoverable attribute assignment."""
    count = cast(int, attributes["component_count"])
    return {
        "attributes": attributes,
        "edges": [
            {"source": "root", "target": f"component-{component}"}
            for component in range(count)
        ],
        "nodes": [
            {"id": "root", "type": "page"},
            *[
                {"id": f"component-{component}", "type": "component"}
                for component in range(count)
            ],
        ],
    }


@dataclass(frozen=True)
class SyntheticCorpus:
    training: list[UIRecord]
    validation: list[UIRecord]
    seed: int
    sequence_length: int


def _record(index: int, rng: random.Random, split: str) -> UIRecord:
    page = rng.choice(PAGE_TYPES)
    theme = rng.choice(THEMES)
    layout = rng.choice(LAYOUTS)
    density = rng.choice(DENSITIES)
    typography = rng.choice(TYPOGRAPHY)
    accent = rng.choice(ACCENTS)
    motion = rng.choice(MOTIONS)
    responsive = rng.choice(RESPONSIVE)
    count = rng.randint(2, 6)
    section_order = list(SECTIONS)
    middle = section_order[1:-1]
    rng.shuffle(middle)
    section_order = [section_order[0], *middle, section_order[-1]]
    attributes = {
        "accent": accent,
        "component_count": count,
        "density": density,
        "layout": layout,
        "motion": motion,
        "page_type": page,
        "responsive": responsive,
        "section_order": section_order,
        "theme": theme,
        "typography": typography,
    }
    prompt = "Create UI with " + ", ".join(f"{key}={value}" for key, value in attributes.items())
    graph = graph_from_attributes(attributes)
    value = {
        "id": f"synthetic-{split}-{index:05d}",
        "task": "prompt_to_design_graph",
        "input": {"prompt": prompt, "constraints": attributes},
        "target": {
            "serialization": "design-graph-v1",
            "text": f"<design>{json.dumps(graph, sort_keys=True, separators=(',', ':'))}</design>",
        },
        "metadata": {
            "source": "synthetic-smoke-only",
            "license": "CC0-1.0",
            "quality_score": 1.0,
            "split": split,
        },
    }
    return UIRecord.from_json(value)


def generate_synthetic_corpus(
    training_examples: int = 4096,
    validation_examples: int = 512,
    *,
    seed: int = 31_415,
    sequence_length: int = 128,
) -> SyntheticCorpus:
    if sequence_length not in (128, 256):
        raise ValueError("synthetic sequence_length must be 128 or 256")
    rng = random.Random(seed)
    training = [_record(index, rng, "train") for index in range(training_examples)]
    validation = [_record(index, rng, "validation") for index in range(validation_examples)]
    return SyntheticCorpus(training, validation, seed, sequence_length)


def synthetic_ui_texts(count: int, *, seed: int = 0) -> list[str]:
    """Compatibility helper for small fixture corpora."""
    corpus = generate_synthetic_corpus(count, 0, seed=seed, sequence_length=128)
    return [record.canonical_text() for record in corpus.training]
