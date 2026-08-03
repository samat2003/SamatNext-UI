"""Explicit source adapters for approved upstream repositories."""

from __future__ import annotations

import importlib
from types import ModuleType


def load_adapter(name: str) -> ModuleType:
    allowed = {
        "shadcn",
        "radix",
        "headless_ui",
        "mui",
        "mantine",
        "chakra",
        "ant_design",
        "ant_design_pro",
    }
    if name not in allowed:
        raise ValueError(f"unknown extractor: {name}")
    return importlib.import_module(f"scripts.dataset.extractors.{name}")
