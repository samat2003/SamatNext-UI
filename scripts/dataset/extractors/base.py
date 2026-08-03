"""Base entrypoint shared by source-specific adapter declarations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from samatnext_ui.data.design_graph_v2 import ComponentMappings
from scripts.dataset.core import AdapterSpec, CandidateResult, extract_candidate


def extract(
    path: Path,
    root: Path,
    source: dict[str, Any],
    mappings: ComponentMappings,
    *,
    spec: AdapterSpec,
) -> CandidateResult:
    return extract_candidate(path, root, source, spec, mappings)
