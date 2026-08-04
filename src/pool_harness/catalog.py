from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import SourceEntry

CATALOG_VERSION = "1.0.0"
TARGET_MODEL = "Qwen/Qwen3.5-2B-Base"
VALID_GROUPS = frozenset({"official-libraries", "official-examples", "real-applications"})
VALID_LICENSE_REVIEW_STATUSES = frozenset({"pending", "verified", "review_required"})
_CATALOG_FIELDS = frozenset({"version", "target_model", "sources"})
_SOURCE_ENTRY_FIELDS = frozenset(SourceEntry.__dataclass_fields__)


def _entry_from_mapping(data: Any) -> SourceEntry:
    if not isinstance(data, dict):
        raise ValueError("each source catalog entry must be an object")
    unknown_fields = set(data) - _SOURCE_ENTRY_FIELDS
    if unknown_fields:
        names = ", ".join(sorted(unknown_fields))
        raise ValueError(f"source catalog entry has unknown fields: {names}")
    try:
        return SourceEntry(**data)
    except TypeError as exc:
        raise ValueError(f"invalid source catalog entry: {exc}") from exc


def validate_source_catalog(entries: list[SourceEntry]) -> None:
    """Validate the fields required for the version-controlled official catalog."""
    if not entries:
        raise ValueError("source catalog must contain at least one entry")

    errors: list[str] = []
    seen_ids: set[str] = set()
    for index, entry in enumerate(entries):
        prefix = f"entry {index}"
        source_id = entry.stable_id
        if not isinstance(source_id, str) or not source_id:
            errors.append(f"{prefix} is missing source_id")
        elif source_id in seen_ids:
            errors.append(f"{prefix} duplicates source_id {source_id!r}")
        else:
            seen_ids.add(source_id)

        if not isinstance(entry.display_name, str) or not entry.display_name:
            errors.append(f"{prefix} is missing display_name")
        if not isinstance(entry.url, str) or not entry.url:
            errors.append(f"{prefix} is missing url")
        if not isinstance(entry.group, str) or entry.group not in VALID_GROUPS:
            errors.append(f"{prefix} has unsupported group {entry.group!r}")
        if not isinstance(entry.expected_license, str) or not entry.expected_license:
            errors.append(f"{prefix} is missing expected_license")
        if (
            not isinstance(entry.license_review_status, str)
            or entry.license_review_status not in VALID_LICENSE_REVIEW_STATUSES
        ):
            errors.append(f"{prefix} has invalid license_review_status")
        if not isinstance(entry.token_target_min, int) or isinstance(entry.token_target_min, bool):
            errors.append(f"{prefix} token_target_min must be an integer")
        if not isinstance(entry.token_target_max, int) or isinstance(entry.token_target_max, bool):
            errors.append(f"{prefix} token_target_max must be an integer")
        if entry.token_target_min is None or entry.token_target_max is None:
            errors.append(f"{prefix} must define both token target bounds")
        elif (
            not isinstance(entry.token_target_min, int)
            or not isinstance(entry.token_target_max, int)
            or entry.token_target_min < 0
            or entry.token_target_max < entry.token_target_min
        ):
            errors.append(f"{prefix} has invalid token target bounds")
        if not isinstance(entry.related_sources, list) or not all(
            isinstance(value, str) and value for value in entry.related_sources
        ):
            errors.append(f"{prefix} related_sources must be a list of non-empty strings")
        for field_name in ("inclusion_notes", "exclusion_notes"):
            values = getattr(entry, field_name)
            if not isinstance(values, list) or not all(
                isinstance(value, str) and value for value in values
            ):
                errors.append(f"{prefix} {field_name} must be a list of non-empty strings")
        if not isinstance(entry.enabled, bool):
            errors.append(f"{prefix} enabled must be a boolean")
        for field_name in ("ref", "resolved_commit_sha"):
            value = getattr(entry, field_name)
            if value is not None and not isinstance(value, str):
                errors.append(f"{prefix} {field_name} must be a string or null")

    if errors:
        raise ValueError("invalid source catalog: " + "; ".join(errors))


def load_source_catalog(path: Path) -> list[SourceEntry]:
    """Load and strictly validate a versioned JSON source catalog."""
    with path.open(encoding="utf-8") as handle:
        data: Any = json.load(handle)

    if not isinstance(data, dict):
        raise ValueError("source catalog must be a JSON object")
    unknown_fields = set(data) - _CATALOG_FIELDS
    if unknown_fields:
        names = ", ".join(sorted(unknown_fields))
        raise ValueError(f"source catalog has unknown fields: {names}")
    if data.get("version") != CATALOG_VERSION:
        raise ValueError(f"source catalog version must be {CATALOG_VERSION}")
    if data.get("target_model") != TARGET_MODEL:
        raise ValueError(f"source catalog target_model must be {TARGET_MODEL}")
    raw_entries = data.get("sources")
    if not isinstance(raw_entries, list):
        raise ValueError("source catalog must contain a sources list")

    entries = [_entry_from_mapping(item) for item in raw_entries]
    validate_source_catalog(entries)
    return entries
