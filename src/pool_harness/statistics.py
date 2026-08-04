from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

SKIP_DIRS = frozenset(
    {
        "node_modules",
        ".git",
        ".next",
        "dist",
        "build",
        ".cache",
        ".turbo",
        "__pycache__",
        ".pytest_cache",
        ".nyc_output",
        "coverage",
        ".yarn",
    }
)

STAT_ROLES = (
    "source",
    "documentation",
    "examples",
    "stories",
    "tests",
    "fixtures",
    "applications",
    "configuration",
    "other",
)
ROLE_DIRECTORY_NAMES = {
    "documentation": frozenset({"docs", "documentation"}),
    "examples": frozenset({"demo", "demos", "example", "examples"}),
    "stories": frozenset({"stories", "story"}),
    "tests": frozenset({"__tests__", "test", "tests"}),
    "fixtures": frozenset({"__fixtures__", "fixture", "fixtures"}),
    "applications": frozenset({"app", "apps", "applications"}),
}
SOURCE_EXTENSIONS = frozenset(
    {".cjs", ".css", ".js", ".jsx", ".mjs", ".scss", ".sass", ".svelte", ".ts", ".tsx", ".vue"}
)
CONFIG_EXTENSIONS = frozenset({".json", ".toml", ".yaml", ".yml"})


class Tokenizer(Protocol):
    """Small adapter for the exact future Qwen tokenizer."""

    identifier: str
    revision: str | None

    def encode(self, text: str) -> Sequence[int]:
        """Return token IDs for one UTF-8 source file."""


def _classify_file(file_path: Path, repo_path: Path) -> str:
    relative = file_path.relative_to(repo_path)
    parts = {part.lower() for part in relative.parts[:-1]}
    filename = file_path.name.lower()
    suffix = file_path.suffix.lower()

    for role in ("fixtures", "tests", "stories", "examples", "applications", "documentation"):
        if parts & ROLE_DIRECTORY_NAMES[role]:
            return role
    if ".stories." in filename or filename.endswith((".story.js", ".story.ts", ".story.tsx")):
        return "stories"
    if ".test." in filename or ".spec." in filename:
        return "tests"
    if filename.startswith(("readme", "license", "copying")) or suffix in {".md", ".mdx"}:
        return "documentation"
    if (
        suffix in CONFIG_EXTENSIONS
        or ".config." in filename
        or filename in {"dockerfile", ".nvmrc", ".node-version", ".tool-versions"}
    ):
        return "configuration"
    if suffix in SOURCE_EXTENSIONS:
        return "source"
    return "other"


def count_repository_stats(repo_path: Path, tokenizer: Tokenizer | None = None) -> dict[str, Any]:
    """Count bytes, files, roles, and optionally exact-tokenizer IDs in a snapshot."""
    file_count = 0
    byte_count = 0
    file_type_counts: dict[str, int] = {}
    role_file_counts = {role: 0 for role in STAT_ROLES}
    role_byte_counts = {role: 0 for role in STAT_ROLES}
    token_counts_by_role = {role: 0 for role in STAT_ROLES} if tokenizer is not None else None
    tokenization_error_files = 0

    for root, dirs, files in os.walk(repo_path):
        dirs[:] = [directory for directory in dirs if directory not in SKIP_DIRS]

        for filename in files:
            file_path = Path(root) / filename
            try:
                size = file_path.stat().st_size
            except (OSError, PermissionError):
                continue

            role = _classify_file(file_path, repo_path)
            file_count += 1
            byte_count += size
            file_type = file_path.suffix.lower() or ".no_ext"
            file_type_counts[file_type] = file_type_counts.get(file_type, 0) + 1
            role_file_counts[role] += 1
            role_byte_counts[role] += size

            if tokenizer is not None:
                assert token_counts_by_role is not None
                try:
                    text = file_path.read_text(encoding="utf-8")
                    token_counts_by_role[role] += len(tokenizer.encode(text))
                except (OSError, UnicodeDecodeError):
                    tokenization_error_files += 1

    if tokenizer is None:
        token_count: int | None = None
        token_count_status = "unavailable"
        tokenizer_identifier = None
        tokenizer_revision = None
    else:
        assert token_counts_by_role is not None
        token_count = sum(token_counts_by_role.values())
        token_count_status = "partial" if tokenization_error_files else "counted"
        tokenizer_identifier = tokenizer.identifier
        tokenizer_revision = tokenizer.revision

    return {
        "file_count": file_count,
        "byte_count": byte_count,
        "file_type_counts": file_type_counts,
        "role_file_counts": role_file_counts,
        "role_byte_counts": role_byte_counts,
        "token_count": token_count,
        "token_count_status": token_count_status,
        "tokenizer_identifier": tokenizer_identifier,
        "tokenizer_revision": tokenizer_revision,
        "token_counts_by_role": token_counts_by_role,
        "tokenization_error_files": tokenization_error_files,
    }
