from __future__ import annotations

import os
from pathlib import Path
from typing import Any

# Directories to skip during counting to avoid dependencies and build artifacts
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


def count_repository_stats(repo_path: Path) -> dict[str, Any]:
    """Count files, bytes, and classify by extension for a repository snapshot.

    Token counting is deferred until the target Qwen tokenizer is available.
    """
    file_count = 0
    byte_count = 0
    file_type_counts: dict[str, int] = {}

    for root, dirs, files in os.walk(repo_path):
        # Prune skipped directories in-place to prevent os.walk() from descending
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]

        for filename in files:
            file_path = Path(root) / filename
            try:
                size = file_path.stat().st_size
                byte_count += size
                file_count += 1

                ext = file_path.suffix.lower() or ".no_ext"
                file_type_counts[ext] = file_type_counts.get(ext, 0) + 1
            except (OSError, PermissionError):
                continue

    return {
        "file_count": file_count,
        "byte_count": byte_count,
        "file_type_counts": file_type_counts,
    }
