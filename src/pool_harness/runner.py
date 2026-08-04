from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .acquisition import acquire_repository
from .catalog import load_source_catalog
from .inspector import inspect_repository
from .models import RepoManifest, RepoState, SourceEntry
from .statistics import count_repository_stats

logger = logging.getLogger(__name__)


def load_existing_manifests(pool_dir: Path) -> dict[str, RepoManifest]:
    """Load already processed manifests keyed by URL for resumable execution."""
    manifests_dir = pool_dir / "manifests" / "repositories"
    if not manifests_dir.exists():
        return {}

    existing: dict[str, RepoManifest] = {}
    for mf in manifests_dir.glob("*.json"):
        try:
            with open(mf, encoding="utf-8") as f:
                data = json.load(f)
            if "state" in data and isinstance(data["state"], str):
                data["state"] = RepoState(data["state"])
            manifest = RepoManifest(**data)
            existing[manifest.url] = manifest
        except Exception:
            continue
    return existing


def write_pool_manifest(pool_dir: Path) -> dict[str, Any]:
    """Aggregate all repository manifests into a unified pool manifest."""
    manifests_dir = pool_dir / "manifests" / "repositories"
    if not manifests_dir.exists():
        return {}

    repos: list[dict[str, Any]] = []
    total_files = 0
    total_bytes = 0
    total_tokens = 0
    token_counts_available = True
    state_counts: dict[str, int] = {}
    group_counts: dict[str, int] = {}

    for mf in sorted(manifests_dir.glob("*.json")):
        with open(mf, encoding="utf-8") as f:
            data = json.load(f)
        repos.append(data)
        total_files += data.get("file_count", 0)
        total_bytes += data.get("byte_count", 0)
        token_count = data.get("token_count")
        token_status = data.get("token_count_status", "counted")
        if (
            isinstance(token_count, int)
            and not isinstance(token_count, bool)
            and token_status == "counted"
        ):
            total_tokens += token_count
        else:
            token_counts_available = False

        state = data.get("state", "unknown")
        state_counts[state] = state_counts.get(state, 0) + 1

        group = data.get("group", "unknown")
        group_counts[group] = group_counts.get(group, 0) + 1

    pool_manifest = {
        "version": "1.0.0",
        "generated_at": datetime.now(UTC).isoformat(),
        "total_repositories": len(repos),
        "total_files": total_files,
        "total_bytes": total_bytes,
        "total_tokens": total_tokens if token_counts_available else None,
        "token_count_status": "counted" if token_counts_available else "unavailable",
        "state_distribution": state_counts,
        "group_distribution": group_counts,
        "repositories": repos,
    }

    out_path = pool_dir / "pool-manifest.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(pool_manifest, f, indent=2)

    return pool_manifest


def load_source_manifest(path: Path) -> list[SourceEntry]:
    """Load JSONL or JSON source manifest."""
    entries: list[SourceEntry] = []
    if path.suffix != ".jsonl":
        with open(path, encoding="utf-8") as f:
            data: Any = json.load(f)
        if isinstance(data, dict) and "sources" in data:
            return load_source_catalog(path)
        if isinstance(data, list):
            return [SourceEntry(**item) for item in data]
        if isinstance(data, dict):
            return [SourceEntry(**data)]
        raise ValueError("source manifest must be a JSON object or list")

    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data = json.loads(line)
                entries.append(SourceEntry(**data))
    return entries


def run_pool_acquisition(source_manifest_path: Path, pool_dir: Path) -> list[RepoManifest]:
    """Orchestrate acquisition and inspection for all sources."""
    pool_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir = pool_dir / "manifests" / "repositories"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    entries = load_source_manifest(source_manifest_path)
    existing = load_existing_manifests(pool_dir)
    manifests: list[RepoManifest] = list(existing.values())
    processed_urls: set[str] = set(existing.keys())

    for entry in entries:
        if entry.url in processed_urls:
            logger.info(f"Skipping already processed {entry.url}")
            continue

        try:
            logger.info(f"Acquiring {entry.url}")
            manifest = acquire_repository(entry, pool_dir)

            if manifest.source_path is None:
                raise RuntimeError("Acquisition completed without a source path")

            source_path = Path(manifest.source_path)
            logger.info(f"Inspecting {manifest.internal_id}")
            inspection = inspect_repository(source_path)

            manifest.package_manager = inspection["package_manager"]
            manifest.workspace_type = inspection["workspace_type"]
            manifest.detected_frameworks = inspection["frameworks"]
            manifest.detected_component_systems = inspection["component_systems"]
            manifest.available_commands = inspection["scripts"]
            manifest.required_node_version = inspection["engines"].get("node")
            manifest.runtime_versions = inspection.get("runtime_versions", inspection["engines"])
            manifest.license_files = inspection["license_files"]
            manifest.declared_license = inspection["declared_license"]
            manifest.applications = inspection.get("applications", [])
            manifest.packages = inspection.get("packages", [])
            manifest.role_paths = inspection.get("role_paths", {})

            stats = count_repository_stats(source_path)
            manifest.file_count = stats["file_count"]
            manifest.byte_count = stats["byte_count"]
            manifest.file_type_counts = stats.get("file_type_counts", {})
            manifest.role_file_counts = stats.get("role_file_counts", {})
            manifest.role_byte_counts = stats.get("role_byte_counts", {})
            manifest.token_count = stats.get("token_count")
            manifest.token_count_status = stats.get("token_count_status", "unavailable")
            manifest.tokenizer_identifier = stats.get("tokenizer_identifier")
            manifest.tokenizer_revision = stats.get("tokenizer_revision")
            manifest.token_counts_by_role = stats.get("token_counts_by_role")

            manifest_path = manifests_dir / f"{manifest.internal_id}.json"
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(manifest.to_dict(), f, indent=2)

            manifests.append(manifest)
            logger.info(f"Successfully processed {manifest.internal_id}")

        except Exception as e:
            logger.error(f"Failed to process {entry.url}: {e}")
            failed_manifest = RepoManifest(
                internal_id=entry.internal_id or f"failed_{entry.url.split('/')[-1]}",
                url=entry.url,
                org="unknown",
                repo_name="unknown",
                group=entry.group,
                commit_sha="",
                state=RepoState.UNSUPPORTED,
                error_summary=str(e),
            )
            manifest_path = manifests_dir / f"{failed_manifest.internal_id}.json"
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(failed_manifest.to_dict(), f, indent=2)
            manifests.append(failed_manifest)

    write_pool_manifest(pool_dir)
    return manifests
