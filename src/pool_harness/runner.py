from __future__ import annotations

import json
import logging
from pathlib import Path

from .acquisition import acquire_repository
from .inspector import inspect_repository
from .models import RepoManifest, RepoState, SourceEntry
from .statistics import count_repository_stats

logger = logging.getLogger(__name__)


def load_source_manifest(path: Path) -> list[SourceEntry]:
    """Load JSONL or JSON source manifest."""
    entries: list[SourceEntry] = []
    with open(path, encoding="utf-8") as f:
        if path.suffix == ".jsonl":
            for line in f:
                line = line.strip()
                if line:
                    data = json.loads(line)
                    entries.append(SourceEntry(**data))
        else:
            data = json.load(f)
            if isinstance(data, list):
                for item in data:
                    entries.append(SourceEntry(**item))
            else:
                entries.append(SourceEntry(**data))
    return entries


def run_pool_acquisition(source_manifest_path: Path, pool_dir: Path) -> list[RepoManifest]:
    """Orchestrate acquisition and inspection for all sources."""
    pool_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir = pool_dir / "manifests" / "repositories"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    entries = load_source_manifest(source_manifest_path)
    manifests: list[RepoManifest] = []

    for entry in entries:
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
            manifest.license_files = inspection["license_files"]
            manifest.declared_license = inspection["declared_license"]

            stats = count_repository_stats(source_path)
            manifest.file_count = stats["file_count"]
            manifest.byte_count = stats["byte_count"]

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

    return manifests
