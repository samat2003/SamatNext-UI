from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .acquisition import acquire_repository
from .catalog import load_source_catalog
from .inspector import inspect_repository
from .models import RepoManifest, RepoState, SourceEntry
from .statistics import count_repository_stats
from .verification import VerificationRecord

logger = logging.getLogger(__name__)


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(data, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _read_repository_manifest(path: Path) -> tuple[dict[str, Any], RepoManifest]:
    try:
        with path.open(encoding="utf-8") as handle:
            data: Any = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"malformed repository manifest {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"malformed repository manifest {path}: expected a JSON object")
    if isinstance(data.get("state"), str):
        try:
            data["state"] = RepoState(data["state"])
        except ValueError as exc:
            raise ValueError(f"malformed repository manifest {path}: invalid state") from exc
    try:
        manifest = RepoManifest(**data)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"malformed repository manifest {path}: {exc}") from exc
    return data, manifest


def _repository_manifest_paths(pool_dir: Path) -> list[Path]:
    manifests_dir = pool_dir / "manifests" / "repositories"
    if not manifests_dir.exists():
        return []
    return sorted(manifests_dir.glob("*.json"))


def load_existing_manifests(pool_dir: Path) -> dict[str, RepoManifest]:
    """Load processed manifests, reporting malformed or duplicate records."""
    existing: dict[str, RepoManifest] = {}
    for manifest_path in _repository_manifest_paths(pool_dir):
        _, manifest = _read_repository_manifest(manifest_path)
        if manifest.url in existing:
            raise ValueError(f"duplicate repository URL in manifests: {manifest.url}")
        existing[manifest.url] = manifest
    return existing


def write_acquisition_index(pool_dir: Path) -> Path:
    """Write a deterministic JSONL index of all repository manifests."""
    records = [_read_repository_manifest(path)[0] for path in _repository_manifest_paths(pool_dir)]
    records.sort(key=lambda record: str(record.get("internal_id", "")))
    text = "".join(json.dumps(record, sort_keys=True) + "\n" for record in records)
    index_path = pool_dir / "manifests" / "acquisition-index.jsonl"
    _write_text_atomic(index_path, text)
    return index_path


def write_verification_record(pool_dir: Path, record: VerificationRecord) -> Path:
    """Persist a verification summary and rebuild its separate JSONL index."""
    if Path(record.attempt_id).name != record.attempt_id:
        raise ValueError("verification attempt_id must be a simple file name")
    if record.command_results:
        log_path = pool_dir / "verification" / "logs" / f"{record.attempt_id}.log"
        log_parts: list[str] = []
        relative_log_path = str(log_path.relative_to(pool_dir))
        for result in record.command_results:
            result.log_path = relative_log_path
            log_parts.extend(
                [
                    f"### {result.category.value}: {' '.join(result.argv)}\n",
                    f"exit_code={result.exit_code} timed_out={result.timed_out}\n",
                    "--- stdout ---\n",
                    result.stdout,
                    "\n--- stderr ---\n",
                    result.stderr,
                    "\n",
                ]
            )
        _write_text_atomic(log_path, "".join(log_parts))
    summary_path = pool_dir / "verification" / "summaries" / f"{record.attempt_id}.json"
    _write_json_atomic(summary_path, record.to_dict())

    summary_paths = sorted((pool_dir / "verification" / "summaries").glob("*.json"))
    summaries = [_load_json_object(path, "verification summary") for path in summary_paths]
    index_text = "".join(json.dumps(summary, sort_keys=True) + "\n" for summary in summaries)
    _write_text_atomic(pool_dir / "manifests" / "verification-index.jsonl", index_text)
    return summary_path


def _load_json_object(path: Path, description: str) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as handle:
            data: Any = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"malformed {description} {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"malformed {description} {path}: expected a JSON object")
    return data


def record_license_evidence(pool_dir: Path, manifest: RepoManifest) -> list[str]:
    """Copy exact license files to evidence storage outside the source snapshot."""
    if manifest.source_path is None:
        raise ValueError(f"{manifest.internal_id} has no source path for license evidence")
    source_root = Path(manifest.source_path).resolve()
    evidence_root = pool_dir / "licenses" / "repository-license-files" / manifest.internal_id
    evidence_paths: list[str] = []
    for relative_name in sorted(manifest.license_files):
        relative_path = Path(relative_name)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError(f"unsafe license path for {manifest.internal_id}: {relative_name}")
        source_path = (source_root / relative_path).resolve()
        if source_root not in source_path.parents or not source_path.is_file():
            raise ValueError(f"missing license file for {manifest.internal_id}: {relative_name}")
        destination = evidence_root / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, destination)
        evidence_paths.append(str(destination.relative_to(pool_dir)))
    return evidence_paths


def write_pool_manifest(pool_dir: Path) -> dict[str, Any]:
    """Aggregate repository manifests into deterministic, atomic pool outputs."""
    records = [_read_repository_manifest(path)[0] for path in _repository_manifest_paths(pool_dir)]
    records.sort(key=lambda record: str(record.get("internal_id", "")))

    total_files = 0
    total_bytes = 0
    total_tokens = 0
    token_counts_available = True
    state_counts: dict[str, int] = {}
    group_counts: dict[str, int] = {}
    role_file_counts: dict[str, int] = {}
    role_byte_counts: dict[str, int] = {}
    group_aggregates: dict[str, dict[str, Any]] = {}
    state_aggregates: dict[str, dict[str, Any]] = {}

    for data in records:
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
        state_data = state_aggregates.setdefault(
            state,
            {
                "repositories": 0,
                "file_count": 0,
                "byte_count": 0,
                "token_count": 0,
                "tokens_available": True,
            },
        )
        state_data["repositories"] += 1
        state_data["file_count"] += data.get("file_count", 0)
        state_data["byte_count"] += data.get("byte_count", 0)
        if (
            isinstance(token_count, int)
            and not isinstance(token_count, bool)
            and token_status == "counted"
        ):
            state_data["token_count"] += token_count
        else:
            state_data["tokens_available"] = False
        group = data.get("group", "unknown")
        group_counts[group] = group_counts.get(group, 0) + 1
        group_data = group_aggregates.setdefault(
            group,
            {
                "repositories": 0,
                "file_count": 0,
                "byte_count": 0,
                "token_count": 0,
                "tokens_available": True,
            },
        )
        group_data["repositories"] += 1
        group_data["file_count"] += data.get("file_count", 0)
        group_data["byte_count"] += data.get("byte_count", 0)
        if (
            isinstance(token_count, int)
            and not isinstance(token_count, bool)
            and token_status == "counted"
        ):
            group_data["token_count"] += token_count
        else:
            group_data["tokens_available"] = False

        for role, count in data.get("role_file_counts", {}).items():
            role_file_counts[role] = role_file_counts.get(role, 0) + count
        for role, count in data.get("role_byte_counts", {}).items():
            role_byte_counts[role] = role_byte_counts.get(role, 0) + count

    for group_data in group_aggregates.values():
        if not group_data.pop("tokens_available"):
            group_data["token_count"] = None
    for state_data in state_aggregates.values():
        if not state_data.pop("tokens_available"):
            state_data["token_count"] = None

    pool_manifest = {
        "version": "1.0.0",
        "generated_at": datetime.now(UTC).isoformat(),
        "total_repositories": len(records),
        "total_files": total_files,
        "total_bytes": total_bytes,
        "total_tokens": total_tokens if token_counts_available else None,
        "token_count_status": "counted" if token_counts_available and records else "unavailable",
        "state_distribution": state_counts,
        "group_distribution": group_counts,
        "group_aggregates": group_aggregates,
        "state_aggregates": state_aggregates,
        "role_file_counts": role_file_counts,
        "role_byte_counts": role_byte_counts,
        "repositories": records,
    }

    _write_json_atomic(pool_dir / "pool-manifest.json", pool_manifest)
    write_acquisition_index(pool_dir)
    return pool_manifest


def load_source_manifest(path: Path) -> list[SourceEntry]:
    """Load JSONL, JSON, or the strict versioned source catalog."""
    entries: list[SourceEntry] = []
    if path.suffix != ".jsonl":
        with path.open(encoding="utf-8") as handle:
            data: Any = json.load(handle)
        if isinstance(data, dict) and "sources" in data:
            return load_source_catalog(path)
        if isinstance(data, list):
            return [SourceEntry(**item) for item in data]
        if isinstance(data, dict):
            return [SourceEntry(**data)]
        raise ValueError("source manifest must be a JSON object or list")

    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                data = json.loads(line)
                entries.append(SourceEntry(**data))
    return entries


def run_pool_acquisition(source_manifest_path: Path, pool_dir: Path) -> list[RepoManifest]:
    """Orchestrate acquisition, inspection, evidence, statistics, and resumability."""
    pool_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir = pool_dir / "manifests" / "repositories"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    entries = load_source_manifest(source_manifest_path)
    existing = load_existing_manifests(pool_dir)
    manifests: list[RepoManifest] = list(existing.values())
    processed_urls: set[str] = set(existing.keys())

    for entry in entries:
        if not entry.enabled:
            logger.info("Skipping disabled source %s", entry.stable_id or entry.url)
            continue
        if entry.url in processed_urls:
            logger.info("Skipping already processed %s", entry.url)
            continue

        manifest: RepoManifest | None = None
        try:
            logger.info("Acquiring %s", entry.url)
            manifest = acquire_repository(entry, pool_dir)

            if manifest.source_path is None:
                raise RuntimeError("Acquisition completed without a source path")

            source_path = Path(manifest.source_path)
            logger.info("Inspecting %s", manifest.internal_id)
            inspection = inspect_repository(source_path)

            manifest.package_manager = inspection["package_manager"]
            manifest.workspace_type = inspection["workspace_type"]
            manifest.detected_frameworks = inspection["frameworks"]
            manifest.detected_component_systems = inspection["component_systems"]
            manifest.available_commands = inspection["scripts"]
            manifest.required_node_version = inspection["engines"].get("node")
            manifest.runtime_versions = inspection.get("runtime_versions", inspection["engines"])
            manifest.license_files = inspection["license_files"]
            manifest.asset_license_notes = inspection.get("asset_license_notes", [])
            manifest.license_review_status = (
                "pending"
                if manifest.license_files and inspection["declared_license"]
                else "review_required"
            )
            manifest.declared_license = inspection["declared_license"]
            manifest.package_licenses = inspection.get("package_licenses", {})
            manifest.applications = inspection.get("applications", [])
            manifest.packages = inspection.get("packages", [])
            manifest.role_paths = inspection.get("role_paths", {})
            manifest.license_evidence_paths = record_license_evidence(pool_dir, manifest)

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
            _write_json_atomic(manifest_path, manifest.to_dict())

            manifests.append(manifest)
            logger.info("Successfully processed %s", manifest.internal_id)
        except Exception as exc:
            logger.error("Failed to process %s: %s", entry.url, exc)
            if manifest is None:
                manifest = RepoManifest(
                    internal_id=entry.stable_id or f"failed_{entry.url.split('/')[-1]}",
                    url=entry.url,
                    org="unknown",
                    repo_name="unknown",
                    group=entry.group,
                    commit_sha="",
                )
            manifest.state = RepoState.UNSUPPORTED
            manifest.error_summary = str(exc)
            _write_json_atomic(manifests_dir / f"{manifest.internal_id}.json", manifest.to_dict())
            manifests.append(manifest)
        processed_urls.add(entry.url)

    write_pool_manifest(pool_dir)
    return manifests
