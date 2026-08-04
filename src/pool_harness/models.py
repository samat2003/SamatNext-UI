from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any


class RepoState(StrEnum):
    ACQUIRED = "acquired"
    VERIFIED = "verified"
    PARTIALLY_VERIFIED = "partially_verified"
    BUILD_FAILED = "build_failed"
    UNSUPPORTED = "unsupported"
    LICENSE_REVIEW_REQUIRED = "license_review_required"


@dataclass
class SourceEntry:
    url: str
    group: str  # "official-libraries", "official-examples", "real-applications"
    ref: str | None = None  # branch, tag, or commit
    internal_id: str | None = None
    source_id: str | None = None
    display_name: str | None = None
    resolved_commit_sha: str | None = None
    expected_license: str | None = None
    license_review_status: str = "pending"
    related_sources: list[str] = field(default_factory=list)
    token_target_min: int | None = None
    token_target_max: int | None = None
    inclusion_notes: list[str] = field(default_factory=list)
    exclusion_notes: list[str] = field(default_factory=list)
    enabled: bool = True

    @property
    def stable_id(self) -> str | None:
        """Return the catalog ID, with the legacy internal_id as a fallback."""
        return self.source_id or self.internal_id


@dataclass
class RepoManifest:
    internal_id: str
    url: str
    org: str
    repo_name: str
    group: str
    commit_sha: str
    ref_used: str | None = None
    submodules: list[str] = field(default_factory=list)
    acquired_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    license_files: list[str] = field(default_factory=list)
    license_evidence_paths: list[str] = field(default_factory=list)
    license_review_status: str = "pending"
    declared_license: str | None = None
    package_licenses: dict[str, str] = field(default_factory=dict)
    asset_license_notes: list[str] = field(default_factory=list)
    package_manager: str | None = None
    required_node_version: str | None = None
    workspace_type: str | None = None
    detected_frameworks: list[str] = field(default_factory=list)
    detected_component_systems: list[str] = field(default_factory=list)
    applications: list[str] = field(default_factory=list)
    packages: list[str] = field(default_factory=list)
    runtime_versions: dict[str, str] = field(default_factory=dict)
    role_paths: dict[str, list[str]] = field(default_factory=dict)
    available_commands: dict[str, str] = field(default_factory=dict)
    state: RepoState = RepoState.ACQUIRED
    token_count: int | None = None
    token_count_status: str = "unavailable"
    tokenizer_identifier: str | None = None
    tokenizer_revision: str | None = None
    token_counts_by_role: dict[str, int] | None = None
    file_count: int = 0
    byte_count: int = 0
    file_type_counts: dict[str, int] = field(default_factory=dict)
    role_file_counts: dict[str, int] = field(default_factory=dict)
    role_byte_counts: dict[str, int] = field(default_factory=dict)
    error_summary: str | None = None
    log_path: str | None = None
    repair_patch_path: str | None = None
    source_path: str | None = None
    snapshot_immutable: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "internal_id": self.internal_id,
            "url": self.url,
            "org": self.org,
            "repo_name": self.repo_name,
            "group": self.group,
            "commit_sha": self.commit_sha,
            "ref_used": self.ref_used,
            "submodules": self.submodules,
            "acquired_at": self.acquired_at,
            "license_files": self.license_files,
            "license_evidence_paths": self.license_evidence_paths,
            "license_review_status": self.license_review_status,
            "declared_license": self.declared_license,
            "package_licenses": self.package_licenses,
            "asset_license_notes": self.asset_license_notes,
            "package_manager": self.package_manager,
            "required_node_version": self.required_node_version,
            "workspace_type": self.workspace_type,
            "detected_frameworks": self.detected_frameworks,
            "detected_component_systems": self.detected_component_systems,
            "applications": self.applications,
            "packages": self.packages,
            "runtime_versions": self.runtime_versions,
            "role_paths": self.role_paths,
            "available_commands": self.available_commands,
            "state": self.state.value,
            "token_count": self.token_count,
            "token_count_status": self.token_count_status,
            "tokenizer_identifier": self.tokenizer_identifier,
            "tokenizer_revision": self.tokenizer_revision,
            "token_counts_by_role": self.token_counts_by_role,
            "file_count": self.file_count,
            "byte_count": self.byte_count,
            "file_type_counts": self.file_type_counts,
            "role_file_counts": self.role_file_counts,
            "role_byte_counts": self.role_byte_counts,
            "error_summary": self.error_summary,
            "log_path": self.log_path,
            "repair_patch_path": self.repair_patch_path,
            "source_path": self.source_path,
            "snapshot_immutable": self.snapshot_immutable,
        }
