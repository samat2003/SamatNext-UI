from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional


class RepoState(str, Enum):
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
    ref: Optional[str] = None  # branch, tag, or commit
    internal_id: Optional[str] = None


@dataclass
class RepoManifest:
    internal_id: str
    url: str
    org: str
    repo_name: str
    group: str
    commit_sha: str
    ref_used: Optional[str] = None
    acquired_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    license_files: list[str] = field(default_factory=list)
    declared_license: Optional[str] = None
    asset_license_notes: list[str] = field(default_factory=list)
    package_manager: Optional[str] = None
    required_node_version: Optional[str] = None
    workspace_type: Optional[str] = None
    detected_frameworks: list[str] = field(default_factory=list)
    detected_component_systems: list[str] = field(default_factory=list)
    applications: list[str] = field(default_factory=list)
    packages: list[str] = field(default_factory=list)
    available_commands: dict[str, str] = field(default_factory=dict)
    state: RepoState = RepoState.ACQUIRED
    token_count: int = 0
    file_count: int = 0
    byte_count: int = 0
    error_summary: Optional[str] = None
    log_path: Optional[str] = None
    repair_patch_path: Optional[str] = None
    source_path: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "internal_id": self.internal_id,
            "url": self.url,
            "org": self.org,
            "repo_name": self.repo_name,
            "group": self.group,
            "commit_sha": self.commit_sha,
            "ref_used": self.ref_used,
            "acquired_at": self.acquired_at,
            "license_files": self.license_files,
            "declared_license": self.declared_license,
            "asset_license_notes": self.asset_license_notes,
            "package_manager": self.package_manager,
            "required_node_version": self.required_node_version,
            "workspace_type": self.workspace_type,
            "detected_frameworks": self.detected_frameworks,
            "detected_component_systems": self.detected_component_systems,
            "applications": self.applications,
            "packages": self.packages,
            "available_commands": self.available_commands,
            "state": self.state.value,
            "token_count": self.token_count,
            "file_count": self.file_count,
            "byte_count": self.byte_count,
            "error_summary": self.error_summary,
            "log_path": self.log_path,
            "repair_patch_path": self.repair_patch_path,
            "source_path": self.source_path,
        }
