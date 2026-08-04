from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

from .models import RepoManifest

MAX_CAPTURED_OUTPUT = 4000


class CommandCategory(StrEnum):
    INSTALL = "install"
    PREPARE = "prepare"
    TYPECHECK = "typecheck"
    LINT = "lint"
    TEST = "test"
    BUILD = "build"
    STORYBOOK = "storybook"
    BROWSER = "browser"


class VerificationState(StrEnum):
    VERIFIED = "verified"
    FAILED = "failed"
    UNSUPPORTED = "unsupported"
    TIMED_OUT = "timed_out"


@dataclass(frozen=True)
class IsolationRequirements:
    no_ssh_keys: bool = True
    no_github_tokens: bool = True
    no_model_credentials: bool = True
    no_docker_socket: bool = True
    read_only_source: bool = True
    separate_writable_workspace: bool = True
    cpu_limit: int = 1
    memory_limit_mb: int = 4096
    process_limit: int = 128
    timeout_seconds: int = 1800
    network_policy: str = "controlled"

    def to_dict(self) -> dict[str, Any]:
        return {
            "no_ssh_keys": self.no_ssh_keys,
            "no_github_tokens": self.no_github_tokens,
            "no_model_credentials": self.no_model_credentials,
            "no_docker_socket": self.no_docker_socket,
            "read_only_source": self.read_only_source,
            "separate_writable_workspace": self.separate_writable_workspace,
            "cpu_limit": self.cpu_limit,
            "memory_limit_mb": self.memory_limit_mb,
            "process_limit": self.process_limit,
            "timeout_seconds": self.timeout_seconds,
            "network_policy": self.network_policy,
        }


@dataclass(frozen=True)
class PlannedCommand:
    category: CommandCategory
    argv: tuple[str, ...]
    selection_source: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category.value,
            "argv": list(self.argv),
            "selection_source": self.selection_source,
        }


@dataclass
class VerificationPlan:
    repository_id: str
    package_manager: str | None
    commands: list[PlannedCommand] = field(default_factory=list)
    isolation_requirements: IsolationRequirements = field(default_factory=IsolationRequirements)

    def to_dict(self) -> dict[str, Any]:
        return {
            "repository_id": self.repository_id,
            "package_manager": self.package_manager,
            "commands": [command.to_dict() for command in self.commands],
            "isolation_requirements": self.isolation_requirements.to_dict(),
        }


@dataclass
class CommandResult:
    category: CommandCategory
    argv: tuple[str, ...]
    started_at: str
    completed_at: str
    duration_seconds: float
    exit_code: int | None
    timed_out: bool
    stdout: str = ""
    stderr: str = ""
    log_path: str | None = None
    state: VerificationState = VerificationState.FAILED
    error_summary: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category.value,
            "argv": list(self.argv),
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "duration_seconds": self.duration_seconds,
            "exit_code": self.exit_code,
            "timed_out": self.timed_out,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "log_path": self.log_path,
            "state": self.state.value,
            "error_summary": self.error_summary,
        }


@dataclass
class VerificationRecord:
    repository_id: str
    attempt_id: str
    started_at: str
    completed_at: str
    workspace_path: str
    package_manager: str | None
    planned_commands: list[PlannedCommand]
    command_results: list[CommandResult]
    overall_state: VerificationState
    isolation_requirements: IsolationRequirements
    error_summary: str | None = None
    repair_patch_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "repository_id": self.repository_id,
            "attempt_id": self.attempt_id,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "workspace_path": self.workspace_path,
            "package_manager": self.package_manager,
            "planned_commands": [command.to_dict() for command in self.planned_commands],
            "command_results": [result.to_dict() for result in self.command_results],
            "overall_state": self.overall_state.value,
            "isolation_requirements": self.isolation_requirements.to_dict(),
            "error_summary": self.error_summary,
            "repair_patch_path": self.repair_patch_path,
        }


class IsolatedCommandExecutor(Protocol):
    """Interface for a future container or VM-backed command executor."""

    def execute(self, plan: VerificationPlan, workspace_path: Path) -> VerificationRecord:
        """Execute a plan only when all isolation requirements are enforced."""


_SCRIPT_CATEGORIES: tuple[tuple[CommandCategory, tuple[str, ...]], ...] = (
    (CommandCategory.PREPARE, ("prepare",)),
    (CommandCategory.TYPECHECK, ("typecheck", "type-check", "types")),
    (CommandCategory.LINT, ("lint",)),
    (CommandCategory.TEST, ("test", "test:unit")),
    (CommandCategory.BUILD, ("build",)),
    (CommandCategory.STORYBOOK, ("build-storybook", "storybook:build", "storybook")),
    (CommandCategory.BROWSER, ("test:e2e", "test:browser", "e2e", "browser:test")),
)


def _install_command(package_manager: str) -> tuple[str, ...]:
    if package_manager == "npm":
        return ("npm", "install")
    if package_manager == "pnpm":
        return ("pnpm", "install", "--frozen-lockfile")
    if package_manager == "yarn":
        return ("yarn", "install", "--immutable")
    if package_manager == "bun":
        return ("bun", "install", "--frozen-lockfile")
    raise ValueError(f"unsupported package manager: {package_manager}")


def _script_command(package_manager: str, script_name: str) -> tuple[str, ...]:
    if package_manager == "npm":
        return ("npm", "run", script_name)
    return (package_manager, "run", script_name)


def plan_verification(manifest: RepoManifest) -> VerificationPlan:
    """Plan only package-manager and explicitly declared repository commands."""
    commands: list[PlannedCommand] = []
    if manifest.package_manager in {"npm", "pnpm", "yarn", "bun"}:
        commands.append(
            PlannedCommand(
                category=CommandCategory.INSTALL,
                argv=_install_command(manifest.package_manager),
                selection_source="detected package manager",
            )
        )

    scripts = manifest.available_commands
    if manifest.package_manager in {"npm", "pnpm", "yarn", "bun"}:
        for category, candidates in _SCRIPT_CATEGORIES:
            selected = next((name for name in candidates if name in scripts), None)
            if selected is not None:
                commands.append(
                    PlannedCommand(
                        category=category,
                        argv=_script_command(manifest.package_manager, selected),
                        selection_source=f"declared package script: {selected}",
                    )
                )

    return VerificationPlan(
        repository_id=manifest.internal_id,
        package_manager=manifest.package_manager,
        commands=commands,
    )


def _timestamp() -> str:
    return datetime.now(UTC).isoformat()


def _new_attempt_id(repository_id: str) -> str:
    return f"{repository_id}-{uuid.uuid4().hex[:12]}"


def create_isolation_unavailable_record(
    plan: VerificationPlan,
    workspace_path: Path,
    reason: str,
) -> VerificationRecord:
    """Record a safe unsupported result without executing any repository command."""
    timestamp = _timestamp()
    return VerificationRecord(
        repository_id=plan.repository_id,
        attempt_id=_new_attempt_id(plan.repository_id),
        started_at=timestamp,
        completed_at=timestamp,
        workspace_path=str(workspace_path),
        package_manager=plan.package_manager,
        planned_commands=plan.commands,
        command_results=[],
        overall_state=VerificationState.UNSUPPORTED,
        isolation_requirements=plan.isolation_requirements,
        error_summary=reason,
    )


def condense_output(value: str, limit: int = MAX_CAPTURED_OUTPUT) -> str:
    """Keep structured command output bounded while preserving its tail."""
    if len(value) <= limit:
        return value
    return "...[truncated]...\n" + value[-limit:]
