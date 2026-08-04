from __future__ import annotations

import hashlib
import os
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path

from .models import RepoManifest, SourceEntry


def _run_git(repo_dir: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        ["git", "-C", str(repo_dir), *arguments],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip() or "no command output"
        command = " ".join(arguments)
        raise RuntimeError(f"git {command} failed ({result.returncode}): {detail}")
    return result


def _resolve_commit(repo_dir: Path, requested_ref: str | None) -> str:
    candidates = [requested_ref] if requested_ref else ["HEAD"]
    if requested_ref and not requested_ref.startswith("refs/"):
        candidates.append(f"origin/{requested_ref}")

    errors: list[str] = []
    for candidate in candidates:
        assert candidate is not None
        result = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "--verify", f"{candidate}^{{commit}}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
        errors.append(result.stderr.strip() or f"ref {candidate!r} was not found")

    requested = requested_ref or "HEAD"
    raise RuntimeError(f"requested ref {requested!r} could not be resolved: {'; '.join(errors)}")


def _make_read_only(snapshot_dir: Path) -> None:
    for root, dirs, files in os.walk(snapshot_dir, topdown=False, followlinks=False):
        for name in files + dirs:
            path = Path(root) / name
            if not path.is_symlink():
                path.chmod(path.stat().st_mode & ~stat.S_IWUSR & ~stat.S_IWGRP & ~stat.S_IWOTH)
    snapshot_dir.chmod(snapshot_dir.stat().st_mode & ~stat.S_IWUSR & ~stat.S_IWGRP & ~stat.S_IWOTH)


def acquire_repository(entry: SourceEntry, pool_dir: Path) -> RepoManifest:
    """Clone a requested ref into a detached, read-only source snapshot."""
    internal_id = (
        entry.stable_id or f"{entry.group}_{hashlib.sha256(entry.url.encode()).hexdigest()[:8]}"
    )

    group_dir = pool_dir / "sources" / entry.group
    group_dir.mkdir(parents=True, exist_ok=True)

    repo_dir = group_dir / internal_id
    if repo_dir.exists() or repo_dir.is_symlink():
        raise FileExistsError(f"Repository directory already exists: {repo_dir}")

    staging_root = Path(tempfile.mkdtemp(prefix=f".{internal_id}-", dir=group_dir))
    staging_dir = staging_root / "snapshot"
    moved_to_final = False
    try:
        clone_result = subprocess.run(
            ["git", "clone", "--no-hardlinks", entry.url, str(staging_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        if clone_result.returncode != 0:
            detail = (
                clone_result.stderr.strip() or clone_result.stdout.strip() or "no command output"
            )
            raise RuntimeError(f"git clone failed ({clone_result.returncode}): {detail}")

        commit_sha = _resolve_commit(staging_dir, entry.ref)
        _run_git(staging_dir, "checkout", "--detach", commit_sha)
        submodule_status = _run_git(staging_dir, "submodule", "status", "--recursive")
        _run_git(staging_dir, "remote", "remove", "origin")

        staging_dir.replace(repo_dir)
        moved_to_final = True
        _make_read_only(repo_dir)
        staging_root.rmdir()

        url_parts = entry.url.rstrip("/").split("/")
        org = url_parts[-2] if len(url_parts) >= 2 else "unknown"
        repo_name = url_parts[-1].replace(".git", "")

        return RepoManifest(
            internal_id=internal_id,
            url=entry.url,
            org=org,
            repo_name=repo_name,
            group=entry.group,
            commit_sha=commit_sha,
            ref_used=entry.ref,
            submodules=[line for line in submodule_status.stdout.splitlines() if line.strip()],
            source_path=str(repo_dir),
            snapshot_immutable=True,
        )
    except Exception:
        if moved_to_final and repo_dir.is_dir() and not repo_dir.is_symlink():
            shutil.rmtree(repo_dir)
        if staging_root.exists():
            shutil.rmtree(staging_root)
        raise
