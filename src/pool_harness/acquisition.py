from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

from .models import RepoManifest, SourceEntry


def acquire_repository(entry: SourceEntry, pool_dir: Path) -> RepoManifest:
    """Clone repository, pin commit, and return initial manifest."""
    internal_id = (
        entry.internal_id or f"{entry.group}_{hashlib.sha256(entry.url.encode()).hexdigest()[:8]}"
    )

    group_dir = pool_dir / "sources" / entry.group
    group_dir.mkdir(parents=True, exist_ok=True)

    repo_dir = group_dir / internal_id
    if repo_dir.exists():
        raise FileExistsError(f"Repository directory already exists: {repo_dir}")

    subprocess.run(["git", "clone", entry.url, str(repo_dir)], check=True)

    if entry.ref:
        subprocess.run(["git", "-C", str(repo_dir), "checkout", entry.ref], check=True)

    result = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    )
    commit_sha = result.stdout.strip()

    url_parts = entry.url.rstrip("/").split("/")
    org = url_parts[-2]
    repo_name = url_parts[-1].replace(".git", "")

    return RepoManifest(
        internal_id=internal_id,
        url=entry.url,
        org=org,
        repo_name=repo_name,
        group=entry.group,
        commit_sha=commit_sha,
        ref_used=entry.ref,
        source_path=str(repo_dir),
    )
