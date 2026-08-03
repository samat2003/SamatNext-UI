#!/usr/bin/env python3
"""Fetch exact pinned upstream commits and verify their MIT license bytes."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).parents[2]))

from scripts.dataset.core import sha256_bytes


def run(*args: str, cwd: Path | None = None) -> str:
    return subprocess.run(
        list(args), cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


def validate_lock(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise ValueError("source lock must have schema_version 1")
    sources = value.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError("source lock must contain sources")
    required = {
        "repository",
        "url",
        "commit",
        "license",
        "license_path",
        "license_sha256",
        "included_paths",
        "excluded_paths",
        "extractor",
        "extractor_version",
        "source_category",
    }
    seen: set[str] = set()
    checked: list[dict[str, Any]] = []
    for raw in sources:
        if not isinstance(raw, dict) or not required.issubset(raw):
            raise ValueError("source lock entry is incomplete")
        source = dict(raw)
        repository = source["repository"]
        commit = source["commit"]
        if not isinstance(repository, str) or repository in seen:
            raise ValueError("source repositories must be unique strings")
        if not isinstance(commit, str) or len(commit) != 40:
            raise ValueError(f"{repository} commit must be a full SHA")
        if source["license"] != "MIT":
            raise ValueError(f"{repository} is not locked as MIT")
        seen.add(repository)
        checked.append(source)
    return checked


def acquire(source: dict[str, Any], output: Path, licenses: Path) -> dict[str, Any]:
    repository = str(source["repository"])
    destination = output / repository.replace("/", "__")
    if not (destination / ".git").exists():
        if destination.exists():
            raise RuntimeError(f"non-Git cache path already exists: {destination}")
        run(
            "git",
            "clone",
            "--filter=blob:none",
            "--no-checkout",
            str(source["url"]),
            str(destination),
        )
    remote = run("git", "remote", "get-url", "origin", cwd=destination)
    if remote.rstrip("/").removesuffix(".git") != str(source["url"]).rstrip("/").removesuffix(
        ".git"
    ):
        raise RuntimeError(f"source URL drift for {repository}")
    commit = str(source["commit"])
    try:
        run("git", "cat-file", "-e", f"{commit}^{{commit}}", cwd=destination)
    except subprocess.CalledProcessError:
        run("git", "fetch", "--depth", "1", "origin", commit, cwd=destination)
    run("git", "checkout", "--detach", commit, cwd=destination)
    resolved = run("git", "rev-parse", "HEAD", cwd=destination)
    if resolved != commit:
        raise RuntimeError(f"commit drift for {repository}: {resolved}")
    license_path = destination / str(source["license_path"])
    if not license_path.is_file():
        raise RuntimeError(f"missing license for {repository}: {source['license_path']}")
    license_hash = sha256_bytes(license_path.read_bytes())
    if license_hash != source["license_sha256"]:
        raise RuntimeError(
            f"license hash drift for {repository}: {license_hash} != {source['license_sha256']}"
        )
    licenses.mkdir(parents=True, exist_ok=True)
    copied = licenses / f"{repository.replace('/', '__')}-LICENSE.txt"
    shutil.copyfile(license_path, copied)
    return {
        "repository": repository,
        "path": str(destination),
        "commit": resolved,
        "license_path": str(license_path),
        "license_sha256": license_hash,
        "status": "verified",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    sources = validate_lock(lock)
    args.output.mkdir(parents=True, exist_ok=True)
    licenses = args.lock.parent / "LICENSES"
    reports = [acquire(source, args.output, licenses) for source in sources]
    report = {
        "schema_version": 1,
        "lock_sha256": sha256_bytes(args.lock.read_bytes()),
        "sources": reports,
        "verified": len(reports),
    }
    report_path = args.output / "source-acquisition-report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
