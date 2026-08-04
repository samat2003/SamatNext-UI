from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .catalog import load_source_catalog
from .models import RepoManifest, RepoState
from .runner import run_pool_acquisition, write_pool_manifest, write_verification_record
from .verification import (
    create_isolation_unavailable_record,
    plan_verification,
    run_isolated_verification,
)


def _repository_manifest(path: Path) -> RepoManifest:
    with path.open(encoding="utf-8") as handle:
        data: Any = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("repository manifest must be a JSON object")
    if isinstance(data.get("state"), str):
        data["state"] = RepoState(data["state"])
    return RepoManifest(**data)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pool-harness")
    commands = parser.add_subparsers(dest="command", required=True)

    validate = commands.add_parser("validate-catalog", help="validate a source catalog")
    validate.add_argument("catalog", type=Path)

    acquire = commands.add_parser("acquire", help="acquire and inspect a bounded source manifest")
    acquire.add_argument("--source-manifest", type=Path, required=True)
    acquire.add_argument("--pool-dir", type=Path, required=True)

    pool_manifest = commands.add_parser("pool-manifest", help="regenerate aggregate pool outputs")
    pool_manifest.add_argument("--pool-dir", type=Path, required=True)

    plan = commands.add_parser("plan-verification", help="plan commands without executing them")
    plan.add_argument("repository_manifest", type=Path)

    unavailable = commands.add_parser(
        "record-isolation-unavailable",
        help="record a structured unsupported result without executing repository code",
    )
    unavailable.add_argument("repository_manifest", type=Path)
    unavailable.add_argument("--pool-dir", type=Path, required=True)
    unavailable.add_argument("--workspace", type=Path, required=True)
    unavailable.add_argument("--reason", required=True)

    run = commands.add_parser(
        "run-verification", help="run planned commands in an isolated container"
    )
    run.add_argument("repository_manifest", type=Path)
    run.add_argument("--pool-dir", type=Path, required=True)
    run.add_argument("--workspace", type=Path)
    run.add_argument("--image", default="node:22-bookworm-slim")
    run.add_argument("--runtime", choices=("docker", "podman"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "validate-catalog":
            entries = load_source_catalog(args.catalog)
            print(json.dumps({"valid": True, "sources": len(entries)}, sort_keys=True))
        elif args.command == "acquire":
            manifests = run_pool_acquisition(args.source_manifest, args.pool_dir)
            print(json.dumps({"processed": len(manifests), "pool_dir": str(args.pool_dir)}))
        elif args.command == "pool-manifest":
            manifest = write_pool_manifest(args.pool_dir)
            print(json.dumps(manifest, indent=2, sort_keys=True))
        elif args.command == "plan-verification":
            print(
                json.dumps(
                    plan_verification(_repository_manifest(args.repository_manifest)).to_dict(),
                    indent=2,
                )
            )
        elif args.command == "record-isolation-unavailable":
            repository = _repository_manifest(args.repository_manifest)
            record = create_isolation_unavailable_record(
                plan_verification(repository), args.workspace, args.reason
            )
            summary_path = write_verification_record(args.pool_dir, record)
            print(json.dumps({"state": record.overall_state.value, "summary": str(summary_path)}))
        elif args.command == "run-verification":
            repository = _repository_manifest(args.repository_manifest)
            record = run_isolated_verification(
                repository,
                plan_verification(repository),
                image=args.image,
                runtime=args.runtime,
                workspace_path=args.workspace,
            )
            summary_path = write_verification_record(args.pool_dir, record)
            print(json.dumps({"state": record.overall_state.value, "summary": str(summary_path)}))
        return 0
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        print(f"pool-harness: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
