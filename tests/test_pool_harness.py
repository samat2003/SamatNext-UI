from __future__ import annotations

import json
import stat
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from pool_harness.acquisition import acquire_repository
from pool_harness.catalog import load_source_catalog
from pool_harness.cli import main as pool_harness_main
from pool_harness.inspector import inspect_repository
from pool_harness.models import RepoManifest, RepoState, SourceEntry
from pool_harness.runner import (
    load_existing_manifests,
    load_source_manifest,
    record_license_evidence,
    run_pool_acquisition,
    write_pool_manifest,
    write_verification_record,
)
from pool_harness.statistics import count_repository_stats
from pool_harness.verification import (
    CommandCategory,
    CommandResult,
    VerificationState,
    condense_output,
    create_isolation_unavailable_record,
    plan_verification,
    run_isolated_verification,
)

CATALOG_PATH = Path(__file__).parents[1] / "configs" / "frontend_source_catalog.json"


def _run_git(repo_dir: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo_dir), *arguments],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def _create_git_fixture(repo_dir: Path) -> str:
    repo_dir.mkdir()
    subprocess.run(
        ["git", "init", "--initial-branch=main", str(repo_dir)], check=True, capture_output=True
    )
    (repo_dir / "README.md").write_text("fixture\n", encoding="utf-8")
    _run_git(repo_dir, "add", "README.md")
    subprocess.run(
        [
            "git",
            "-C",
            str(repo_dir),
            "-c",
            "user.name=Pool Harness Test",
            "-c",
            "user.email=pool-harness@example.invalid",
            "commit",
            "-m",
            "initial",
        ],
        check=True,
        capture_output=True,
    )
    _run_git(repo_dir, "branch", "release")
    return _run_git(repo_dir, "rev-parse", "release")


def test_acquisition_pins_ref_and_creates_immutable_snapshot(tmp_path: Path) -> None:
    source_repo = tmp_path / "source-repo"
    expected_sha = _create_git_fixture(source_repo)

    manifest = acquire_repository(
        SourceEntry(
            source_id="local-fixture",
            url=str(source_repo),
            group="official-libraries",
            ref="release",
        ),
        tmp_path / "pool",
    )

    snapshot = Path(manifest.source_path or "")
    assert manifest.commit_sha == expected_sha
    assert manifest.ref_used == "release"
    assert manifest.submodules == []
    assert manifest.snapshot_immutable is True
    assert _run_git(snapshot, "rev-parse", "--abbrev-ref", "HEAD") == "HEAD"
    assert _run_git(snapshot, "remote") == ""
    assert all(path.stat().st_mode & stat.S_IWUSR == 0 for path in snapshot.rglob("*"))


def test_acquisition_ref_failure_leaves_no_partial_snapshot(tmp_path: Path) -> None:
    source_repo = tmp_path / "source-repo"
    _create_git_fixture(source_repo)
    pool_dir = tmp_path / "pool"

    with pytest.raises(RuntimeError, match="requested ref"):
        acquire_repository(
            SourceEntry(
                source_id="failed-fixture",
                url=str(source_repo),
                group="official-libraries",
                ref="missing-ref",
            ),
            pool_dir,
        )

    group_dir = pool_dir / "sources" / "official-libraries"
    assert not (group_dir / "failed-fixture").exists()
    assert list(group_dir.glob(".failed-fixture-*")) == []


def test_inspector_detects_tooling_frameworks_and_repository_roles(tmp_path: Path) -> None:
    (tmp_path / "package.json").write_text(
        json.dumps(
            {
                "packageManager": "pnpm@9.0.0",
                "license": "MIT",
                "workspaces": ["apps/*", "packages/*"],
                "engines": {"node": ">=20", "pnpm": ">=9"},
                "scripts": {"build": "vite build", "test": "vitest run"},
                "dependencies": {
                    "react": "^18",
                    "next": "^14",
                    "@storybook/react": "^8",
                    "@ark-ui/react": "^1",
                    "@zag-js/accordion": "^0",
                    "@carbon/react": "^1",
                    "@fluentui/react-components": "^9",
                    "primereact": "^10",
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "pnpm-lock.yaml").write_text("lockfileVersion: 9\n", encoding="utf-8")
    (tmp_path / "nx.json").write_text("{}", encoding="utf-8")
    (tmp_path / "turbo.json").write_text("{}", encoding="utf-8")
    (tmp_path / ".nvmrc").write_text("20\n", encoding="utf-8")
    (tmp_path / ".storybook").mkdir()
    for relative in (
        "apps/site/src/app.tsx",
        "packages/button/src/button.tsx",
        "examples/basic/main.tsx",
        "stories/Button.stories.tsx",
        "tests/button.test.ts",
        "fixtures/button.json",
        "docs/guide.mdx",
        "LICENSE",
    ):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture\n", encoding="utf-8")

    inspection = inspect_repository(tmp_path)

    assert inspection["package_manager"] == "pnpm"
    assert inspection["workspace_type"] == "npm-workspaces+nx+turborepo"
    assert inspection["frameworks"] == ["react", "next.js", "storybook"]
    assert inspection["component_systems"] == ["ark", "zag", "carbon", "fluent", "primereact"]
    assert inspection["runtime_versions"] == {"node": ">=20", "pnpm": ">=9"}
    assert "apps" in inspection["applications"]
    assert "packages" in inspection["packages"]
    assert "stories/Button.stories.tsx" in inspection["role_paths"]["stories"]
    assert "tests/button.test.ts" in inspection["role_paths"]["tests"]
    assert "fixtures" in inspection["role_paths"]["fixtures"]
    assert "docs" in inspection["role_paths"]["documentation"]
    assert inspection["license_files"] == ["LICENSE"]
    assert inspection["package_licenses"] == {"package.json": "MIT"}


def test_inspector_flags_asset_license_review_paths(tmp_path: Path) -> None:
    (tmp_path / "assets" / "icons").mkdir(parents=True)

    inspection = inspect_repository(tmp_path)

    assert inspection["asset_license_notes"] == ["assets", "assets/icons"]


def test_verification_planning_uses_only_declared_commands() -> None:
    manifest = RepoManifest(
        internal_id="fixture",
        url="https://github.com/test/fixture",
        org="test",
        repo_name="fixture",
        group="official-libraries",
        commit_sha="a" * 40,
        package_manager="pnpm",
        available_commands={
            "lint": "eslint .",
            "typecheck": "tsc --noEmit",
            "test": "vitest run",
            "build": "vite build",
            "storybook": "storybook dev",
            "deploy": "release-it",
        },
    )

    plan = plan_verification(manifest)

    assert [command.category for command in plan.commands] == [
        CommandCategory.INSTALL,
        CommandCategory.TYPECHECK,
        CommandCategory.LINT,
        CommandCategory.TEST,
        CommandCategory.BUILD,
        CommandCategory.STORYBOOK,
    ]
    assert plan.commands[0].argv == ("pnpm", "install", "--frozen-lockfile")
    assert all("deploy" not in command.argv for command in plan.commands)
    assert plan.isolation_requirements.no_ssh_keys is True
    assert plan.isolation_requirements.no_docker_socket is True


def test_isolation_unavailable_is_structured_without_execution(tmp_path: Path) -> None:
    manifest = RepoManifest(
        internal_id="unsupported-fixture",
        url="https://github.com/test/fixture",
        org="test",
        repo_name="fixture",
        group="real-applications",
        commit_sha="b" * 40,
        package_manager="npm",
        available_commands={"test": "vitest run"},
    )
    plan = plan_verification(manifest)

    record = create_isolation_unavailable_record(
        plan,
        tmp_path / "verification" / "attempt",
        "no approved container runtime is available",
    )

    assert record.overall_state == VerificationState.UNSUPPORTED
    assert record.command_results == []
    assert record.error_summary == "no approved container runtime is available"
    assert record.to_dict()["planned_commands"][0]["category"] == "install"
    assert condense_output("x" * 5000).startswith("...[truncated]...")


def test_isolated_executor_enforces_container_boundaries(tmp_path: Path) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "package.json").write_text("{}", encoding="utf-8")
    manifest = RepoManifest(
        internal_id="container-fixture",
        url="https://github.com/test/fixture",
        org="test",
        repo_name="fixture",
        group="official-libraries",
        commit_sha="1" * 40,
        package_manager="npm",
        available_commands={"test": "node test.js"},
        source_path=str(snapshot),
        snapshot_immutable=True,
    )
    plan = plan_verification(manifest)
    completed = subprocess.CompletedProcess([], 0, stdout="ok\n", stderr="")

    with (
        patch("pool_harness.verification.shutil.which", return_value="/usr/bin/docker"),
        patch("pool_harness.verification.subprocess.run", return_value=completed) as mock_run,
    ):
        record = run_isolated_verification(
            manifest,
            plan,
            runtime="docker",
            image="node:22-bookworm-slim",
            workspace_path=tmp_path / "workspace",
        )

    assert record.overall_state == VerificationState.VERIFIED
    assert record.command_results[0].exit_code == 0
    command = mock_run.call_args_list[1].args[0]
    assert "--read-only" in command
    assert command[command.index("--network") + 1] == "none"
    assert command[command.index("--cap-drop") + 1] == "ALL"
    assert "--mount" in command


def test_official_source_catalog_is_complete_and_unresolved() -> None:
    entries = load_source_catalog(CATALOG_PATH)
    loaded_by_runner = load_source_manifest(CATALOG_PATH)

    assert len(entries) == 18
    assert loaded_by_runner[0].stable_id == "shadcn-ui"
    assert len({entry.stable_id for entry in entries}) == len(entries)
    assert {entry.group for entry in entries} == {"official-libraries"}
    assert all(entry.expected_license for entry in entries)
    assert all(entry.token_target_min is not None for entry in entries)
    assert all(entry.token_target_max is not None for entry in entries)
    assert all(entry.resolved_commit_sha is None for entry in entries)
    assert {entry.stable_id for entry in entries} >= {
        "shadcn-ui",
        "radix-primitives",
        "react-spectrum",
        "mui",
        "ant-design-pro-components",
        "fluent-ui-contrib",
    }


def test_catalog_loader_rejects_invalid_token_range(tmp_path: Path) -> None:
    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    catalog["sources"][0]["token_target_max"] = 1
    path = tmp_path / "invalid-catalog.json"
    path.write_text(json.dumps(catalog), encoding="utf-8")

    with pytest.raises(ValueError, match="invalid token target bounds"):
        load_source_catalog(path)


def test_load_source_manifest_jsonl() -> None:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        f.write('{"url": "https://github.com/test/repo1", "group": "official-libraries"}\n')
        f.write(
            '{"url": "https://github.com/test/repo2", '
            '"group": "real-applications", "ref": "v1.0.0"}\n'
        )
        path = Path(f.name)

    entries = load_source_manifest(path)
    assert len(entries) == 2
    assert entries[0].url == "https://github.com/test/repo1"
    assert entries[1].ref == "v1.0.0"
    path.unlink()


def test_acquisition_and_inspection_flow() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        pool_dir = Path(tmpdir) / "pool"
        manifest_path = pool_dir / "source.jsonl"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            '{"url": "https://github.com/test/smoke", "group": "official-libraries"}\n'
        )

        with (
            patch("pool_harness.runner.acquire_repository") as mock_acquire,
            patch("pool_harness.runner.inspect_repository") as mock_inspect,
            patch("pool_harness.runner.count_repository_stats") as mock_stats,
        ):
            mock_stats.return_value = {
                "file_count": 42,
                "byte_count": 10240,
                "file_type_counts": {".ts": 20, ".tsx": 22},
            }

            source_snapshot = pool_dir / "sources" / "official-libraries" / "test_001"
            source_snapshot.mkdir(parents=True, exist_ok=True)
            (source_snapshot / "LICENSE").write_text("MIT\n", encoding="utf-8")

            mock_acquire.return_value = RepoManifest(
                internal_id="test_001",
                url="https://github.com/test/smoke",
                org="test",
                repo_name="smoke",
                group="official-libraries",
                commit_sha="abc123def456",
                source_path=str(source_snapshot),
            )
            mock_inspect.return_value = {
                "package_manager": "npm",
                "workspace_type": None,
                "frameworks": ["react"],
                "component_systems": [],
                "scripts": {"build": "vite build"},
                "engines": {"node": ">=18"},
                "license_files": ["LICENSE"],
                "declared_license": "MIT",
            }

            manifests = run_pool_acquisition(manifest_path, pool_dir)

            assert len(manifests) == 1
            m = manifests[0]
            assert m.internal_id == "test_001"
            assert m.package_manager == "npm"
            assert m.detected_frameworks == ["react"]
            assert m.required_node_version == ">=18"
            assert m.file_count == 42
            assert m.byte_count == 10240

            saved = json.loads(
                (pool_dir / "manifests" / "repositories" / "test_001.json").read_text()
            )
            assert saved["state"] == "acquired"
            assert saved["declared_license"] == "MIT"


def test_failed_acquisition_records_error_state() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        pool_dir = Path(tmpdir) / "pool"
        manifest_path = pool_dir / "source.jsonl"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            '{"url": "https://github.com/test/broken", "group": "real-applications"}\n'
        )

        with patch(
            "pool_harness.runner.acquire_repository", side_effect=RuntimeError("Network timeout")
        ):
            manifests = run_pool_acquisition(manifest_path, pool_dir)

            assert len(manifests) == 1
            m = manifests[0]
            assert m.state == RepoState.UNSUPPORTED
            assert "Network timeout" in m.error_summary

            saved = json.loads(
                (pool_dir / "manifests" / "repositories" / f"{m.internal_id}.json").read_text()
            )
            assert saved["state"] == "unsupported"


def test_load_existing_manifests(tmp_path: Path) -> None:
    """Verify existing manifests are loaded for resumable execution."""
    manifests_dir = tmp_path / "manifests" / "repositories"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    manifest_data = {
        "internal_id": "existing_001",
        "url": "https://github.com/test/existing",
        "org": "test",
        "repo_name": "existing",
        "group": "official-libraries",
        "commit_sha": "def456",
        "state": "acquired",
        "file_count": 10,
        "byte_count": 500,
    }
    (manifests_dir / "existing_001.json").write_text(json.dumps(manifest_data))

    existing = load_existing_manifests(tmp_path)
    assert len(existing) == 1
    assert "https://github.com/test/existing" in existing
    assert existing["https://github.com/test/existing"].internal_id == "existing_001"


def test_resumable_execution_skips_existing(tmp_path: Path) -> None:
    """Verify run_pool_acquisition skips URLs that already have manifests."""
    pool_dir = tmp_path / "pool"
    manifest_path = pool_dir / "source.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        '{"url": "https://github.com/test/skip", "group": "official-libraries"}\n'
    )

    # Pre-populate an existing manifest
    manifests_dir = pool_dir / "manifests" / "repositories"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    existing_data = {
        "internal_id": "skip_001",
        "url": "https://github.com/test/skip",
        "org": "test",
        "repo_name": "skip",
        "group": "official-libraries",
        "commit_sha": "abc123",
        "state": "acquired",
        "file_count": 5,
        "byte_count": 100,
    }
    (manifests_dir / "skip_001.json").write_text(json.dumps(existing_data))

    with patch("pool_harness.runner.acquire_repository") as mock_acquire:
        manifests = run_pool_acquisition(manifest_path, pool_dir)

        # Should not call acquire_repository because it's already processed
        mock_acquire.assert_not_called()
        assert len(manifests) == 1
        assert manifests[0].internal_id == "skip_001"


def test_write_pool_manifest(tmp_path: Path) -> None:
    """Verify unified pool manifest aggregates repository data correctly."""
    manifests_dir = tmp_path / "manifests" / "repositories"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    repo1 = {
        "internal_id": "r1",
        "url": "https://github.com/test/r1",
        "org": "test",
        "repo_name": "r1",
        "commit_sha": "a" * 40,
        "group": "official-libraries",
        "state": "acquired",
        "file_count": 10,
        "byte_count": 1000,
        "token_count": 500,
    }
    repo2 = {
        "internal_id": "r2",
        "url": "https://github.com/test/r2",
        "org": "test",
        "repo_name": "r2",
        "commit_sha": "b" * 40,
        "group": "real-applications",
        "state": "build_failed",
        "file_count": 20,
        "byte_count": 2000,
        "token_count": 0,
    }

    (manifests_dir / "r1.json").write_text(json.dumps(repo1))
    (manifests_dir / "r2.json").write_text(json.dumps(repo2))

    pool_manifest = write_pool_manifest(tmp_path)

    assert pool_manifest["total_repositories"] == 2
    assert pool_manifest["total_files"] == 30
    assert pool_manifest["total_bytes"] == 3000
    assert pool_manifest["state_distribution"]["acquired"] == 1
    assert pool_manifest["state_distribution"]["build_failed"] == 1
    assert pool_manifest["group_distribution"]["official-libraries"] == 1
    assert pool_manifest["group_distribution"]["real-applications"] == 1

    assert (tmp_path / "pool-manifest.json").exists()
    saved = json.loads((tmp_path / "pool-manifest.json").read_text())
    assert saved["version"] == "1.0.0"
    assert saved["total_tokens"] == 500
    assert (tmp_path / "manifests" / "acquisition-index.jsonl").exists()


def test_malformed_existing_manifest_is_reported(tmp_path: Path) -> None:
    manifests_dir = tmp_path / "manifests" / "repositories"
    manifests_dir.mkdir(parents=True)
    bad_path = manifests_dir / "broken.json"
    bad_path.write_text("{not-json", encoding="utf-8")

    with pytest.raises(ValueError, match="malformed repository manifest"):
        load_existing_manifests(tmp_path)


def test_duplicate_source_urls_are_processed_once(tmp_path: Path) -> None:
    manifest_path = tmp_path / "sources.jsonl"
    manifest_path.write_text(
        '{"url": "https://github.com/test/duplicate", "group": "official-libraries"}\n'
        '{"url": "https://github.com/test/duplicate", "group": "official-libraries"}\n',
        encoding="utf-8",
    )
    acquired = RepoManifest(
        internal_id="duplicate",
        url="https://github.com/test/duplicate",
        org="test",
        repo_name="duplicate",
        group="official-libraries",
        commit_sha="c" * 40,
    )
    inspection = {
        "package_manager": None,
        "workspace_type": None,
        "frameworks": [],
        "component_systems": [],
        "scripts": {},
        "engines": {},
        "license_files": [],
        "declared_license": None,
    }

    with (
        patch("pool_harness.runner.acquire_repository", return_value=acquired) as mock_acquire,
        patch("pool_harness.runner.inspect_repository", return_value=inspection),
    ):
        manifests = run_pool_acquisition(manifest_path, tmp_path / "pool")

    mock_acquire.assert_called_once()
    assert len(manifests) == 1


def test_disabled_source_is_not_acquired(tmp_path: Path) -> None:
    manifest_path = tmp_path / "sources.jsonl"
    manifest_path.write_text(
        '{"source_id": "disabled", "url": "https://github.com/test/disabled", '
        '"group": "official-libraries", "enabled": false}\n',
        encoding="utf-8",
    )

    with patch("pool_harness.runner.acquire_repository") as mock_acquire:
        manifests = run_pool_acquisition(manifest_path, tmp_path / "pool")

    mock_acquire.assert_not_called()
    assert manifests == []


def test_license_evidence_is_copied_outside_snapshot(tmp_path: Path) -> None:
    snapshot = tmp_path / "pool" / "sources" / "official-libraries" / "fixture"
    snapshot.mkdir(parents=True)
    (snapshot / "LICENSE").write_text("MIT evidence\n", encoding="utf-8")
    manifest = RepoManifest(
        internal_id="fixture",
        url="https://github.com/test/fixture",
        org="test",
        repo_name="fixture",
        group="official-libraries",
        commit_sha="d" * 40,
        source_path=str(snapshot),
        license_files=["LICENSE"],
    )

    evidence = record_license_evidence(tmp_path / "pool", manifest)

    assert evidence == ["licenses/repository-license-files/fixture/LICENSE"]
    assert (tmp_path / "pool" / evidence[0]).read_text(encoding="utf-8") == "MIT evidence\n"


def test_verification_summary_and_index_are_separate_from_sources(tmp_path: Path) -> None:
    manifest = RepoManifest(
        internal_id="fixture",
        url="https://github.com/test/fixture",
        org="test",
        repo_name="fixture",
        group="official-libraries",
        commit_sha="e" * 40,
        package_manager="npm",
        available_commands={"test": "vitest run"},
    )
    record = create_isolation_unavailable_record(
        plan_verification(manifest), tmp_path / "verification" / "workspace", "runtime unavailable"
    )
    record.command_results = [
        CommandResult(
            category=CommandCategory.TEST,
            argv=("npm", "run", "test"),
            started_at="2026-01-01T00:00:00+00:00",
            completed_at="2026-01-01T00:00:01+00:00",
            duration_seconds=1.0,
            exit_code=1,
            timed_out=False,
            stdout="out",
            stderr="err",
        )
    ]

    summary_path = write_verification_record(tmp_path / "pool", record)

    assert summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    log_path = tmp_path / "pool" / summary["command_results"][0]["log_path"]
    assert log_path.exists()
    assert (tmp_path / "pool" / "manifests" / "verification-index.jsonl").exists()
    assert not (tmp_path / "pool" / "sources").exists()


def test_cli_validates_catalog_and_plans_without_execution(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert pool_harness_main(["validate-catalog", str(CATALOG_PATH)]) == 0
    assert json.loads(capsys.readouterr().out) == {"sources": 18, "valid": True}

    repository_manifest = tmp_path / "repository.json"
    repository_manifest.write_text(
        json.dumps(
            RepoManifest(
                internal_id="fixture",
                url="https://github.com/test/fixture",
                org="test",
                repo_name="fixture",
                group="official-libraries",
                commit_sha="f" * 40,
                package_manager="npm",
                available_commands={"test": "vitest run"},
            ).to_dict()
        ),
        encoding="utf-8",
    )
    assert pool_harness_main(["plan-verification", str(repository_manifest)]) == 0
    planned = json.loads(capsys.readouterr().out)
    assert planned["commands"][0]["argv"] == ["npm", "install"]


def test_count_repository_stats(tmp_path: Path) -> None:
    """Verify file and byte counting skips hidden/dependency directories."""
    # Create a realistic mini-repo structure
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "index.ts").write_text("export const x = 1;")
    (tmp_path / "README.md").write_text("# Test Repo")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "dep.js").write_text("module.exports = {};")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("[core]")

    stats = count_repository_stats(tmp_path)

    assert stats["file_count"] == 2  # index.ts and README.md
    assert stats["byte_count"] == len("export const x = 1;") + len("# Test Repo")
    assert stats["file_type_counts"][".ts"] == 1
    assert stats["file_type_counts"][".md"] == 1
    assert stats["role_file_counts"]["source"] == 1
    assert stats["role_file_counts"]["documentation"] == 1
    assert stats["token_count"] is None
    assert stats["token_count_status"] == "unavailable"


class _CountingTokenizer:
    identifier = "fixture-tokenizer"
    revision = "test-revision"

    def encode(self, text: str) -> list[int]:
        return list(range(len(text.split())))


def test_count_repository_stats_records_optional_tokenizer_and_zero(tmp_path: Path) -> None:
    stats = count_repository_stats(tmp_path, tokenizer=_CountingTokenizer())

    assert stats["token_count"] == 0
    assert stats["token_count_status"] == "counted"
    assert stats["tokenizer_identifier"] == "fixture-tokenizer"
    assert stats["tokenizer_revision"] == "test-revision"
    assert sum(stats["token_counts_by_role"].values()) == 0
