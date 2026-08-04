from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from pool_harness.models import RepoManifest, RepoState
from pool_harness.runner import (
    load_existing_manifests,
    load_source_manifest,
    run_pool_acquisition,
    write_pool_manifest,
)
from pool_harness.statistics import count_repository_stats


def test_load_source_manifest_jsonl() -> None:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        f.write(
            '{"url": "https://github.com/test/repo1", '
            '"group": "official-libraries"}\n'
        )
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

            mock_acquire.return_value = RepoManifest(
                internal_id="test_001",
                url="https://github.com/test/smoke",
                org="test",
                repo_name="smoke",
                group="official-libraries",
                commit_sha="abc123def456",
                source_path=str(pool_dir / "sources" / "official-libraries" / "test_001"),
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
    
    repo1 = {"internal_id": "r1", "url": "https://github.com/test/r1", "group": "official-libraries", "state": "acquired", "file_count": 10, "byte_count": 1000, "token_count": 500}
    repo2 = {"internal_id": "r2", "url": "https://github.com/test/r2", "group": "real-applications", "state": "build_failed", "file_count": 20, "byte_count": 2000, "token_count": 0}
    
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
    
    repo1 = {"internal_id": "r1", "url": "https://github.com/test/r1", "group": "official-libraries", "state": "acquired", "file_count": 10, "byte_count": 1000, "token_count": 500}
    repo2 = {"internal_id": "r2", "url": "https://github.com/test/r2", "group": "real-applications", "state": "build_failed", "file_count": 20, "byte_count": 2000, "token_count": 0}
    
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
