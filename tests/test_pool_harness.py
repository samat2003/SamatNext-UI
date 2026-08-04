from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from pool_harness.models import RepoManifest, RepoState
from pool_harness.runner import load_source_manifest, run_pool_acquisition


def test_load_source_manifest_jsonl() -> None:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        f.write('{"url": "https://github.com/test/repo1", "group": "official-libraries"}\n')
        f.write('{"url": "https://github.com/test/repo2", "group": "real-applications", "ref": "v1.0.0"}\n')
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
        manifest_path.write_text('{"url": "https://github.com/test/smoke", "group": "official-libraries"}\n')

        with patch("pool_harness.runner.acquire_repository") as mock_acquire, \
             patch("pool_harness.runner.inspect_repository") as mock_inspect:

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

            saved = json.loads((pool_dir / "manifests" / "repositories" / "test_001.json").read_text())
            assert saved["state"] == "acquired"
            assert saved["declared_license"] == "MIT"


def test_failed_acquisition_records_error_state() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        pool_dir = Path(tmpdir) / "pool"
        manifest_path = pool_dir / "source.jsonl"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text('{"url": "https://github.com/test/broken", "group": "real-applications"}\n')

        with patch("pool_harness.runner.acquire_repository", side_effect=RuntimeError("Network timeout")):
            manifests = run_pool_acquisition(manifest_path, pool_dir)

            assert len(manifests) == 1
            m = manifests[0]
            assert m.state == RepoState.UNSUPPORTED
            assert "Network timeout" in m.error_summary

            saved = json.loads((pool_dir / "manifests" / "repositories" / f"failed_{m.internal_id}.json").read_text())
            assert saved["state"] == "unsupported"
