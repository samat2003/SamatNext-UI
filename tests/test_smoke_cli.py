import json
import subprocess
import sys

import pytest


def test_smoke_cli_persists_complete_artifacts(tmp_path) -> None:
    output = tmp_path / "hybrid"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/run_smoke.py",
            "--model",
            "hybrid",
            "--steps",
            "1",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--output",
            str(output),
            "--retain-evidence",
        ],
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    assert {path.name for path in output.iterdir()} == {
        "report.json",
        "telemetry-summary.json",
        "generated-example.json",
        "environment.json",
    }
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert report["checkpoint"]["logits_exact"]
    assert report["generation"]["deterministic"] and report["generation"]["parseable"]
    assert report["convergence"]["applicable"] is False
    assert report["convergence"]["passed"] is False
    assert report["dataset"]["training_examples"] == 4096
    assert report["dataset"]["validation_examples"] == 512
    assert report["dataset"]["target_only_labels"] is True
    assert report["heldout_validation_loss"] > 0
    generated = json.loads((output / "generated-example.json").read_text(encoding="utf-8"))
    assert generated["generated"].startswith("<user>")
    assert generated["target"] not in generated["generated"].split("<assistant>", 1)[0]
    assert report["metrics"]["schema_validity"]["value"] == 1.0
    assert report["scientific_evidence"] is False


@pytest.mark.parametrize(
    "failure",
    ("nan-loss", "nonfinite-gradient", "checkpoint", "unparseable", "convergence"),
)
def test_smoke_cli_returns_nonzero_for_required_failures(tmp_path, failure: str) -> None:
    output = tmp_path / failure
    steps = "100" if failure == "convergence" else "1"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/run_smoke.py",
            "--model",
            "transformer",
            "--steps",
            steps,
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--output",
            str(output),
            "--retain-evidence",
            "--failure-injection",
            failure,
        ],
        text=True,
        capture_output=True,
    )
    assert result.returncode != 0
    if failure in {"checkpoint", "unparseable", "convergence"}:
        report = json.loads((output / "report.json").read_text(encoding="utf-8"))
        if failure == "checkpoint":
            assert report["checkpoint"]["logits_exact"] is False
        elif failure == "unparseable":
            assert report["generation"]["parseable"] is False
        else:
            assert report["convergence"] == {
                "applicable": True,
                "passed": False,
                "ratio": 1.0,
                "steps_1_10_mean": 1.0,
                "steps_91_100_mean": 1.0,
                "threshold": 0.8,
            }
