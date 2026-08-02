import json
import subprocess
import sys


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
        ],
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    assert {"report.json", "telemetry.jsonl", "telemetry.csv", "checkpoint.pt"} <= {
        path.name for path in output.iterdir()
    }
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert report["checkpoint"]["logits_exact"]
    assert report["generation"]["deterministic"] and report["generation"]["parseable"]
    assert report["convergence"]["applicable"] is False
    assert report["scientific_evidence"] is False
