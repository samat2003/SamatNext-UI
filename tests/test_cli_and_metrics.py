import json

from samatnext_ui.cli import main
from samatnext_ui.metrics import METRICS, evaluate_metrics


def test_production_cli_requires_manifest(capsys) -> None:
    assert main(["--model", "hybrid", "--steps", "1"]) == 2
    assert "--data-manifest is required" in capsys.readouterr().err


def test_cli_rejects_manifest_and_synthetic_together(tmp_path, capsys) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"shards": []}), encoding="utf-8")
    result = main(
        ["--model", "transformer", "--data-manifest", str(manifest), "--allow-synthetic-smoke"]
    )
    assert result == 2
    assert "not both" in capsys.readouterr().err


def test_design_consistency_metric_registry() -> None:
    assert {"valid_json_graph", "balanced_ui_tags"} <= METRICS.keys()
    text = '<ui_prompt>x</ui_prompt><ui_graph>{"nodes":[],"edges":[]}</ui_graph>'
    assert evaluate_metrics([text]) == {"valid_json_graph": 1.0, "balanced_ui_tags": 1.0}
