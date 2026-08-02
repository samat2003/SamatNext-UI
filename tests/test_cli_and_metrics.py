import inspect
import json

from samatnext_ui.cli import main
from samatnext_ui.evaluation import METRICS, evaluate_metrics

REQUIRED_METRICS = {
    "parse_validity",
    "schema_validity",
    "prompt_constraint_satisfaction",
    "global_theme_consistency",
    "typography_consistency",
    "spacing_consistency",
    "animation_preset_consistency",
    "repeated_component_consistency",
    "responsive_rule_completeness",
    "section_order_correctness",
    "exact_synthetic_attribute_accuracy",
}


def test_production_cli_requires_manifest(capsys) -> None:
    assert main(["--model", "hybrid", "--steps", "1"]) == 2
    assert "--data-manifest is required" in capsys.readouterr().err


def test_cli_rejects_manifest_and_synthetic_together(tmp_path, capsys) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"shards": []}), encoding="utf-8")
    assert (
        main(
            ["--model", "transformer", "--data-manifest", str(manifest), "--allow-synthetic-smoke"]
        )
        == 2
    )
    assert "not both" in capsys.readouterr().err


def test_production_synthetic_isolation() -> None:
    production_source = inspect.getsource(
        __import__("samatnext_ui.data", fromlist=["read_manifest"])
    )
    assert "data.synthetic import" not in production_source
    production_prefix = inspect.getsource(__import__("samatnext_ui.cli", fromlist=["main"])).split(
        "if args.allow_synthetic_smoke:"
    )[0]
    assert "from samatnext_ui.data.synthetic" not in production_prefix


def test_metric_registry_and_parseable_graph() -> None:
    assert METRICS.keys() >= REQUIRED_METRICS
    graph = {"nodes": [], "edges": [], "attributes": {"theme": "dark"}}
    text = f"<design>{json.dumps(graph)}</design>"
    metrics = evaluate_metrics(text, expected_attributes={"theme": "dark"})
    assert metrics["parse_validity"]["value"] == 1.0
    assert metrics["schema_validity"]["value"] == 1.0
    assert metrics["exact_synthetic_attribute_accuracy"]["value"] == 1.0
