import json
import subprocess
import sys

import pytest

from samatnext_ui.config import ModelConfig, hybrid_config, tiny_config, transformer_config
from samatnext_ui.models import DeltaBlock, HybridCausalLM, TransformerCausalLM


def test_configuration_validation() -> None:
    with pytest.raises(ValueError, match="d_model"):
        ModelConfig(model_type="hybrid", d_model=31)
    config = tiny_config("hybrid")
    with pytest.raises(ValueError, match="even"):
        ModelConfig(**{**config.to_dict(), "num_layers": 3})
    with pytest.raises(ValueError, match="multiple"):
        transformer_config(ffn_dim=4017)


@pytest.mark.parametrize(
    ("model_class", "config"),
    ((HybridCausalLM, hybrid_config()), (TransformerCausalLM, transformer_config())),
)
def test_official_tied_embeddings(model_class: type, config: ModelConfig) -> None:
    model = model_class(config, device="meta")
    assert model.lm_head.weight is model.token_embeddings.weight


def test_hybrid_strict_alternation() -> None:
    model = HybridCausalLM(hybrid_config(), device="meta")
    assert len(model.layers) == 24
    assert sum(isinstance(layer, DeltaBlock) for layer in model.layers) == 12
    assert all(
        isinstance(model.layers[index], DeltaBlock) == (index % 2 == 0) for index in range(24)
    )


def test_exact_parameter_report() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/count_parameters.py"], check=True, text=True, capture_output=True
    )
    report = json.loads(result.stdout)
    assert report["unique_parameters"] == {
        "hybrid": 429_388_992,
        "transformer": 429_573_120,
    }
    assert report["relative_difference"] <= 0.005
    assert all(report["tied_embedding_identity"].values())
