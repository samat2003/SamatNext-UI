import json
import subprocess
import sys

import pytest

from samatnext_ui.config import (
    ModelConfig,
    hybrid_config,
    smoke_hybrid_config,
    smoke_transformer_config,
    transformer_config,
)
from samatnext_ui.modeling import DeltaBlock, HybridCausalLM, TransformerCausalLM


def test_configuration_validation_and_official_values() -> None:
    hybrid, transformer = hybrid_config(), transformer_config()
    assert hybrid.vocab_size == transformer.vocab_size == 24_000
    assert (hybrid.ffn_dim, hybrid.max_seq_len, hybrid.chunk_size) == (3968, 2048, 128)
    assert transformer.ffn_dim == 4056
    with pytest.raises(ValueError, match="d_model"):
        ModelConfig(model_type="hybrid", d_model=31)


def test_tied_embeddings_and_strict_alternation() -> None:
    model = HybridCausalLM(hybrid_config(), device="meta")
    baseline = TransformerCausalLM(transformer_config(), device="meta")
    assert model.lm_head.weight is model.token_embeddings.weight
    assert baseline.lm_head.weight is baseline.token_embeddings.weight
    assert sum(isinstance(layer, DeltaBlock) for layer in model.layers) == 12
    assert all(isinstance(model.layers[i], DeltaBlock) == (i % 2 == 0) for i in range(24))


def test_exact_official_and_smoke_parameter_reports() -> None:
    output = subprocess.run(
        [sys.executable, "scripts/count_parameters.py"], check=True, text=True, capture_output=True
    ).stdout
    report = json.loads(output)
    assert report["hybrid"]["unique_parameters"] == 424_342_720
    assert report["transformer"]["unique_parameters"] == 424_330_240
    assert (
        report["hybrid"]["unique_parameters"]
        - report["transformer"]["unique_parameters"]
        == 12_480
    )
    for entry in report.values():
        assert set(entry) == {
            "model_type",
            "total_parameters",
            "trainable_parameters",
            "unique_parameters",
            "embedding_parameters",
            "sequence_mixer_parameters",
            "ffn_parameters",
            "normalization_parameters",
            "tied_weight_aliases",
        }
    left = report["smoke_hybrid"]["unique_parameters"]
    right = report["smoke_transformer"]["unique_parameters"]
    assert left == 58_984 and right == 59_168
    assert abs(left - right) / ((left + right) / 2) <= 0.005
    assert smoke_hybrid_config().ffn_dim != smoke_transformer_config().ffn_dim
