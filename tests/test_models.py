import inspect

import pytest
import torch

from samatnext_ui.config import smoke_hybrid_config, smoke_transformer_config
from samatnext_ui.modeling import HybridCausalLM, TransformerCausalLM
from samatnext_ui.outputs import CausalLMOutput

EXPECTED_PARAMETERS = [
    "self",
    "input_ids",
    "labels",
    "attention_mask",
    "position_ids",
    "use_streamed_loss",
    "return_logits",
]


def test_public_api_signature_and_output_fields() -> None:
    assert list(inspect.signature(HybridCausalLM.forward).parameters) == EXPECTED_PARAMETERS
    assert list(CausalLMOutput.__dataclass_fields__) == [
        "logits",
        "loss",
        "hidden_states",
        "recurrent_state",
    ]


@pytest.mark.parametrize(
    ("config", "model_class"),
    (
        (smoke_hybrid_config(), HybridCausalLM),
        (smoke_transformer_config(), TransformerCausalLM),
    ),
)
def test_forward_streamed_and_full_loss(config, model_class: type) -> None:
    torch.manual_seed(5)
    model = model_class(config).eval()
    inputs = torch.randint(0, 512, (2, 9))
    labels = inputs.clone()
    streamed = model(inputs, labels=labels, use_streamed_loss=True)
    full = model(inputs, labels=labels, use_streamed_loss=False, return_logits=False)
    assert streamed.logits is not None and streamed.hidden_states.shape == (2, 9, 32)
    assert full.logits is None and streamed.loss is not None and full.loss is not None
    torch.testing.assert_close(streamed.loss, full.loss, atol=1e-6, rtol=1e-6)


def test_position_ids_and_recurrent_state() -> None:
    model = HybridCausalLM(smoke_hybrid_config()).eval()
    inputs = torch.randint(0, 512, (1, 7))
    default = model(inputs)
    explicit = model(inputs, position_ids=torch.arange(7)[None])
    assert default.logits is not None and explicit.logits is not None
    torch.testing.assert_close(default.logits, explicit.logits)
    assert isinstance(default.recurrent_state, tuple) and len(default.recurrent_state) == 2
    assert all(state.shape == (1, 4, 8, 8) for state in default.recurrent_state)


@pytest.mark.parametrize(
    ("config", "model_class"),
    (
        (smoke_hybrid_config(), HybridCausalLM),
        (smoke_transformer_config(), TransformerCausalLM),
    ),
)
def test_model_causality_and_validation(config, model_class: type) -> None:
    model = model_class(config).eval()
    first = torch.randint(0, 512, (1, 8))
    second = first.clone()
    second[:, 5:] = torch.randint(0, 512, (1, 3))
    left, right = model(first).logits, model(second).logits
    assert left is not None and right is not None
    torch.testing.assert_close(left[:, :5], right[:, :5], atol=2e-6, rtol=2e-5)
    with pytest.raises(ValueError):
        model(first[:, None])
