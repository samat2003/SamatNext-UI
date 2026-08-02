import pytest
import torch

from samatnext_ui.config import tiny_config
from samatnext_ui.models import HybridCausalLM, TransformerCausalLM


@pytest.mark.parametrize(
    ("kind", "model_class"), (("hybrid", HybridCausalLM), ("transformer", TransformerCausalLM))
)
def test_both_model_forward_modes(kind: str, model_class: type) -> None:
    torch.manual_seed(5)
    model = model_class(tiny_config(kind))
    inputs = torch.randint(0, 257, (2, 9))
    labels = torch.randint(0, 257, (2, 9))
    output = model(inputs, labels=labels, return_hidden_states=True)
    assert output.logits is not None and output.logits.shape == (2, 9, 257)
    assert output.loss is not None and torch.isfinite(output.loss)
    assert output.hidden_states is not None and output.hidden_states.shape == (2, 9, 32)
    loss_only = model(inputs, labels=labels, return_logits=False)
    assert loss_only.logits is None and loss_only.loss is not None


def test_hybrid_sequential_and_chunk_model_logits_match() -> None:
    torch.manual_seed(6)
    model = HybridCausalLM(tiny_config("hybrid")).eval()
    inputs = torch.randint(0, 257, (1, 7))
    chunk = model(inputs, deltanet_mode="chunk").logits
    sequential = model(inputs, deltanet_mode="sequential").logits
    assert chunk is not None and sequential is not None
    torch.testing.assert_close(chunk, sequential, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize(
    ("kind", "model_class"), (("hybrid", HybridCausalLM), ("transformer", TransformerCausalLM))
)
def test_model_causality(kind: str, model_class: type) -> None:
    model = model_class(tiny_config(kind)).eval()
    first = torch.randint(0, 257, (1, 8))
    second = first.clone()
    second[:, 5:] = torch.randint(0, 257, (1, 3))
    left = model(first, deltanet_mode="sequential").logits
    right = model(second, deltanet_mode="sequential").logits
    assert left is not None and right is not None
    torch.testing.assert_close(left[:, :5], right[:, :5], atol=2e-6, rtol=2e-5)
