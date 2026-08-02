import copy

import pytest
import torch

from samatnext_ui.deltanet import DeltaNet
from samatnext_ui.layers import RotaryEmbedding


def make_delta() -> DeltaNet:
    torch.manual_seed(3)
    return DeltaNet(16, 2, 8, 4, RotaryEmbedding(8, 32))


@pytest.mark.parametrize("length", [1, 4, 7, 9])
def test_sequential_chunk_output_and_final_state_equivalence(length: int) -> None:
    module = make_delta()
    x = torch.randn(2, length, 16)
    mask = torch.ones(2, length, dtype=torch.bool)
    if length > 2:
        mask[1, -2:] = False
    sequential, sequential_state = module.sequential(x, mask)
    chunked, chunked_state = module.chunk_parallel(x, mask)
    assert sequential_state.dtype == torch.float32
    torch.testing.assert_close(chunked, sequential, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(chunked_state, sequential_state, atol=2e-6, rtol=2e-5)


def test_chunk_gradients_are_finite_and_match_reference() -> None:
    chunked = make_delta()
    sequential = copy.deepcopy(chunked)
    x_chunk = torch.randn(2, 7, 16, requires_grad=True)
    x_seq = x_chunk.detach().clone().requires_grad_(True)
    upstream = torch.randn_like(x_chunk)
    (chunked.chunk_parallel(x_chunk)[0] * upstream).sum().backward()
    (sequential.sequential(x_seq)[0] * upstream).sum().backward()
    assert x_chunk.grad is not None and torch.isfinite(x_chunk.grad).all()
    torch.testing.assert_close(x_chunk.grad, x_seq.grad, atol=3e-6, rtol=3e-5)
    for first, second in zip(chunked.parameters(), sequential.parameters(), strict=True):
        assert first.grad is not None and second.grad is not None
        assert torch.isfinite(first.grad).all()
        torch.testing.assert_close(first.grad, second.grad, atol=5e-6, rtol=5e-5)


def test_padding_does_not_change_final_state() -> None:
    module = make_delta()
    x = torch.randn(1, 6, 16)
    mask = torch.tensor([[True, True, True, False, False, False]])
    _, padded_state = module.chunk_parallel(x, mask)
    _, prefix_state = module.chunk_parallel(x[:, :3])
    torch.testing.assert_close(padded_state, prefix_state)


def test_recurrent_state_remains_fp32_under_bf16_autocast() -> None:
    module = make_delta()
    x = torch.randn(1, 5, 16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output, state = module.chunk_parallel(x)
    assert output.dtype == torch.bfloat16
    assert state.dtype == torch.float32
