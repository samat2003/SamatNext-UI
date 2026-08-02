import copy

import pytest
import torch

from samatnext_ui.modeling import DeltaNet, RotaryEmbedding


def make_delta(chunk_size: int) -> DeltaNet:
    torch.manual_seed(3)
    return DeltaNet(16, 2, 8, chunk_size, RotaryEmbedding(8, 64))


@pytest.mark.parametrize("chunk_size", [1, 2, 4, 8])
@pytest.mark.parametrize("length", [1, 3, 7, 16, 17])
def test_sequential_chunk_output_and_state_fp32(chunk_size: int, length: int) -> None:
    module = make_delta(chunk_size)
    x = torch.randn(2, length, 16)
    mask = torch.ones(2, length, dtype=torch.bool)
    if length > 2:
        mask[1, -2:] = False
    sequential, sequential_state = module.sequential(x, mask)
    chunked, chunked_state = module.chunk_parallel(x, mask)
    assert sequential_state.dtype == chunked_state.dtype == torch.float32
    torch.testing.assert_close(chunked, sequential, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(chunked_state, sequential_state, atol=1e-5, rtol=1e-5)


def test_gate_is_input_conditioned_and_has_finite_gradients() -> None:
    module = make_delta(4)
    first = torch.zeros(2, 5, 16)
    second = torch.ones(2, 5, 16)
    assert not torch.equal(module.gate(first), module.gate(second))
    output, _ = module.chunk_parallel(torch.randn(2, 5, 16, requires_grad=True))
    output.square().mean().backward()
    assert module.gate_proj.weight.grad is not None
    assert module.gate_proj.bias.grad is not None
    assert torch.isfinite(module.gate_proj.weight.grad).all()
    assert torch.isfinite(module.gate_proj.bias.grad).all()


def test_chunk_and_sequential_gradient_equivalence() -> None:
    chunked, sequential = make_delta(4), make_delta(4)
    sequential.load_state_dict(copy.deepcopy(chunked.state_dict()))
    first = torch.randn(2, 7, 16, requires_grad=True)
    second = first.detach().clone().requires_grad_(True)
    upstream = torch.randn_like(first)
    (chunked.chunk_parallel(first)[0] * upstream).sum().backward()
    (sequential.sequential(second)[0] * upstream).sum().backward()
    torch.testing.assert_close(first.grad, second.grad, atol=1e-5, rtol=1e-5)
    for left, right in zip(chunked.parameters(), sequential.parameters(), strict=True):
        assert left.grad is not None and right.grad is not None
        torch.testing.assert_close(left.grad, right.grad, atol=1e-5, rtol=1e-5)


def test_bf16_output_and_fp32_state_equivalence() -> None:
    module = make_delta(4)
    x = torch.randn(1, 7, 16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        sequential, sequential_state = module.sequential(x)
        chunked, chunked_state = module.chunk_parallel(x)
    assert sequential_state.dtype == chunked_state.dtype == torch.float32
    torch.testing.assert_close(chunked, sequential, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(chunked_state, sequential_state, atol=5e-2, rtol=5e-2)


def test_padding_does_not_update_state() -> None:
    module = make_delta(4)
    x = torch.randn(1, 6, 16)
    mask = torch.tensor([[True, True, True, False, False, False]])
    _, padded = module.chunk_parallel(x, mask)
    _, prefix = module.chunk_parallel(x[:, :3])
    torch.testing.assert_close(padded, prefix)
