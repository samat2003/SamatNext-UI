import pytest
import torch
from torch.nn import functional as F

from samatnext_ui.losses import streamed_cross_entropy


def reference(hidden: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(
        (hidden[:, :-1].float() @ weight.float().t()).reshape(-1, weight.shape[0]),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )


@pytest.mark.parametrize("block_vocab", [1, 4, 7, 32])
def test_streamed_ce_scalar_and_gradient_agreement(block_vocab: int) -> None:
    torch.manual_seed(4)
    hidden = torch.randn(2, 6, 7, requires_grad=True)
    weight = torch.randn(13, 7, requires_grad=True)
    labels = torch.tensor([[0, 3, -100, 12, 4, 2], [8, 2, 1, 9, -100, 6]])
    ref_hidden = hidden.detach().clone().requires_grad_(True)
    ref_weight = weight.detach().clone().requires_grad_(True)
    actual = streamed_cross_entropy(hidden, labels, output_weight=weight, block_vocab=block_vocab)
    expected = reference(ref_hidden, ref_weight, labels)
    actual.backward()
    expected.backward()
    assert abs(float((actual - expected).detach())) <= 1e-6
    assert hidden.grad is not None and ref_hidden.grad is not None
    assert weight.grad is not None and ref_weight.grad is not None
    assert float((hidden.grad - ref_hidden.grad).abs().max()) <= 1e-5
    assert float((weight.grad - ref_weight.grad).abs().max()) <= 1e-5


def test_ignored_and_all_ignored_labels() -> None:
    hidden = torch.randn(2, 4, 5, requires_grad=True)
    weight = torch.randn(11, 5, requires_grad=True)
    labels = torch.full((2, 4), -100)
    loss = streamed_cross_entropy(hidden, labels, output_weight=weight, block_vocab=3)
    assert loss.item() == 0.0 and loss.requires_grad
    loss.backward()
    assert hidden.grad is not None and hidden.grad.abs().sum() == 0
    assert weight.grad is not None and weight.grad.abs().sum() == 0


def test_exactly_one_causal_shift() -> None:
    hidden = torch.tensor([[[8.0, 0.0], [0.0, 8.0], [8.0, 0.0]]])
    weight = torch.eye(2)
    good = torch.tensor([[1, 0, 1]])
    wrong = torch.tensor([[0, 1, 0]])
    assert streamed_cross_entropy(hidden, good, output_weight=weight, block_vocab=1) < 1e-3
    assert streamed_cross_entropy(hidden, wrong, output_weight=weight, block_vocab=1) > 7


def test_bf16_forward_and_validation() -> None:
    hidden = torch.randn(2, 5, 8, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(17, 8, dtype=torch.bfloat16, requires_grad=True)
    labels = torch.randint(0, 17, (2, 5))
    loss = streamed_cross_entropy(hidden, labels, output_weight=weight, block_vocab=6)
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    with pytest.raises(ValueError):
        streamed_cross_entropy(hidden, labels[:, :-1], output_weight=weight)


def test_tied_embedding_output_weight_receives_finite_gradient() -> None:
    embedding = torch.nn.Embedding(19, 6)
    input_ids = torch.randint(0, 19, (2, 5))
    labels = input_ids.clone()
    loss = streamed_cross_entropy(
        embedding(input_ids), labels, output_weight=embedding.weight, block_vocab=7
    )
    loss.backward()
    assert embedding.weight.grad is not None
    assert torch.isfinite(embedding.weight.grad).all()
