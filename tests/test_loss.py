import pytest
import torch
from torch.nn import functional as F

from samatnext_ui.loss import streamed_cross_entropy


def test_streamed_ce_matches_full_loss_and_gradients() -> None:
    torch.manual_seed(4)
    hidden = torch.randn(2, 5, 7, dtype=torch.float64, requires_grad=True)
    weight = torch.randn(13, 7, dtype=torch.float64, requires_grad=True)
    targets = torch.tensor([[0, 3, -100, 12, 4], [8, 2, 1, 9, -100]])
    ref_hidden = hidden.detach().clone().requires_grad_(True)
    ref_weight = weight.detach().clone().requires_grad_(True)
    actual = streamed_cross_entropy(hidden, weight, targets, chunk_size=4)
    expected = F.cross_entropy(
        (ref_hidden @ ref_weight.t()).reshape(-1, 13), targets.flatten(), ignore_index=-100
    )
    actual.backward()
    expected.backward()
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(hidden.grad, ref_hidden.grad, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(weight.grad, ref_weight.grad, atol=1e-12, rtol=1e-12)


def test_streamed_ce_rejects_bad_shapes_and_targets() -> None:
    hidden = torch.randn(2, 3, 4)
    weight = torch.randn(5, 4)
    with pytest.raises(ValueError):
        streamed_cross_entropy(hidden, weight, torch.zeros(2, 2, dtype=torch.long), chunk_size=2)
    with pytest.raises(ValueError):
        streamed_cross_entropy(hidden, weight, torch.full((2, 3), 5), chunk_size=2)
