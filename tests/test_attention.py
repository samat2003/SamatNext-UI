import torch
from torch.nn import functional as F

from samatnext_ui.layers import CausalSelfAttention, RotaryEmbedding, explicit_causal_attention


def test_sdpa_matches_explicit_attention() -> None:
    torch.manual_seed(1)
    q = torch.randn(2, 3, 7, 4)
    k = torch.randn(2, 3, 7, 4)
    v = torch.randn(2, 3, 7, 4)
    actual = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    expected = explicit_causal_attention(q, k, v)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


def test_attention_is_causal_with_padding_mask() -> None:
    torch.manual_seed(2)
    attention = CausalSelfAttention(8, 2, 4, RotaryEmbedding(4, 16))
    x = torch.randn(1, 6, 8)
    changed = x.clone()
    changed[:, 4:] += 100
    mask = torch.tensor([[True, True, True, True, False, False]])
    torch.testing.assert_close(attention(x, mask)[:, :4], attention(changed, mask)[:, :4])


def test_explicit_attention_mask_hides_padding() -> None:
    q = k = torch.ones(1, 1, 3, 2)
    v = torch.tensor([[[[1.0, 1.0], [3.0, 3.0], [100.0, 100.0]]]])
    out = explicit_causal_attention(q, k, v, torch.tensor([[True, True, False]]))
    torch.testing.assert_close(out[0, 0, 2], torch.tensor([2.0, 2.0]))
