"""Shared neural-network layers."""

from __future__ import annotations

import math
from typing import cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, *, device: torch.device | str | None = None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, device=device))

    def forward(self, x: Tensor) -> Tensor:
        normalized = x.float() * torch.rsqrt(
            x.float().square().mean(dim=-1, keepdim=True) + self.eps
        )
        return (normalized * self.weight.float()).to(x.dtype)


class RotaryEmbedding(nn.Module):
    cos: Tensor
    sin: Tensor

    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10_000.0):
        super().__init__()
        if head_dim % 2:
            raise ValueError("RoPE head_dim must be even")
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        angles = torch.outer(positions, inv_freq)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, q: Tensor, k: Tensor) -> tuple[Tensor, Tensor]:
        seq_len = q.shape[-2]
        if seq_len > self.cos.shape[0]:
            raise ValueError("sequence exceeds configured max_seq_len")
        cos = self.cos[:seq_len].to(device=q.device, dtype=q.dtype)[None, None]
        sin = self.sin[:seq_len].to(device=q.device, dtype=q.dtype)[None, None]
        return _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)


def _apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int, *, device: torch.device | str | None = None):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, ffn_dim, bias=False, device=device)
        self.up_proj = nn.Linear(d_model, ffn_dim, bias=False, device=device)
        self.down_proj = nn.Linear(ffn_dim, d_model, bias=False, device=device)

    def forward(self, x: Tensor) -> Tensor:
        return cast(Tensor, self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


def explicit_causal_attention(
    q: Tensor, k: Tensor, v: Tensor, mask: Tensor | None = None
) -> Tensor:
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    length = q.shape[-2]
    allowed = torch.ones(length, length, dtype=torch.bool, device=q.device).tril()
    if mask is not None:
        allowed = allowed[None, None] & mask[:, None, None, :].bool()
    scores = scores.masked_fill(~allowed, float("-inf"))
    return scores.softmax(dim=-1) @ v


class CausalSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        head_dim: int,
        rope: RotaryEmbedding,
        *,
        device: torch.device | str | None = None,
    ):
        super().__init__()
        self.num_heads, self.head_dim, self.rope = num_heads, head_dim, rope
        self.q_proj = nn.Linear(d_model, d_model, bias=False, device=device)
        self.k_proj = nn.Linear(d_model, d_model, bias=False, device=device)
        self.v_proj = nn.Linear(d_model, d_model, bias=False, device=device)
        self.out_proj = nn.Linear(d_model, d_model, bias=False, device=device)

    def _heads(self, x: Tensor) -> Tensor:
        return x.view(x.shape[0], x.shape[1], self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        q, k = self.rope(self._heads(self.q_proj(x)), self._heads(self.k_proj(x)))
        v = self._heads(self.v_proj(x))
        attn_mask = None
        if attention_mask is not None:
            causal = torch.ones(x.shape[1], x.shape[1], dtype=torch.bool, device=x.device).tril()
            attn_mask = causal[None, None] & attention_mask[:, None, None, :].bool()
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=attn_mask is None
        )
        return cast(Tensor, self.out_proj(out.transpose(1, 2).contiguous().view_as(x)))


class CompressedAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        head_dim: int,
        compression_dim: int,
        rope: RotaryEmbedding,
        *,
        device: torch.device | str | None = None,
    ):
        super().__init__()
        self.num_heads, self.head_dim, self.rope = num_heads, head_dim, rope
        self.q_proj = nn.Linear(d_model, d_model, bias=False, device=device)
        self.c_proj = nn.Linear(d_model, compression_dim, bias=False, device=device)
        self.kv_proj = nn.Linear(compression_dim, 2 * d_model, bias=False, device=device)
        self.out_proj = nn.Linear(d_model, d_model, bias=False, device=device)

    def _heads(self, x: Tensor) -> Tensor:
        return x.view(x.shape[0], x.shape[1], self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        k_raw, v_raw = self.kv_proj(self.c_proj(x)).chunk(2, dim=-1)
        q, k = self.rope(self._heads(self.q_proj(x)), self._heads(k_raw))
        v = self._heads(v_raw)
        mask = None
        if attention_mask is not None:
            causal = torch.ones(x.shape[1], x.shape[1], dtype=torch.bool, device=x.device).tril()
            mask = causal[None, None] & attention_mask[:, None, None, :].bool()
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
        return cast(Tensor, self.out_proj(out.transpose(1, 2).contiguous().view_as(x)))
