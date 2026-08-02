"""Shared model primitives."""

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
        normed = x.float() * torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


class RotaryEmbedding(nn.Module):
    cos: Tensor
    sin: Tensor

    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10_000.0):
        super().__init__()
        if head_dim % 2:
            raise ValueError("RoPE head_dim must be even")
        inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        angles = torch.outer(torch.arange(max_seq_len, dtype=torch.float32), inv)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(
        self, q: Tensor, k: Tensor, position_ids: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        batch, _, length, _ = q.shape
        if position_ids is None:
            position_ids = torch.arange(length, device=q.device).expand(batch, -1)
        if position_ids.shape != (batch, length):
            raise ValueError("position_ids must have shape [batch, sequence]")
        if position_ids.numel() and (
            position_ids.min() < 0 or position_ids.max() >= self.cos.shape[0]
        ):
            raise ValueError("position_ids outside configured context")
        cos = self.cos[position_ids].to(device=q.device, dtype=q.dtype)[:, None]
        sin = self.sin[position_ids].to(device=q.device, dtype=q.dtype)[:, None]
        return _rope(q, cos, sin), _rope(k, cos, sin)


def _rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden: int, *, device: torch.device | str | None = None):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, hidden, bias=False, device=device)
        self.up_proj = nn.Linear(d_model, hidden, bias=False, device=device)
        self.down_proj = nn.Linear(hidden, d_model, bias=False, device=device)

    def forward(self, x: Tensor) -> Tensor:
        return cast(Tensor, self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


def causal_mask(length: int, attention_mask: Tensor | None, device: torch.device) -> Tensor | None:
    if attention_mask is None:
        return None
    allowed = torch.ones(length, length, dtype=torch.bool, device=device).tril()
    return allowed[None, None] & attention_mask[:, None, None, :].bool()


def explicit_causal_attention(
    q: Tensor, k: Tensor, v: Tensor, attention_mask: Tensor | None = None
) -> Tensor:
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    allowed = torch.ones(q.shape[-2], q.shape[-2], dtype=torch.bool, device=q.device).tril()
    if attention_mask is not None:
        allowed = allowed[None, None] & attention_mask[:, None, None, :].bool()
    return scores.masked_fill(~allowed, float("-inf")).softmax(dim=-1) @ v


class SelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        heads: int,
        head_dim: int,
        rope: RotaryEmbedding,
        *,
        compression: int | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.heads, self.head_dim, self.rope = heads, head_dim, rope
        self.q_proj = nn.Linear(d_model, d_model, bias=False, device=device)
        self.compression = compression
        if compression is None:
            self.k_proj = nn.Linear(d_model, d_model, bias=False, device=device)
            self.v_proj = nn.Linear(d_model, d_model, bias=False, device=device)
        else:
            self.c_proj = nn.Linear(d_model, compression, bias=False, device=device)
            self.kv_proj = nn.Linear(compression, 2 * d_model, bias=False, device=device)
        self.out_proj = nn.Linear(d_model, d_model, bias=False, device=device)

    def _heads(self, x: Tensor) -> Tensor:
        return x.view(x.shape[0], x.shape[1], self.heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        x: Tensor,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
    ) -> Tensor:
        if self.compression is None:
            k_raw, v_raw = self.k_proj(x), self.v_proj(x)
        else:
            k_raw, v_raw = self.kv_proj(self.c_proj(x)).chunk(2, dim=-1)
        q, k = self.rope(self._heads(self.q_proj(x)), self._heads(k_raw), position_ids)
        v = self._heads(v_raw)
        mask = causal_mask(x.shape[1], attention_mask, x.device)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
        flat = out.transpose(1, 2).contiguous().view_as(x)
        return cast(Tensor, self.out_proj(flat))
