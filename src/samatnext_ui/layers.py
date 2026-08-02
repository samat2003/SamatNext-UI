"""Compatibility exports for shared layers."""

from samatnext_ui.modeling.layers import (
    RMSNorm,
    RotaryEmbedding,
    SelfAttention,
    SwiGLU,
    explicit_causal_attention,
)

CausalSelfAttention = SelfAttention
CompressedAttention = SelfAttention

__all__ = [
    "CausalSelfAttention",
    "CompressedAttention",
    "RMSNorm",
    "RotaryEmbedding",
    "SelfAttention",
    "SwiGLU",
    "explicit_causal_attention",
]
