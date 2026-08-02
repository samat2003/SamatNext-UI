"""Official Hybrid and dense Transformer causal language models."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Literal, cast

import torch
from torch import Tensor, nn

from samatnext_ui.config import ModelConfig
from samatnext_ui.deltanet import DeltaNet
from samatnext_ui.layers import (
    CausalSelfAttention,
    CompressedAttention,
    RMSNorm,
    RotaryEmbedding,
    SwiGLU,
)
from samatnext_ui.loss import streamed_cross_entropy
from samatnext_ui.outputs import CausalLMOutput


class TransformerBlock(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        rope: RotaryEmbedding,
        *,
        device: torch.device | str | None = None,
    ):
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, config.rms_norm_eps, device=device)
        self.attention = CausalSelfAttention(
            config.d_model, config.num_heads, config.head_dim, rope, device=device
        )
        self.ffn_norm = RMSNorm(config.d_model, config.rms_norm_eps, device=device)
        self.ffn = SwiGLU(config.d_model, config.ffn_dim, device=device)

    def forward(
        self, x: Tensor, attention_mask: Tensor | None = None, *, deltanet_mode: str = "chunk"
    ) -> Tensor:
        del deltanet_mode
        x = x + self.attention(self.attn_norm(x), attention_mask)
        return cast(Tensor, x + self.ffn(self.ffn_norm(x)))


class DeltaBlock(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        rope: RotaryEmbedding,
        *,
        device: torch.device | str | None = None,
    ):
        super().__init__()
        self.delta_norm = RMSNorm(config.d_model, config.rms_norm_eps, device=device)
        self.delta = DeltaNet(
            config.d_model,
            config.num_heads,
            config.head_dim,
            config.chunk_size,
            rope,
            device=device,
        )
        self.ffn_norm = RMSNorm(config.d_model, config.rms_norm_eps, device=device)
        self.ffn = SwiGLU(config.d_model, config.ffn_dim, device=device)

    def forward(
        self, x: Tensor, attention_mask: Tensor | None = None, *, deltanet_mode: str = "chunk"
    ) -> Tensor:
        x = x + self.delta(self.delta_norm(x), attention_mask, mode=deltanet_mode)
        return cast(Tensor, x + self.ffn(self.ffn_norm(x)))


class CompressedAttentionBlock(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        rope: RotaryEmbedding,
        *,
        device: torch.device | str | None = None,
    ):
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, config.rms_norm_eps, device=device)
        self.attention = CompressedAttention(
            config.d_model,
            config.num_heads,
            config.head_dim,
            config.kv_compression_dim,
            rope,
            device=device,
        )
        self.ffn_norm = RMSNorm(config.d_model, config.rms_norm_eps, device=device)
        self.ffn = SwiGLU(config.d_model, config.ffn_dim, device=device)

    def forward(
        self, x: Tensor, attention_mask: Tensor | None = None, *, deltanet_mode: str = "chunk"
    ) -> Tensor:
        del deltanet_mode
        x = x + self.attention(self.attn_norm(x), attention_mask)
        return cast(Tensor, x + self.ffn(self.ffn_norm(x)))


class BaseCausalLM(nn.Module):
    config: ModelConfig

    def __init__(self, config: ModelConfig, *, device: torch.device | str | None = None):
        super().__init__()
        self.config = config
        self.token_embeddings = nn.Embedding(config.vocab_size, config.d_model, device=device)
        self.layers = nn.ModuleList()
        self.final_norm = RMSNorm(config.d_model, config.rms_norm_eps, device=device)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False, device=device)
        self.lm_head.weight = self.token_embeddings.weight

    def _initialize(self) -> None:
        if self.token_embeddings.weight.is_meta:
            return
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_std)
                if isinstance(module, nn.Linear) and module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: Tensor,
        *,
        labels: Tensor | None = None,
        attention_mask: Tensor | None = None,
        return_logits: bool = True,
        return_hidden_states: bool = False,
        deltanet_mode: Literal["chunk", "sequential"] = "chunk",
    ) -> CausalLMOutput:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if input_ids.shape[1] > self.config.max_seq_len:
            raise ValueError("sequence exceeds max_seq_len")
        hidden = self.token_embeddings(input_ids)
        for layer in self.layers:
            hidden = layer(hidden, attention_mask, deltanet_mode=deltanet_mode)
        hidden = self.final_norm(hidden)
        logits = self.lm_head(hidden) if return_logits else None
        loss = None
        if labels is not None:
            loss = streamed_cross_entropy(
                hidden, self.lm_head.weight, labels, chunk_size=self.config.ce_chunk_size
            )
        return CausalLMOutput(loss, logits, hidden if return_hidden_states else None)


class HybridCausalLM(BaseCausalLM):
    def __init__(self, config: ModelConfig, *, device: torch.device | str | None = None):
        if config.model_type != "hybrid":
            raise ValueError("HybridCausalLM requires a hybrid config")
        super().__init__(config, device=device)
        context = torch.device(device) if device is not None else nullcontext()
        with context:
            rope = RotaryEmbedding(config.head_dim, config.max_seq_len, config.rope_theta)
        self.layers.extend(
            DeltaBlock(config, rope, device=device)
            if index % 2 == 0
            else CompressedAttentionBlock(config, rope, device=device)
            for index in range(config.num_layers)
        )
        self._initialize()


class TransformerCausalLM(BaseCausalLM):
    def __init__(self, config: ModelConfig, *, device: torch.device | str | None = None):
        if config.model_type != "transformer":
            raise ValueError("TransformerCausalLM requires a transformer config")
        super().__init__(config, device=device)
        context = torch.device(device) if device is not None else nullcontext()
        with context:
            rope = RotaryEmbedding(config.head_dim, config.max_seq_len, config.rope_theta)
        self.layers.extend(
            TransformerBlock(config, rope, device=device) for _ in range(config.num_layers)
        )
        self._initialize()
