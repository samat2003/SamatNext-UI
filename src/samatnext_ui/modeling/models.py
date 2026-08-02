"""Shared causal-LM API and both official architectures."""

from __future__ import annotations

from contextlib import nullcontext
from typing import cast

import torch
from torch import Tensor, nn

from samatnext_ui.config import ModelConfig
from samatnext_ui.losses import full_causal_cross_entropy, streamed_cross_entropy
from samatnext_ui.modeling.deltanet import DeltaNet
from samatnext_ui.modeling.layers import RMSNorm, RotaryEmbedding, SelfAttention, SwiGLU
from samatnext_ui.outputs import CausalLMOutput


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig, rope: RotaryEmbedding, *, device: str | None = None):
        super().__init__()
        self.mixer_norm = RMSNorm(config.d_model, config.rms_norm_eps, device=device)
        self.mixer = SelfAttention(
            config.d_model, config.num_heads, config.head_dim, rope, device=device
        )
        self.ffn_norm = RMSNorm(config.d_model, config.rms_norm_eps, device=device)
        self.ffn = SwiGLU(config.d_model, config.ffn_dim, device=device)

    def forward(
        self, x: Tensor, attention_mask: Tensor | None, position_ids: Tensor | None
    ) -> tuple[Tensor, None]:
        x = x + self.mixer(self.mixer_norm(x), attention_mask, position_ids)
        return cast(Tensor, x + self.ffn(self.ffn_norm(x))), None


class CompressedAttentionBlock(nn.Module):
    def __init__(self, config: ModelConfig, rope: RotaryEmbedding, *, device: str | None = None):
        super().__init__()
        self.mixer_norm = RMSNorm(config.d_model, config.rms_norm_eps, device=device)
        self.mixer = SelfAttention(
            config.d_model,
            config.num_heads,
            config.head_dim,
            rope,
            compression=config.kv_compression_dim,
            device=device,
        )
        self.ffn_norm = RMSNorm(config.d_model, config.rms_norm_eps, device=device)
        self.ffn = SwiGLU(config.d_model, config.ffn_dim, device=device)

    def forward(
        self, x: Tensor, attention_mask: Tensor | None, position_ids: Tensor | None
    ) -> tuple[Tensor, None]:
        x = x + self.mixer(self.mixer_norm(x), attention_mask, position_ids)
        return cast(Tensor, x + self.ffn(self.ffn_norm(x))), None


class DeltaBlock(nn.Module):
    def __init__(self, config: ModelConfig, rope: RotaryEmbedding, *, device: str | None = None):
        super().__init__()
        self.mixer_norm = RMSNorm(config.d_model, config.rms_norm_eps, device=device)
        self.mixer = DeltaNet(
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
        self, x: Tensor, attention_mask: Tensor | None, position_ids: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        normalized = self.mixer_norm(x)
        update, state = self.mixer(normalized, attention_mask, position_ids)
        x = x + update
        return cast(Tensor, x + self.ffn(self.ffn_norm(x))), state


class BaseCausalLM(nn.Module):
    def __init__(self, config: ModelConfig, *, device: str | None = None):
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
                nn.init.normal_(module.weight, std=self.config.initializer_std)
                if isinstance(module, nn.Linear) and module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: Tensor,
        *,
        labels: Tensor | None = None,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        use_streamed_loss: bool = True,
        return_logits: bool = True,
    ) -> CausalLMOutput:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if input_ids.shape[1] > self.config.max_seq_len:
            raise ValueError("sequence exceeds max_sequence_length")
        if attention_mask is not None and attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must have shape [batch, sequence]")
        if position_ids is not None and position_ids.shape != input_ids.shape:
            raise ValueError("position_ids must have shape [batch, sequence]")
        if labels is not None and labels.shape != input_ids.shape:
            raise ValueError("labels must have shape [batch, sequence]")

        hidden = self.token_embeddings(input_ids)
        states: list[Tensor] = []
        for layer in self.layers:
            hidden, state = layer(hidden, attention_mask, position_ids)
            if state is not None:
                states.append(state)
        hidden = self.final_norm(hidden)
        logits = self.lm_head(hidden) if return_logits else None
        loss = None
        if labels is not None:
            loss = (
                streamed_cross_entropy(
                    hidden,
                    labels,
                    output_weight=self.token_embeddings.weight,
                    block_vocab=self.config.ce_chunk_size,
                )
                if use_streamed_loss
                else full_causal_cross_entropy(hidden, labels, self.token_embeddings.weight)
            )
        recurrent_state: object | None = tuple(states) if states else None
        return CausalLMOutput(logits, loss, hidden, recurrent_state)


class HybridCausalLM(BaseCausalLM):
    def __init__(self, config: ModelConfig, *, device: str | None = None):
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
    def __init__(self, config: ModelConfig, *, device: str | None = None):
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
