"""Validated model configurations and official experiment constants."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

ModelKind = Literal["hybrid", "transformer"]


@dataclass(frozen=True)
class ModelConfig:
    model_type: ModelKind
    vocab_size: int = 32_000
    d_model: int = 1024
    num_layers: int = 24
    num_heads: int = 16
    head_dim: int = 64
    ffn_dim: int = 3968
    kv_compression_dim: int = 512
    max_seq_len: int = 2048
    rope_theta: float = 10_000.0
    rms_norm_eps: float = 1e-6
    chunk_size: int = 128
    ce_chunk_size: int = 4096
    initializer_std: float = 0.02

    def __post_init__(self) -> None:
        positive = (
            "vocab_size",
            "d_model",
            "num_layers",
            "num_heads",
            "head_dim",
            "ffn_dim",
            "kv_compression_dim",
            "max_seq_len",
            "chunk_size",
            "ce_chunk_size",
        )
        for name in positive:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.model_type not in ("hybrid", "transformer"):
            raise ValueError("model_type must be 'hybrid' or 'transformer'")
        if self.d_model != self.num_heads * self.head_dim:
            raise ValueError("d_model must equal num_heads * head_dim")
        if self.model_type == "hybrid" and self.num_layers % 2:
            raise ValueError("hybrid num_layers must be even for strict alternation")
        if self.d_model >= 128 and self.ffn_dim % 8:
            raise ValueError("official-scale ffn_dim must be a multiple of eight")
        if self.kv_compression_dim > self.d_model:
            raise ValueError("kv_compression_dim cannot exceed d_model")
        if self.rope_theta <= 0 or self.rms_norm_eps <= 0 or self.initializer_std <= 0:
            raise ValueError("floating-point configuration values must be positive")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def ffn_hidden_size(self) -> int:
        return self.ffn_dim

    @property
    def max_sequence_length(self) -> int:
        return self.max_seq_len

    @property
    def delta_chunk_size(self) -> int:
        return self.chunk_size


def hybrid_config(**overrides: Any) -> ModelConfig:
    values: dict[str, Any] = {
        "model_type": "hybrid",
        "ffn_dim": 3968,
        "max_seq_len": 2048,
        "chunk_size": 128,
    }
    values.update(overrides)
    return ModelConfig(**values)


def transformer_config(**overrides: Any) -> ModelConfig:
    values: dict[str, Any] = {
        "model_type": "transformer",
        "ffn_dim": 4056,
        "max_seq_len": 2048,
        "chunk_size": 128,
    }
    values.update(overrides)
    return ModelConfig(**values)


def tiny_config(model_type: ModelKind) -> ModelConfig:
    factory = hybrid_config if model_type == "hybrid" else transformer_config
    return factory(
        vocab_size=512,
        d_model=32,
        num_layers=4,
        num_heads=4,
        head_dim=8,
        ffn_dim=64 if model_type == "hybrid" else 68,
        kv_compression_dim=16,
        max_seq_len=256,
        chunk_size=4,
        ce_chunk_size=41,
    )


def smoke_hybrid_config(**overrides: Any) -> ModelConfig:
    values = tiny_config("hybrid").to_dict()
    values.update(overrides)
    return ModelConfig(**values)


def smoke_transformer_config(**overrides: Any) -> ModelConfig:
    values = tiny_config("transformer").to_dict()
    values.update(overrides)
    return ModelConfig(**values)
