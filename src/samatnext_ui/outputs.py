"""Shared public model outputs."""

from dataclasses import dataclass

from torch import Tensor


@dataclass
class CausalLMOutput:
    loss: Tensor | None
    logits: Tensor | None
    hidden_states: Tensor | None = None
