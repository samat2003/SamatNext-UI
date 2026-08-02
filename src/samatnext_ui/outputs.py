"""Shared public model outputs."""

from dataclasses import dataclass

from torch import Tensor


@dataclass
class CausalLMOutput:
    logits: Tensor | None
    loss: Tensor | None
    hidden_states: Tensor | None
    recurrent_state: object | None
