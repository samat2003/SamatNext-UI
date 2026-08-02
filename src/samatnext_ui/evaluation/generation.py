"""Exception-safe deterministic greedy generation."""

from __future__ import annotations

import torch
from torch import Tensor

from samatnext_ui.modeling import BaseCausalLM


@torch.no_grad()
def greedy_generate(
    model: BaseCausalLM,
    input_ids: Tensor,
    max_new_tokens: int,
    *,
    eos_id: int | None = None,
) -> Tensor:
    if input_ids.ndim != 2:
        raise ValueError("input_ids must have shape [batch, sequence]")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens cannot be negative")
    if input_ids.shape[1] > model.config.max_seq_len:
        raise ValueError("prompt exceeds maximum context length")
    was_training = model.training
    model.eval()
    try:
        result = input_ids.clone()
        for _ in range(max_new_tokens):
            if result.shape[1] >= model.config.max_seq_len:
                break
            output = model(result, return_logits=True)
            if output.logits is None:
                raise RuntimeError("generation requires logits")
            next_token = output.logits[:, -1].argmax(dim=-1, keepdim=True)
            result = torch.cat((result, next_token), dim=1)
            if eos_id is not None and bool(next_token.eq(eos_id).all()):
                break
        return result
    finally:
        model.train(was_training)
