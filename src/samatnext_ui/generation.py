"""Deterministic decoding."""

from __future__ import annotations

import torch
from torch import Tensor

from samatnext_ui.models import BaseCausalLM


@torch.no_grad()
def greedy_generate(
    model: BaseCausalLM, input_ids: Tensor, max_new_tokens: int, *, eos_id: int | None = None
) -> Tensor:
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens cannot be negative")
    was_training = model.training
    model.eval()
    result = input_ids.clone()
    for _ in range(max_new_tokens):
        output = model(result, return_logits=True, deltanet_mode="sequential")
        if output.logits is None:
            raise RuntimeError("generation requires logits")
        next_token = output.logits[:, -1].argmax(dim=-1, keepdim=True)
        result = torch.cat((result, next_token), dim=1)
        if eos_id is not None and next_token.eq(eos_id).all():
            break
    model.train(was_training)
    return result
