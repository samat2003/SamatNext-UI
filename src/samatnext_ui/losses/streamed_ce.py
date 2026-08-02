"""Exact memory-bounded causal vocabulary cross-entropy."""

from __future__ import annotations

from typing import Any, cast

import torch
from torch import Tensor
from torch.nn import functional as F


def _shift_valid(hidden_states: Tensor, labels: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    if hidden_states.ndim != 3 or labels.ndim != 2:
        raise ValueError("hidden_states must be [B,T,D] and labels must be [B,T]")
    if hidden_states.shape[:2] != labels.shape:
        raise ValueError("labels must align with hidden_states before causal shifting")
    shifted_hidden = hidden_states[:, :-1].reshape(-1, hidden_states.shape[-1])
    shifted_targets = labels[:, 1:].reshape(-1)
    valid = shifted_targets.ne(-100)
    return shifted_hidden, shifted_targets, valid


class _StreamedCE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, hidden: Tensor, weight: Tensor, targets: Tensor, block_vocab: int
    ) -> Tensor:
        hidden_fp32, weight_fp32 = hidden.float(), weight.float()
        target_logits = (hidden_fp32 * weight_fp32.index_select(0, targets)).sum(dim=-1)
        global_lse: Tensor | None = None
        for start in range(0, weight.shape[0], block_vocab):
            logits = hidden_fp32 @ weight_fp32[start : start + block_vocab].t()
            block_lse = torch.logsumexp(logits, dim=-1)
            global_lse = block_lse if global_lse is None else torch.logaddexp(global_lse, block_lse)
        if global_lse is None:
            raise ValueError("output vocabulary cannot be empty")
        ctx.save_for_backward(hidden, weight, targets, global_lse)
        ctx.block_vocab = block_vocab
        return (global_lse - target_logits).mean()

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor, Tensor, None, None]:
        hidden, weight, targets, global_lse = ctx.saved_tensors
        block_vocab = int(ctx.block_vocab)
        hidden_fp32, weight_fp32 = hidden.float(), weight.float()
        count = hidden.shape[0]
        grad_hidden = torch.zeros_like(hidden_fp32)
        grad_weight = torch.zeros_like(weight_fp32)
        for start in range(0, weight.shape[0], block_vocab):
            stop = min(start + block_vocab, weight.shape[0])
            block = weight_fp32[start:stop]
            logits = hidden_fp32 @ block.t()
            grad_logits = torch.exp(logits - global_lse[:, None]) / count
            belongs = targets.ge(start) & targets.lt(stop)
            if belongs.any():
                rows = torch.nonzero(belongs, as_tuple=False).squeeze(1)
                grad_logits[rows, targets[rows] - start] -= 1.0 / count
            grad_hidden += grad_logits @ block
            grad_weight[start:stop] = grad_logits.t() @ hidden_fp32
        scale = grad_output.float()
        return (
            (grad_hidden * scale).to(hidden.dtype),
            (grad_weight * scale).to(weight.dtype),
            None,
            None,
        )


def streamed_cross_entropy(
    hidden_states: Tensor,
    labels: Tensor,
    *,
    output_weight: Tensor,
    block_vocab: int = 4096,
) -> Tensor:
    """Apply one causal shift and stream exact CE with recomputed block gradients."""
    if block_vocab <= 0:
        raise ValueError("block_vocab must be positive")
    hidden, targets, valid = _shift_valid(hidden_states, labels)
    if not valid.any():
        return hidden_states.sum().float() * 0.0 + output_weight.sum().float() * 0.0
    targets = targets[valid]
    if (targets < 0).any() or (targets >= output_weight.shape[0]).any():
        raise ValueError("target outside vocabulary")
    return cast(
        Tensor,
        _StreamedCE.apply(  # type: ignore[no-untyped-call]
            hidden[valid], output_weight, targets, block_vocab
        ),
    )


def full_causal_cross_entropy(
    hidden_states: Tensor, labels: Tensor, output_weight: Tensor
) -> Tensor:
    """Reference full-logit causal CE using the same single shift."""
    hidden, targets, valid = _shift_valid(hidden_states, labels)
    if not valid.any():
        return hidden_states.sum().float() * 0.0 + output_weight.sum().float() * 0.0
    logits = hidden[valid].float() @ output_weight.float().t()
    return F.cross_entropy(logits, targets[valid])
