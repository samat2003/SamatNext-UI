"""Memory-bounded exact vocabulary cross-entropy."""

from __future__ import annotations

import torch
from torch import Tensor


def streamed_cross_entropy(
    hidden: Tensor,
    weight: Tensor,
    targets: Tensor,
    *,
    chunk_size: int,
    ignore_index: int = -100,
) -> Tensor:
    """Compute exact CE without materializing the full vocabulary logits."""
    if hidden.shape[:-1] != targets.shape:
        raise ValueError("targets must match hidden leading dimensions")
    flat_hidden = hidden.reshape(-1, hidden.shape[-1])
    flat_targets = targets.reshape(-1)
    valid = flat_targets.ne(ignore_index)
    if valid.any() and (
        (flat_targets[valid] < 0).any() or (flat_targets[valid] >= weight.shape[0]).any()
    ):
        raise ValueError("target outside vocabulary")

    log_partition: Tensor | None = None
    target_logits = flat_hidden.new_zeros(flat_targets.shape)
    safe_targets = flat_targets.clamp(min=0)
    for start in range(0, weight.shape[0], chunk_size):
        stop = min(start + chunk_size, weight.shape[0])
        logits = flat_hidden @ weight[start:stop].t()
        chunk_lse = torch.logsumexp(logits, dim=-1)
        log_partition = (
            chunk_lse if log_partition is None else torch.logaddexp(log_partition, chunk_lse)
        )
        belongs = valid & safe_targets.ge(start) & safe_targets.lt(stop)
        local = (safe_targets - start).clamp(min=0, max=stop - start - 1)
        target_logits = target_logits + torch.where(
            belongs, logits.gather(1, local[:, None]).squeeze(1), 0.0
        )
    if log_partition is None:
        raise ValueError("weight vocabulary cannot be empty")
    losses = log_partition - target_logits
    if not valid.any():
        return losses.sum() * 0.0 + torch.full((), float("nan"), device=hidden.device)
    return losses[valid].mean()
