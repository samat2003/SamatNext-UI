"""Portable model and optimizer checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from samatnext_ui.models import BaseCausalLM


def save_checkpoint(
    path: str | Path,
    model: BaseCausalLM,
    optimizer: torch.optim.Optimizer | None = None,
    *,
    step: int = 0,
) -> None:
    payload: dict[str, Any] = {
        "format_version": 1,
        "config": model.config.to_dict(),
        "model": model.state_dict(),
        "step": step,
        "torch_rng_state": torch.get_rng_state(),
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    torch.save(payload, Path(path))


def load_checkpoint(
    path: str | Path, model: BaseCausalLM, optimizer: torch.optim.Optimizer | None = None
) -> int:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if payload.get("format_version") != 1 or payload.get("config") != model.config.to_dict():
        raise ValueError("checkpoint format or model configuration mismatch")
    model.load_state_dict(payload["model"])
    if optimizer is not None and "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])
    return int(payload["step"])
