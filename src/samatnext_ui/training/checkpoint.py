"""Atomic metadata-rich checkpoints."""

from __future__ import annotations

import os
import platform
import tempfile
from pathlib import Path
from typing import Any

import torch

from samatnext_ui.modeling import BaseCausalLM
from samatnext_ui.tokenization import canonical_hash
from samatnext_ui.training.trainer import git_commit_sha


def save_checkpoint(
    path: str | Path,
    model: BaseCausalLM,
    optimizer: torch.optim.Optimizer | None = None,
    *,
    step: int = 0,
    tokenizer_identity: str = "unspecified",
    tokenizer_hash: str = "unspecified",
    seeds: dict[str, int] | None = None,
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    config = model.config.to_dict()
    payload: dict[str, Any] = {
        "format_version": 2,
        "model": model.state_dict(),
        "step": step,
        "config": config,
        "config_hash": canonical_hash(config),
        "tokenizer_identity": tokenizer_identity,
        "tokenizer_hash": tokenizer_hash,
        "seeds": seeds or {},
        "git_commit_sha": git_commit_sha(),
        "environment": {
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "platform": platform.platform(),
            "cuda": torch.version.cuda,
        },
        "torch_rng_state": torch.get_rng_state(),
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def load_checkpoint(
    path: str | Path,
    model: BaseCausalLM,
    optimizer: torch.optim.Optimizer | None = None,
) -> int:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    config = model.config.to_dict()
    if payload.get("format_version") != 2:
        raise ValueError("unsupported checkpoint format")
    if payload.get("config") != config or payload.get("config_hash") != canonical_hash(config):
        raise ValueError("checkpoint configuration mismatch")
    model.load_state_dict(payload["model"])
    if optimizer is not None and "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])
    if model.lm_head.weight is not model.token_embeddings.weight:
        raise RuntimeError("checkpoint reload broke tied-weight identity")
    return int(payload["step"])
