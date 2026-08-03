"""Architecture-neutral deterministic trainer."""

from __future__ import annotations

import math
import os
import random
import subprocess
import time
from dataclasses import dataclass

import torch

from samatnext_ui.data import PackedBatch
from samatnext_ui.modeling import BaseCausalLM
from samatnext_ui.tokenization import canonical_hash
from samatnext_ui.training.telemetry import TelemetryRecord, TelemetryWriter


def seed_everything(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)


def git_commit_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, text=True, capture_output=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def unique_parameter_count(model: torch.nn.Module) -> int:
    seen: set[int] = set()
    total = 0
    for parameter in model.parameters():
        identity = id(parameter)
        if identity not in seen:
            seen.add(identity)
            total += parameter.numel()
    return total


def recurrent_state_norm(state: object | None) -> float | None:
    if state is None:
        return None
    tensors = (
        [item for item in state if isinstance(item, torch.Tensor)]
        if isinstance(state, tuple)
        else []
    )
    if not tensors:
        return None
    squares = sum(float(tensor.detach().float().square().sum()) for tensor in tensors)
    return math.sqrt(squares)


@dataclass(frozen=True)
class TrainResult:
    losses: list[float]
    records: list[TelemetryRecord]


class Trainer:
    def __init__(
        self,
        model: BaseCausalLM,
        *,
        learning_rate: float = 3e-4,
        betas: tuple[float, float] = (0.9, 0.95),
        weight_decay: float = 0.1,
        gradient_clip: float = 1.0,
        warmup_steps: int = 10,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
        telemetry: TelemetryWriter | None = None,
        batch_size: int = 1,
    ) -> None:
        self.model = model.to(device)
        self.device, self.dtype = torch.device(device), dtype
        self.learning_rate, self.gradient_clip = learning_rate, gradient_clip
        self.warmup_steps, self.telemetry = warmup_steps, telemetry
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.batch_size = batch_size
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=learning_rate, betas=betas, weight_decay=weight_decay
        )
        self.parameter_count = unique_parameter_count(model)
        self.config_hash = canonical_hash(model.config.to_dict())
        self.git_sha = git_commit_sha()

    def _set_learning_rate(self, step: int) -> float:
        scale = min(1.0, step / max(1, self.warmup_steps))
        value = self.learning_rate * scale
        for group in self.optimizer.param_groups:
            group["lr"] = value
        return value

    def train(self, batch: PackedBatch, steps: int) -> TrainResult:
        if steps <= 0:
            raise ValueError("steps must be positive")
        inputs = batch.input_ids.to(self.device)
        labels = batch.labels.to(self.device)
        masks = batch.attention_mask.to(self.device)
        positions = batch.position_ids.to(self.device)
        autocast = self.dtype != torch.float32
        autocast_dtype = self.dtype if autocast else torch.bfloat16
        losses: list[float] = []
        records: list[TelemetryRecord] = []
        tokens_processed = 0
        started = time.perf_counter()
        self.model.train()
        for step in range(1, steps + 1):
            start = ((step - 1) * self.batch_size) % inputs.shape[0]
            indices = torch.arange(start, start + self.batch_size, device=self.device)
            indices = indices.remainder(inputs.shape[0])
            learning_rate = self._set_learning_rate(step)
            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=self.device.type, dtype=autocast_dtype, enabled=autocast
            ):
                output = self.model(
                    inputs.index_select(0, indices),
                    labels=labels.index_select(0, indices),
                    attention_mask=masks.index_select(0, indices),
                    position_ids=positions.index_select(0, indices),
                    return_logits=False,
                )
            if output.loss is None or not bool(torch.isfinite(output.loss)):
                raise FloatingPointError(f"non-finite loss at step {step}")
            output.loss.backward()
            finite_gradient = all(
                parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
                for parameter in self.model.parameters()
            )
            if not finite_gradient:
                raise FloatingPointError(f"non-finite gradient at step {step}")
            gradient_norm_tensor = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.gradient_clip
            )
            gradient_norm = float(gradient_norm_tensor)
            optimizer_started = time.perf_counter()
            self.optimizer.step()
            optimizer_time = time.perf_counter() - optimizer_started
            loss = float(output.loss.detach())
            losses.append(loss)
            predicted = labels.index_select(0, indices)[:, 1:].ne(-100)
            predicted &= masks.index_select(0, indices)[:, :-1]
            tokens_processed += int(predicted.sum())
            elapsed = time.perf_counter() - started
            if self.device.type == "cuda":
                allocated = torch.cuda.memory_allocated(self.device)
                reserved = torch.cuda.memory_reserved(self.device)
            else:
                allocated = reserved = 0
            record = TelemetryRecord(
                step=step,
                model_type=self.model.config.model_type,
                loss=loss,
                gradient_norm=gradient_norm,
                tokens_processed=tokens_processed,
                tokens_per_second=tokens_processed / max(elapsed, 1e-9),
                optimizer_step_time=optimizer_time,
                allocated_memory=allocated,
                reserved_memory=reserved,
                learning_rate=learning_rate,
                finite_gradient=finite_gradient,
                recurrent_state_norm=recurrent_state_norm(output.recurrent_state),
                parameter_count=self.parameter_count,
                config_hash=self.config_hash,
                git_commit_sha=self.git_sha,
                device=str(self.device),
                dtype=str(self.dtype).removeprefix("torch."),
            )
            records.append(record)
            if self.telemetry is not None:
                self.telemetry.write(record)
        return TrainResult(losses, records)
