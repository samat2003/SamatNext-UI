"""Shared deterministic trainer and JSONL telemetry."""

from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TextIO

import torch

from samatnext_ui.data import PackedBatch
from samatnext_ui.models import BaseCausalLM


def seed_everything(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)


@dataclass(frozen=True)
class TelemetryRecord:
    schema_version: int
    model_type: str
    step: int
    loss: float
    perplexity: float
    tokens: int
    elapsed_seconds: float
    tokens_per_second: float
    device: str
    dtype: str


class TelemetryWriter:
    def __init__(self, destination: str | Path | TextIO):
        self._owned = isinstance(destination, (str, Path))
        if isinstance(destination, (str, Path)):
            self._handle: TextIO = Path(destination).open("w", encoding="utf-8")  # noqa: SIM115
        else:
            self._handle = destination

    def write(self, record: TelemetryRecord) -> None:
        self._handle.write(json.dumps(asdict(record), sort_keys=True) + "\n")
        self._handle.flush()

    def close(self) -> None:
        if self._owned:
            self._handle.close()


class Trainer:
    def __init__(
        self,
        model: BaseCausalLM,
        *,
        learning_rate: float = 3e-4,
        weight_decay: float = 0.1,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
        telemetry: TelemetryWriter | None = None,
    ) -> None:
        self.model = model.to(device)
        self.device = torch.device(device)
        self.dtype = dtype
        self.telemetry = telemetry
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )

    def train(self, batch: PackedBatch, steps: int) -> list[float]:
        if steps <= 0:
            raise ValueError("steps must be positive")
        inputs = batch.input_ids.to(self.device)
        labels = batch.labels.to(self.device)
        mask = batch.attention_mask.to(self.device)
        losses: list[float] = []
        started = time.perf_counter()
        device_type = self.device.type
        autocast_enabled = self.dtype != torch.float32
        autocast_dtype = self.dtype if autocast_enabled else torch.bfloat16
        self.model.train()
        cumulative_tokens = 0
        for step in range(1, steps + 1):
            row = (step - 1) % inputs.shape[0]
            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device_type, dtype=autocast_dtype, enabled=autocast_enabled
            ):
                output = self.model(
                    inputs[row : row + 1],
                    labels=labels[row : row + 1],
                    attention_mask=mask[row : row + 1],
                    return_logits=False,
                )
            if output.loss is None:
                raise RuntimeError("training forward did not return loss")
            output.loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            loss = float(output.loss.detach())
            losses.append(loss)
            elapsed = time.perf_counter() - started
            cumulative_tokens += int(mask[row].sum())
            if self.telemetry is not None:
                self.telemetry.write(
                    TelemetryRecord(
                        schema_version=1,
                        model_type=self.model.config.model_type,
                        step=step,
                        loss=loss,
                        perplexity=math.exp(min(loss, 20.0)),
                        tokens=cumulative_tokens,
                        elapsed_seconds=elapsed,
                        tokens_per_second=cumulative_tokens / max(elapsed, 1e-9),
                        device=str(self.device),
                        dtype=str(self.dtype).removeprefix("torch."),
                    )
                )
        return losses
