"""Strict dual-format training telemetry."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TextIO

TELEMETRY_FIELDS = (
    "step",
    "model_type",
    "loss",
    "gradient_norm",
    "tokens_processed",
    "tokens_per_second",
    "optimizer_step_time",
    "allocated_memory",
    "reserved_memory",
    "learning_rate",
    "finite_gradient",
    "recurrent_state_norm",
    "parameter_count",
    "config_hash",
    "git_commit_sha",
    "device",
    "dtype",
)


@dataclass(frozen=True)
class TelemetryRecord:
    step: int
    model_type: str
    loss: float
    gradient_norm: float
    tokens_processed: int
    tokens_per_second: float
    optimizer_step_time: float
    allocated_memory: int | None
    reserved_memory: int | None
    learning_rate: float
    finite_gradient: bool
    recurrent_state_norm: float | None
    parameter_count: int
    config_hash: str
    git_commit_sha: str
    device: str
    dtype: str


class TelemetryWriter:
    def __init__(
        self,
        jsonl: str | Path | TextIO,
        csv_path: str | Path | None = None,
    ) -> None:
        self._owns_json = isinstance(jsonl, (str, Path))
        if isinstance(jsonl, (str, Path)):
            self._json: TextIO = Path(jsonl).open("w", encoding="utf-8")  # noqa: SIM115
        else:
            self._json = jsonl
        self._csv_handle: TextIO | None = None
        self._csv: csv.DictWriter[str] | None = None
        if csv_path is not None:
            self._csv_handle = Path(csv_path).open("w", encoding="utf-8", newline="")  # noqa: SIM115
            self._csv = csv.DictWriter(self._csv_handle, fieldnames=list(TELEMETRY_FIELDS))
            self._csv.writeheader()

    def write(self, record: TelemetryRecord) -> None:
        row = asdict(record)
        if tuple(row) != TELEMETRY_FIELDS:
            raise ValueError("telemetry record does not match strict schema")
        self._json.write(json.dumps(row, sort_keys=True) + "\n")
        self._json.flush()
        if self._csv is not None and self._csv_handle is not None:
            self._csv.writerow(row)
            self._csv_handle.flush()

    def close(self) -> None:
        if self._owns_json:
            self._json.close()
        if self._csv_handle is not None:
            self._csv_handle.close()
