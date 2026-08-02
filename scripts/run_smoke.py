#!/usr/bin/env python3
"""Run an explicitly synthetic, implementation-only smoke training job."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from samatnext_ui.cli import main as train_main


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("hybrid", "transformer"), required=True)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="samatnext-ui-smoke-") as directory:
        telemetry = Path(directory) / "telemetry.jsonl"
        return train_main(
            [
                "--model",
                args.model,
                "--allow-synthetic-smoke",
                "--steps",
                str(args.steps),
                "--sequence-length",
                "32",
                "--device",
                args.device,
                "--dtype",
                args.dtype,
                "--telemetry",
                str(telemetry),
            ]
        )


if __name__ == "__main__":
    raise SystemExit(main())
