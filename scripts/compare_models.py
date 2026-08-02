#!/usr/bin/env python3
"""Create a factual comparison from two completed smoke reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hybrid", type=Path, required=True)
    parser.add_argument("--transformer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    hybrid = json.loads(args.hybrid.read_text(encoding="utf-8"))
    transformer = json.loads(args.transformer.read_text(encoding="utf-8"))
    lines = [
        "# Smoke implementation comparison",
        "",
        "These synthetic smoke results validate implementation only; "
        "they are not scientific evidence.",
        "",
        "| Model | Parameters | Final loss | Convergence ratio | Gate passed |",
        "|---|---:|---:|---:|:---:|",
    ]
    for name, report in (("hybrid", hybrid), ("transformer", transformer)):
        gate = report["convergence"]
        lines.append(
            f"| {name} | {report['parameter_count']} | {report['final_loss']:.6f} | "
            f"{gate['ratio']:.6f} | {gate['passed']} |"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
