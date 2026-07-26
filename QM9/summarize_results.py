#!/usr/bin/env python3
"""Create an EGNN Table-3-style summary from all QM9 fine-tuning runs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Optional

from qm9_data import EGNN_REFERENCE_MAE, TARGET_SPECS


QM9_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=QM9_DIR / "outputs",
    )
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--markdown", type=Path, default=None)
    return parser.parse_args()


def format_metric(target: str, value: Optional[float]) -> str:
    if value is None:
        return "-"
    if target in {"gap", "homo", "lumo", "G", "H", "U", "U0"}:
        return f"{value:.1f}"
    if target == "zpve":
        return f"{value:.2f}"
    return f"{value:.3f}"


def main() -> int:
    args = parse_args()
    outputs_dir = args.outputs_dir.expanduser().resolve()
    csv_path = (
        args.csv.expanduser().resolve()
        if args.csv is not None
        else outputs_dir / "table3_results.csv"
    )
    markdown_path = (
        args.markdown.expanduser().resolve()
        if args.markdown is not None
        else outputs_dir / "table3_results.md"
    )

    ours: Dict[str, Optional[float]] = {}
    for spec in TARGET_SPECS:
        result_path = outputs_dir / spec.name / "result.json"
        if result_path.is_file():
            result = json.loads(result_path.read_text(encoding="utf-8"))
            value = result.get("best_test_mae")
            ours[spec.name] = float(value) if value is not None else None
        else:
            ours[spec.name] = None

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["model"] + [spec.name for spec in TARGET_SPECS]
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerow({"model": "Units", **{
            spec.name: spec.unit for spec in TARGET_SPECS
        }})
        writer.writerow({"model": "EGNN", **EGNN_REFERENCE_MAE})
        writer.writerow({"model": "Unified (ours)", **ours})

    headers = ["Model"] + [spec.name for spec in TARGET_SPECS]
    units = ["Units"] + [spec.unit for spec in TARGET_SPECS]
    egnn = ["EGNN"] + [
        format_metric(spec.name, EGNN_REFERENCE_MAE[spec.name])
        for spec in TARGET_SPECS
    ]
    our_row = ["Unified (ours)"] + [
        format_metric(spec.name, ours[spec.name]) for spec in TARGET_SPECS
    ]
    separator = ["---"] * len(headers)
    lines = [
        "# QM9 Mean Absolute Error",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(separator) + " |",
        "| " + " | ".join(units) + " |",
        "| " + " | ".join(egnn) + " |",
        "| " + " | ".join(our_row) + " |",
        "",
        "Unified 结果为验证集最优 epoch 对应的测试集 MAE。",
        "",
    ]
    markdown_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"CSV: {csv_path}")
    print(f"Markdown: {markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
