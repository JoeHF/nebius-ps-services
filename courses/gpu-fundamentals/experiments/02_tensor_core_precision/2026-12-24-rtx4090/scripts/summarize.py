#!/usr/bin/env python3
"""Summarize Lab 02 raw results and produce the size/stress charts."""

from __future__ import annotations

import csv
import json
import statistics as stats
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt

HERE = Path(__file__).resolve().parent.parent
RAW = HERE / "raw"
MODE_ORDER = ["fp32_highest", "tf32_high", "fp16", "bf16"]


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def write_csv(name: str, rows: list[dict], fieldnames: list[str]) -> None:
    with (HERE / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def size_rows() -> list[dict]:
    by_size_mode = defaultdict(list)
    for path in sorted((RAW / "baseline").glob("*.json")) + sorted(
        (RAW / "sweep").glob("*.json")
    ):
        data = load(path)
        size = data["measurements"]["matrix_size"]
        for row in data["measurements"]["modes"]:
            by_size_mode[(size, row["mode"])].append(row)
    rows = []
    for (size, mode), values in sorted(by_size_mode.items()):
        rows.append(
            {
                "matrix_size": size,
                "mode": mode,
                "runs": len(values),
                "median_ms": round(
                    stats.median(v["timing"]["median_ms"] for v in values), 4
                ),
                "median_tflops": round(
                    stats.median(v["achieved_tflops"] for v in values), 2
                ),
                "median_relative_l2_error": stats.median(
                    v["relative_l2_error"] for v in values
                ),
            }
        )
    return rows


def order_rows() -> list[dict]:
    rows = []
    for order in ["forward", "reverse"]:
        for path in sorted((RAW / "order" / order).glob("*.json")):
            data = load(path)
            for row in data["measurements"]["modes"]:
                rows.append(
                    {
                        "order": order,
                        "matrix_size": data["measurements"]["matrix_size"],
                        "seed": data["seed"],
                        "mode": row["mode"],
                        "median_ms": row["timing"]["median_ms"],
                        "achieved_tflops": row["achieved_tflops"],
                        "relative_l2_error": row["relative_l2_error"],
                        "run_id": data["run_id"],
                    }
                )
    return rows


def stress_rows() -> list[dict]:
    path = next((RAW / "stress").glob("*.json"))
    data = load(path)
    rows = []
    for case in data["measurements"]["cases"]:
        for mode in case["modes"]:
            rows.append(
                {
                    "case": case["case"],
                    "scale": "" if case["scale"] is None else case["scale"],
                    "mode": mode["mode"],
                    "input_inf_count": mode["input_inf_count"],
                    "output_finite": mode["output_finite"],
                    "output_inf_count": mode["output_inf_count"],
                    "relative_l2_error": (
                        "" if mode["relative_l2_error"] is None else mode["relative_l2_error"]
                    ),
                    "max_abs_error": (
                        "" if mode["max_abs_error"] is None else mode["max_abs_error"]
                    ),
                }
            )
    return rows


def cpu_rows() -> list[dict]:
    path = next((RAW / "cpu-gpu").glob("*.json"))
    return load(path)["measurements"]["sizes"]


def precision_rows() -> list[dict]:
    path = next((RAW / "precision").glob("*.json"))
    rows = []
    for setting in load(path)["measurements"]["settings"]:
        rows.append(
            {
                "setting": setting["setting"],
                "allow_tf32": setting["allow_tf32"],
                "median_ms": setting["timing"]["median_ms"],
                "relative_l2_error": setting["relative_l2_error"],
            }
        )
    return rows


def sustained_rows() -> list[dict]:
    path = next((RAW / "sustained").glob("*.json"))
    data = load(path)
    return [
        {
            "matrix_size": data["measurements"]["matrix_size"],
            "seed": data["seed"],
            "mode": row["mode"],
            "median_ms": row["timing"]["median_ms"],
            "achieved_tflops": row["achieved_tflops"],
            "relative_l2_error": row["relative_l2_error"],
        }
        for row in data["measurements"]["modes"]
    ]


def chart_size(rows: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for mode, color, marker in zip(
        MODE_ORDER, ["#1260AC", "#00856C", "#CA5521", "#7B4DAF"], ["o", "s", "^", "D"]
    ):
        selected = sorted(
            (row for row in rows if row["mode"] == mode), key=lambda row: row["matrix_size"]
        )
        ax.plot(
            [row["matrix_size"] for row in selected],
            [row["median_tflops"] for row in selected],
            label=mode,
            color=color,
            marker=marker,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Matrix dimension (square GEMM)")
    ax.set_ylabel("Achieved TFLOP/s (median)")
    ax.set_title("RTX 4090 Lab 02: precision-mode throughput vs matrix size")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(HERE / "size_sweep.png", dpi=170)
    plt.close(fig)


def chart_stress(rows: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for mode, color, marker in zip(
        ["tf32_high", "bf16", "fp16"], ["#00856C", "#7B4DAF", "#CA5521"], ["s", "D", "^"]
    ):
        selected = [
            row
            for row in rows
            if row["mode"] == mode
            and row["scale"] != ""
            and row["relative_l2_error"] != ""
        ]
        selected.sort(key=lambda row: float(row["scale"]))
        ax.plot(
            [float(row["scale"]) for row in selected],
            [float(row["relative_l2_error"]) for row in selected],
            label=mode,
            color=color,
            marker=marker,
        )
    ax.axhline(0.1, color="#526579", linestyle="--", linewidth=1)
    ax.text(1.5e-6, 0.11, "0.1 teaching tolerance", color="#526579", fontsize=9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Input scale")
    ax.set_ylabel("Relative L2 error against FP32 reference")
    ax.set_title("RTX 4090 Lab 02: numerical stress (finite outputs only)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(HERE / "stress.png", dpi=170)
    plt.close(fig)


def main() -> None:
    size = size_rows()
    order = order_rows()
    stress = stress_rows()
    cpu = cpu_rows()
    precision = precision_rows()
    sustained = sustained_rows()

    write_csv(
        "size_sweep.csv",
        size,
        ["matrix_size", "mode", "runs", "median_ms", "median_tflops", "median_relative_l2_error"],
    )
    write_csv(
        "order_seeds.csv",
        order,
        ["order", "matrix_size", "seed", "mode", "median_ms", "achieved_tflops", "relative_l2_error", "run_id"],
    )
    write_csv(
        "stress_summary.csv",
        stress,
        ["case", "scale", "mode", "input_inf_count", "output_finite", "output_inf_count", "relative_l2_error", "max_abs_error"],
    )
    write_csv(
        "cpu_reference.csv",
        cpu,
        ["matrix_size", "torch_equal", "allclose_default", "max_abs_error", "relative_l2_error"],
    )
    write_csv(
        "precision_modes.csv",
        precision,
        ["setting", "allow_tf32", "median_ms", "relative_l2_error"],
    )
    write_csv(
        "sustained.csv",
        sustained,
        ["matrix_size", "seed", "mode", "median_ms", "achieved_tflops", "relative_l2_error"],
    )
    chart_size(size)
    chart_stress(stress)
    print("Wrote summaries and charts")


if __name__ == "__main__":
    main()
