#!/usr/bin/env python3
"""Summarize Lab 05 bandwidth and GEMM results and plot the two ceilings."""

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


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def write_csv(name: str, rows: list[dict], fieldnames: list[str]) -> None:
    with (HERE / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def rows_for(directory: Path) -> list[dict]:
    rows = []
    for path in sorted(directory.glob("*.json")):
        data = load(path)
        measurements = data["measurements"]
        bandwidth = measurements["bandwidth_kernel"]
        gemm = measurements["gemm"]
        rows.append(
            {
                "workload": data["profile"],
                "seed": data["seed"],
                "bandwidth_gib_s": bandwidth["estimated_gib_per_s"],
                "bandwidth_ms": bandwidth["timing"]["median_ms"],
                "gemm_tflops": gemm["achieved_tflops"],
                "gemm_ms": gemm["timing"]["median_ms"],
                "run_id": data["run_id"],
            }
        )
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["workload"]].append(row)
    summary = []
    for workload, values in sorted(grouped.items()):
        summary.append(
            {
                "workload": workload,
                "runs": len(values),
                "bandwidth_gib_s": round(
                    stats.median(row["bandwidth_gib_s"] for row in values), 2
                ),
                "bandwidth_ms": round(
                    stats.median(row["bandwidth_ms"] for row in values), 4
                ),
                "gemm_tflops": round(
                    stats.median(row["gemm_tflops"] for row in values), 2
                ),
                "gemm_ms": round(stats.median(row["gemm_ms"] for row in values), 4),
            }
        )
    return summary


def chart(summary: list[dict]) -> None:
    labels = [row["workload"] for row in summary]
    bandwidth = [row["bandwidth_gib_s"] for row in summary]
    gemm = [row["gemm_tflops"] for row in summary]

    fig, (bandwidth_ax, compute_ax) = plt.subplots(1, 2, figsize=(9.5, 4.4))
    bandwidth_ax.bar(labels, bandwidth, color="#1260AC")
    bandwidth_ax.set_ylabel("Effective bandwidth (GiB/s)")
    bandwidth_ax.set_title("Memory-oriented vector kernel")
    bandwidth_ax.grid(True, axis="y", alpha=0.25)

    compute_ax.bar(labels, gemm, color="#CA5521")
    compute_ax.set_ylabel("Achieved BF16 throughput (TFLOP/s)")
    compute_ax.set_title("Compute-oriented BF16 GEMM")
    compute_ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle("RTX 4090 Lab 05: memory-oriented vs compute-oriented work")
    fig.tight_layout()
    fig.savefig(HERE / "roofline.png", dpi=170)
    plt.close(fig)


def main() -> None:
    baseline = rows_for(RAW / "baseline")
    sweep = rows_for(RAW / "sweep")
    summary = summarize(sweep)
    baseline_fields = [
        "workload",
        "seed",
        "bandwidth_gib_s",
        "bandwidth_ms",
        "gemm_tflops",
        "gemm_ms",
        "run_id",
    ]
    write_csv("baseline.csv", baseline, baseline_fields)
    write_csv(
        "summary.csv",
        summary,
        ["workload", "runs", "bandwidth_gib_s", "bandwidth_ms", "gemm_tflops", "gemm_ms"],
    )
    chart(summary)
    print("Wrote Lab 05 summaries and chart")


if __name__ == "__main__":
    main()
