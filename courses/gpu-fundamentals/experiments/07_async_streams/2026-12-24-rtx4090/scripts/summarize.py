#!/usr/bin/env python3
"""Summarize Lab 07 stream measurements and compare sequential vs concurrent."""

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
        sequential = measurements["sequential_device"]["median_ms"]
        independent = measurements["independent_streams_device"]["median_ms"]
        rows.append(
            {
                "workload": data["profile"],
                "matrix_width": measurements["matrix_width"],
                "seed": data["seed"],
                "sequential_median_ms": sequential,
                "independent_median_ms": independent,
                "independent_over_sequential": round(independent / sequential, 3),
                "host_enqueue_median_ms": measurements["host_enqueue_median_ms"],
                "run_id": data["run_id"],
            }
        )
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["workload"], row["matrix_width"])].append(row)
    summary = []
    for (workload, width), values in sorted(grouped.items()):
        sequential = stats.median(row["sequential_median_ms"] for row in values)
        independent = stats.median(row["independent_median_ms"] for row in values)
        summary.append(
            {
                "workload": workload,
                "matrix_width": width,
                "runs": len(values),
                "sequential_median_ms": round(sequential, 4),
                "independent_median_ms": round(independent, 4),
                "independent_over_sequential": round(independent / sequential, 3),
                "host_enqueue_median_ms": round(
                    stats.median(row["host_enqueue_median_ms"] for row in values), 4
                ),
            }
        )
    return summary


def chart(summary: list[dict]) -> None:
    labels = [f"{row['workload']}\n({row['matrix_width']})" for row in summary]
    sequential = [row["sequential_median_ms"] for row in summary]
    independent = [row["independent_median_ms"] for row in summary]
    ratio = [row["independent_over_sequential"] for row in summary]

    fig, (device_ax, ratio_ax) = plt.subplots(
        1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [2.2, 1]}
    )
    x = range(len(summary))
    device_ax.bar([i - 0.18 for i in x], sequential, width=0.36, label="sequential", color="#1260AC")
    device_ax.bar(
        [i + 0.18 for i in x],
        independent,
        width=0.36,
        label="independent streams",
        color="#CA5521",
    )
    device_ax.set_yscale("log")
    device_ax.set_xticks(list(x), labels)
    device_ax.set_ylabel("Device time (ms, median of 3 seeds)")
    device_ax.set_title("Lab 07: sequential vs independent streams")
    device_ax.grid(True, axis="y", which="both", alpha=0.25)
    device_ax.legend(frameon=False)

    ratio_ax.bar(list(x), ratio, color="#00856C")
    ratio_ax.axhline(1.0, color="#526579", linestyle="--", linewidth=1)
    ratio_ax.set_xticks(list(x), labels)
    ratio_ax.set_ylabel("independent / sequential")
    ratio_ax.set_title("Relative device time")
    ratio_ax.grid(True, axis="y", alpha=0.25)
    ratio_ax.text(1.0, 1.5, "1.0 = no speedup", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(HERE / "streams.png", dpi=170)
    plt.close(fig)


def main() -> None:
    baseline = rows_for(RAW / "baseline")
    sweep = rows_for(RAW / "sweep")
    summary = summarize(sweep)
    fields = [
        "workload",
        "matrix_width",
        "seed",
        "sequential_median_ms",
        "independent_median_ms",
        "independent_over_sequential",
        "host_enqueue_median_ms",
        "run_id",
    ]
    write_csv("baseline.csv", baseline, fields)
    write_csv("summary.csv", summary, [
        "workload",
        "matrix_width",
        "runs",
        "sequential_median_ms",
        "independent_median_ms",
        "independent_over_sequential",
        "host_enqueue_median_ms",
    ])
    chart(summary)
    print("Wrote Lab 07 summaries and chart")


if __name__ == "__main__":
    main()
