#!/usr/bin/env python3
"""Summarize the Lab 03 size sweep and plot bandwidth vs transfer size."""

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
MODES = [
    "pageable_blocking",
    "pageable_nonblocking",
    "pinned_blocking",
    "pinned_nonblocking",
]


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def write_csv(name: str, rows: list[dict], fieldnames: list[str]) -> None:
    with (HERE / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(directory: Path) -> list[dict]:
    by_size_mode = defaultdict(list)
    for path in sorted(directory.glob("*.json")):
        data = load(path)
        size = data["measurements"]["size_mib"]
        for row in data["measurements"]["modes"]:
            by_size_mode[(size, row["mode"])].append(row)
    rows = []
    for (size, mode), values in sorted(by_size_mode.items()):
        bandwidths = [row["effective_gib_per_s"] for row in values]
        rows.append(
            {
                "size_mib": size,
                "mode": mode,
                "runs": len(values),
                "median_ms": round(stats.median(row["median_ms"] for row in values), 4),
                "median_gib_per_s": round(stats.median(bandwidths), 2),
                "min_gib_per_s": round(min(bandwidths), 2),
                "max_gib_per_s": round(max(bandwidths), 2),
            }
        )
    return rows


def chart(rows: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for mode, color, marker in zip(
        MODES, ["#1260AC", "#5EA6D6", "#00856C", "#CA5521"], ["o", "s", "^", "D"]
    ):
        selected = sorted(
            (row for row in rows if row["mode"] == mode), key=lambda row: row["size_mib"]
        )
        ax.plot(
            [row["size_mib"] for row in selected],
            [row["median_gib_per_s"] for row in selected],
            label=mode,
            color=color,
            marker=marker,
        )
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Transfer size (MiB)")
    ax.set_ylabel("Effective bandwidth (GiB/s, median of 3 seeds)")
    ax.set_title("RTX 4090 Lab 03: host-to-device copy bandwidth")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(HERE / "transfer.png", dpi=170)
    plt.close(fig)


def main() -> None:
    sweep = summarize(RAW / "sweep")
    baseline = summarize(RAW / "baseline")
    fields = [
        "size_mib",
        "mode",
        "runs",
        "median_ms",
        "median_gib_per_s",
        "min_gib_per_s",
        "max_gib_per_s",
    ]
    write_csv("size_sweep.csv", sweep, fields)
    write_csv("baseline.csv", baseline, fields)
    chart(sweep)
    print("Wrote Lab 03 summaries and chart")


if __name__ == "__main__":
    main()
