#!/usr/bin/env python3
"""Render the four Lab 07 extension width-sweep figures."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
    )
    return parser.parse_args()


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def setup_axis(ax: plt.Axes, widths: list[int], title: str, ylabel: str) -> None:
    ax.set_xscale("log", base=2)
    ax.set_xticks(widths)
    ax.set_xticklabels([str(width) for width in widths])
    ax.set_xlabel("weight width W in x(64,W) @ weight(W,W)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.minorticks_off()


def main() -> None:
    args = parse_args()
    results = args.out_root / "results"
    plots = args.out_root / "plots"
    plots.mkdir(parents=True, exist_ok=True)

    sweep = load_csv(results / "matmul_width_sweep.csv")
    profiles = load_csv(results / "profile_matmul_metrics.csv")
    sweep_by_width = {int(row["width"]): row for row in sweep}
    profile_by_width = {int(row["width"]): row for row in profiles}
    widths = sorted(set(sweep_by_width) & set(profile_by_width))

    latency = [float(sweep_by_width[width]["median_ms"]) for width in widths]
    p90 = [float(sweep_by_width[width]["p90_ms"]) for width in widths]
    tflops = [float(sweep_by_width[width]["effective_tflops"]) for width in widths]
    cube_mac = [100.0 * float(profile_by_width[width]["cube_mac_ratio_median"]) for width in widths]
    cube_util = [float(profile_by_width[width]["cube_utilization_pct_median"]) for width in widths]
    mte1 = [100.0 * float(profile_by_width[width]["mte1_ratio_median"]) for width in widths]
    mte2 = [100.0 * float(profile_by_width[width]["mte2_ratio_median"]) for width in widths]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(widths, latency, marker="o", label="median")
    ax.plot(widths, p90, marker="s", linestyle="--", label="p90")
    setup_axis(ax, widths, "BF16 MatMul latency vs width (no profiler)", "Event time (ms)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots / "matmul_latency.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(widths, tflops, marker="o", color="#2a7f62")
    ax.set_yscale("log")
    setup_axis(ax, widths, "Effective BF16 MatMul TFLOPS vs width", "Effective TFLOPS (log scale)")
    fig.tight_layout()
    fig.savefig(plots / "matmul_effective_tflops.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(widths, cube_mac, marker="o", label="Cube MAC pipe ratio (aic_mac_ratio)")
    ax.plot(widths, cube_util, marker="s", linestyle="--", label="cube_utilization(%)")
    setup_axis(ax, widths, "Cube metrics vs width (PipeUtilization)", "Percent")
    ax.set_ylim(0, 105)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots / "cube_pipe_metrics.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(widths, mte1, marker="o", label="AIC MTE1 pipe ratio")
    ax.plot(widths, mte2, marker="s", linestyle="--", label="AIC MTE2 pipe ratio")
    setup_axis(ax, widths, "MTE1/MTE2 pipe ratios vs width (MatMul)", "Percent")
    ax.set_ylim(0, 105)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots / "mte_pipe_metrics.png", dpi=170)
    plt.close(fig)

    print(f"wrote plots to {plots}")


if __name__ == "__main__":
    main()
