from __future__ import annotations

import csv
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import font_manager, pyplot as plt


CJK_FONT_CANDIDATES = (
    "Noto Sans CJK SC",
    "Noto Sans CJK JP",
    "Noto Sans CJK KR",
    "Noto Sans CJK TC",
    "Noto Sans SC",
    "Source Han Sans SC",
    "WenQuanYi Zen Hei",
    "WenQuanYi Micro Hei",
    "Hiragino Sans GB",
    "PingFang SC",
    "Heiti SC",
    "STHeiti",
    "Microsoft YaHei",
    "Microsoft JhengHei",
    "SimHei",
    "SimSun",
    "Droid Sans Fallback",
    "Arial Unicode MS",
)


def choose_cjk_font(installed_families: set[str] | None = None) -> str | None:
    """Return an available Chinese font family, or None for English fallback."""
    if installed_families is None:
        installed_families = {
            entry.name for entry in font_manager.fontManager.ttflist
        }
    for family in CJK_FONT_CANDIDATES:
        if family in installed_families:
            return family
    return None


def first_resident_gpu_lead(cpu: list[float], gpu: list[float]) -> int | None:
    """Return the first index where resident GPU is strictly faster than CPU."""
    for index, (cpu_value, gpu_value) in enumerate(zip(cpu, gpu)):
        if gpu_value < cpu_value:
            return index
    return None


def reversal_intervals(
    xs: list[int], cpu: list[float], gpu: list[float]
) -> list[tuple[int, int]]:
    """Return strict CPU/GPU order reversals; zero differences are ignored."""
    intervals: list[tuple[int, int]] = []
    last_sign: bool | None = None
    last_index: int | None = None
    for index, (cpu_value, gpu_value) in enumerate(zip(cpu, gpu)):
        difference = cpu_value - gpu_value
        if difference == 0:
            continue
        sign = difference > 0
        if last_sign is not None and sign != last_sign:
            assert last_index is not None
            intervals.append((xs[last_index], xs[index]))
        last_sign = sign
        last_index = index
    return intervals


def load_runs() -> dict[int, list[list[float]]]:
    runs: dict[int, list[list[float]]] = defaultdict(list)
    root = Path.cwd()
    raw_dir = root / "raw"
    for path in sorted(raw_dir.glob("*.json")):
        data = json.loads(path.read_text())
        if not isinstance(data, dict) or "sizes" not in data.get("measurements", {}):
            continue
        assert data["correctness"]["allclose"]
        for row in data["measurements"]["sizes"]:
            runs[row["elements"]].append(
                [
                    1000
                    * value
                    for value in (
                        row["cpu_median_ms"],
                        row["gpu_resident"]["median_ms"],
                        row["gpu_with_transfers_median_ms"],
                    )
                ]
            )

    boundary = root / "boundary/measurements.txt"
    if boundary.exists():
        for sample in json.loads(boundary.read_text()):
            for row in sample:
                runs[row["elements"]].append(
                    [
                        1000
                        * value
                        for value in (
                            row["cpu_median_ms"],
                            row["gpu_resident"]["median_ms"],
                            row["gpu_with_transfers_median_ms"],
                        )
                    ]
                )
    return runs


def labels_for(use_cjk: bool) -> dict[str, str]:
    if use_cjk:
        return {
            "title": "RTX 4090 与 CPU 的向量运算耗时",
            "subtitle": "FP32     /     x × y + x     /     各轮中位数的中位数     /     双对数坐标，越低越快",
            "cpu": "CPU",
            "resident": "GPU · 常驻显存",
            "transfer": "GPU · 含往返传输",
            "x": "向量元素数",
            "y": "耗时 (μs)",
            "bands": "绿色和橙色区间分别表示常驻显存和含传输相对 CPU 的快慢反转。",
            "first_interval": "箭头标出首次常驻 GPU 反超区间。",
            "first_point": "常驻 GPU 在首个实测点即领先；箭头指向该点。",
            "none": "实测点中未观测到常驻 GPU 反超。",
            "first_point_label": "GPU 常驻首点领先",
        }
    return {
        "title": "RTX 4090 vs CPU vector-operation latency",
        "subtitle": "FP32     /     x × y + x     /     median of per-round medians     /     log-log scale, lower is faster",
        "cpu": "CPU",
        "resident": "GPU · resident",
        "transfer": "GPU · with transfer",
        "x": "Vector elements",
        "y": "Latency (µs)",
        "bands": "Bands: green resident, orange transfer; order changes vs CPU.",
        "first_interval": " Arrow: first resident-GPU crossover.",
        "first_point": " Arrow: GPU resident leads at first point.",
        "none": " No resident-GPU crossover observed.",
        "first_point_label": "GPU resident leads at first point",
    }


def annotate_first_lead(
    ax: plt.Axes,
    xs: list[int],
    ys: list[list[float]],
    *,
    font: font_manager.FontProperties,
    ink: str,
    labels: dict[str, str],
) -> str:
    """Annotate the first strict resident-GPU lead; equality is not a lead."""
    cpu, resident = ys[0], ys[1]
    lead = first_resident_gpu_lead(cpu, resident)
    if lead is None:
        return "none"

    if lead == 0:
        ax.annotate(
            labels["first_point_label"],
            xy=(xs[0], resident[0]),
            xytext=(12, 24),
            textcoords="offset points",
            arrowprops=dict(arrowstyle="->", color=ink),
            annotation_clip=False,
            color=ink,
            fontproperties=font,
        )
        return "first_point"

    low, high = xs[lead - 1], xs[lead]
    text = f"{low:,} → {high:,}"
    target_x = math.sqrt(low * high)
    target_y = min(cpu[lead], resident[lead])
    text_x = max(xs[0] * 1.25, low / 6)
    text_y = min(target_y * 27, max(max(cpu), max(resident)) * 0.85)
    ax.annotate(
        text,
        xy=(target_x, target_y),
        xytext=(text_x, text_y),
        arrowprops=dict(arrowstyle="->", color=ink),
        annotation_clip=False,
        color=ink,
        fontproperties=font,
    )
    return "first_interval"


def main() -> None:
    runs = load_runs()
    xs = sorted(runs)
    ys = [
        [st.median(values[index] for values in runs[xs_value]) for xs_value in xs]
        for index in range(3)
    ]

    root = Path.cwd()
    with (root / "timing.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            [
                "elements",
                "rounds",
                "cpu_us",
                "resident_us",
                "transfer_us",
                "resident_wins",
                "transfer_wins",
            ]
        )
        for index, element in enumerate(xs):
            row = [
                element,
                len(runs[element]),
                *[round(y[index], 4) for y in ys],
                sum(resident < cpu for cpu, resident, _ in runs[element]),
                sum(transfer < cpu for cpu, _, transfer in runs[element]),
            ]
            writer.writerow(row)
            print(*row)

    cjk_family = choose_cjk_font()
    use_cjk = cjk_family is not None
    font = (
        font_manager.FontProperties(family=cjk_family)
        if cjk_family
        else font_manager.FontProperties()
    )
    labels = labels_for(use_cjk)

    fig, ax = plt.subplots(figsize=(12, 6.6))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.79, bottom=0.16)
    ink = "#1a3047"
    fig.text(
        0.08,
        0.91,
        labels["title"],
        fontproperties=font,
        fontsize=21,
        color=ink,
    )
    fig.text(
        0.08,
        0.85,
        labels["subtitle"],
        fontproperties=font,
        fontsize=12,
        color="#526579",
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    series_labels = [labels["cpu"], labels["resident"], labels["transfer"]]
    for index, (values, label, color) in enumerate(
        zip(ys, series_labels, ["#1260AC", "#00856C", "#CA5521"])
    ):
        ax.plot(
            xs,
            values,
            label=label,
            color=color,
            marker=["o", "s", "^"][index],
            lw=2,
            ms=5,
            mec="white",
            mew=0.6,
        )

    for index in (1, 2):
        for left, right in reversal_intervals(xs, ys[0], ys[index]):
            ax.axvspan(
                left,
                right,
                color=("#00856C" if index == 1 else "#CA5521"),
                alpha=0.14,
            )

    lead_state = annotate_first_lead(
        ax,
        xs,
        ys,
        font=font,
        ink=ink,
        labels=labels,
    )
    note_key = {
        "first_interval": "first_interval",
        "first_point": "first_point",
        "none": "none",
    }[lead_state]
    footnote = f"{labels['bands']} {labels[note_key]}"

    ax.legend(prop=font, loc="upper left", frameon=False)
    ax.grid(which="major", color="#dce6ed")
    ax.set_axisbelow(True)
    ax.set_xticks(
        [1024, 4096, 16384, 65536, 262144, 1e6, 4e6, 16e6, 32e6],
        ["1,024", "4,096", "16,384", "65,536", "262,144", "1M", "4M", "16M", "32M"],
    )
    ax.yaxis.set_major_formatter(mpl.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_ylabel(labels["y"], fontproperties=font)
    ax.set_xlabel(labels["x"], fontproperties=font)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=ink)
    fig.text(
        0.09,
        0.035,
        footnote,
        fontproperties=font,
        color="#526579",
    )
    fig.savefig(root / "crossover.png", dpi=175)


if __name__ == "__main__":
    main()
