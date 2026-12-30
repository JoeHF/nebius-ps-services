#!/usr/bin/env python3
"""Derive sanitized Lab 07 extension tables from the raw local archive."""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import shutil
import statistics
import sys
from collections import Counter
from pathlib import Path

APPROX_THEORETICAL_PEAK_TFLOPS = 376.0
THEORETICAL_HBM_BANDWIDTH_GBS = 1600.0
EXPECTED_WIDTHS = (256, 512, 1024, 2048, 4096, 8192, 16384)
EXPECTED_ITERATIONS = 20
ROOFLINE_WIDTHS = (512, 2048, 8192)
PROFILE_LABELS = (
    "width_256",
    "width_512",
    "width_1024",
    "small",
    "width_4096",
    "large",
    "width_16384",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
    )
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def median(rows: list[dict[str, str]], key: str) -> float | None:
    values: list[float] = []
    for row in rows:
        raw = row.get(key)
        if raw in (None, "", "NA", "N/A", "None"):
            continue
        try:
            values.append(float(raw))
        except ValueError:
            continue
    return statistics.median(values) if values else None


def clean(value: float | None) -> float | None:
    return None if value is None else round(value, 6)


def validate_profile_coverage(
    profile_widths: list[int],
    sweep_widths: list[int],
    profile_validation: dict[str, object],
    sweep_iterations: int,
) -> dict[str, object]:
    """Require the exact seven unique widths and 20 samples per op/group."""
    expected = set(EXPECTED_WIDTHS)
    if len(profile_widths) != len(expected) or len(set(profile_widths)) != len(expected):
        raise SystemExit(
            f"Profile coverage must contain exactly {len(expected)} unique widths; "
            f"got {profile_widths}"
        )
    if set(profile_widths) != expected:
        raise SystemExit(
            f"Profile widths {sorted(profile_widths)} do not match expected "
            f"{sorted(expected)}"
        )
    if len(sweep_widths) != len(expected) or len(set(sweep_widths)) != len(expected):
        raise SystemExit(
            f"Sweep coverage must contain exactly {len(expected)} unique widths; "
            f"got {sweep_widths}"
        )
    if set(sweep_widths) != expected:
        raise SystemExit(
            f"Sweep widths {sorted(sweep_widths)} do not match expected "
            f"{sorted(expected)}"
        )
    if int(sweep_iterations) != EXPECTED_ITERATIONS:
        raise SystemExit(
            f"Sweep iterations must be {EXPECTED_ITERATIONS}; got {sweep_iterations}"
        )
    for label, item in profile_validation.items():
        if int(item["iterations"]) != EXPECTED_ITERATIONS:
            raise SystemExit(
                f"Profile {label} iterations must be {EXPECTED_ITERATIONS}; "
                f"got {item['iterations']}"
            )
        if int(item["expected_count_per_op"]) != EXPECTED_ITERATIONS:
            raise SystemExit(
                f"Profile {label} expected_count_per_op must be "
                f"{EXPECTED_ITERATIONS}; got {item['expected_count_per_op']}"
            )
        if int(item["total_rows"]) != EXPECTED_ITERATIONS * 5:
            raise SystemExit(
                f"Profile {label} total rows must be {EXPECTED_ITERATIONS * 5}; "
                f"got {item['total_rows']}"
            )
        op_counts = item["op_counts"]
        if len(op_counts) != 5 or any(
            int(count) != EXPECTED_ITERATIONS for count in op_counts.values()
        ):
            raise SystemExit(
                f"Profile {label} must have 5 operations with "
                f"{EXPECTED_ITERATIONS} samples each; got {op_counts}"
            )
    return {
        "expected_widths": sorted(expected),
        "profile_widths": sorted(profile_widths),
        "sweep_widths": sorted(sweep_widths),
        "expected_iterations_per_group": EXPECTED_ITERATIONS,
        "exactly_7_unique_widths": True,
        "twenty_samples_per_op_and_group": True,
        "pass": True,
    }


def validate_sweep_samples(sweep_rows: list[dict[str, object]]) -> dict[str, object]:
    """Require every sweep row to contain 20 positive, finite samples."""
    per_width: dict[str, object] = {}
    for row in sweep_rows:
        width = row.get("width")
        samples = row.get("samples_ms")
        if not isinstance(samples, list) or len(samples) != EXPECTED_ITERATIONS:
            actual = len(samples) if isinstance(samples, list) else samples
            raise SystemExit(
                f"Sweep width {width} must contain exactly "
                f"{EXPECTED_ITERATIONS} samples_ms values; got {actual}"
            )
        values: list[float] = []
        for index, sample in enumerate(samples):
            if isinstance(sample, bool) or not isinstance(sample, (int, float)):
                raise SystemExit(
                    f"Sweep width {width} samples_ms[{index}] is not numeric: "
                    f"{sample!r}"
                )
            value = float(sample)
            if not math.isfinite(value) or value <= 0:
                raise SystemExit(
                    f"Sweep width {width} samples_ms[{index}] must be positive "
                    f"and finite; got {sample!r}"
                )
            values.append(value)
        per_width[str(width)] = {
            "samples": len(values),
            "min_ms": round(min(values), 6),
            "max_ms": round(max(values), 6),
        }
    return {
        "expected_samples_per_row": EXPECTED_ITERATIONS,
        "all_rows_have_20_positive_finite_samples": True,
        "rows": per_width,
        "pass": True,
    }


def profile_rows(raw_root: Path, label: str) -> tuple[dict[str, object], list[dict[str, str]]]:
    run = json.loads((raw_root / "profiles" / label / "run.json").read_text())
    matches = glob.glob(str(raw_root / "profiles" / label / "**" / "kernel_details.csv"), recursive=True)
    if not matches:
        raise FileNotFoundError(f"No kernel_details.csv for profile label {label}")
    kernel_path = Path(matches[0])
    return run, read_csv(kernel_path)


def collect_profiles(raw_root: Path) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    matmul_rows: list[dict[str, object]] = []
    five_op_rows: list[dict[str, object]] = []
    validation: dict[str, object] = {}

    required_fields = {
        "Duration(us)",
        "aic_mac_ratio",
        "aic_scalar_ratio",
        "aic_mte1_ratio",
        "aic_mte2_ratio",
        "aiv_vec_ratio",
        "aiv_scalar_ratio",
        "aiv_mte2_ratio",
        "aiv_mte3_ratio",
        "cube_utilization(%)",
    }

    for label in PROFILE_LABELS:
        run, rows = profile_rows(raw_root, label)
        expected_rows = int(run["iterations"]) * 5
        counts = Counter(row["Type"] for row in rows)
        total_ok = len(rows) == expected_rows
        distinct_ops = len(counts) == 5
        counts_ok = all(count == int(run["iterations"]) for count in counts.values())
        fields_ok = required_fields.issubset(rows[0].keys()) if rows else False
        kernel_matches = glob.glob(
            str(raw_root / "profiles" / label / "**" / "kernel_details.csv"),
            recursive=True,
        )
        kernel_ok = bool(kernel_matches)
        trace_path = next(
            iter(glob.glob(str(Path(kernel_matches[0]).parent / "trace_view.json")))
            if kernel_matches
            else iter(()),
            None,
        )
        trace_ok = trace_path is not None
        validation[label] = {
            "width": run["width"],
            "iterations": run["iterations"],
            "total_rows": len(rows),
            "expected_total_rows": expected_rows,
            "op_counts": dict(counts),
            "expected_count_per_op": run["iterations"],
            "distinct_ops": distinct_ops,
            "required_metric_fields_present": fields_ok,
            "kernel_details_present": kernel_ok,
            "trace_view_present": trace_ok,
            "pass": bool(total_ok and distinct_ops and counts_ok and fields_ok and kernel_ok and trace_ok),
        }

        matmul = [row for row in rows if "MatMul" in row["Type"]]
        if not matmul:
            raise ValueError(f"No MatMul rows for {label}")
        matmul_rows.append(
            {
                "label": label,
                "width": int(run["width"]),
                "iterations": int(run["iterations"]),
                "matmul_kind": matmul[0]["Type"],
                "matmul_rows": len(matmul),
                "matmul_duration_us_median": clean(median(matmul, "Duration(us)")),
                "block_num_median": clean(median(matmul, "Block Num")),
                "cube_mac_ratio_median": clean(median(matmul, "aic_mac_ratio")),
                "cube_utilization_pct_median": clean(median(matmul, "cube_utilization(%)")),
                "vector_ratio_median": clean(median(matmul, "aiv_vec_ratio")),
                "scalar_ratio_median": clean(median(matmul, "aic_scalar_ratio")),
                "mte1_ratio_median": clean(median(matmul, "aic_mte1_ratio")),
                "mte2_ratio_median": clean(median(matmul, "aic_mte2_ratio")),
                "fixpipe_ratio_median": clean(median(matmul, "aic_fixpipe_ratio")),
                "profile_wall_seconds": run["profile_wall_seconds"],
            }
        )

        if label in {"small", "large"}:
            for op_type in sorted(counts):
                op_rows = [row for row in rows if row["Type"] == op_type]
                five_op_rows.append(
                    {
                        "label": label,
                        "width": int(run["width"]),
                        "op_type": op_type,
                        "kernel_name": op_rows[0]["Name"],
                        "count": len(op_rows),
                        "duration_us_median": clean(median(op_rows, "Duration(us)")),
                        "aicore_time_us_median": clean(median(op_rows, "aicore_time(us)")),
                        "aiv_time_us_median": clean(median(op_rows, "aiv_time(us)")),
                        "cube_mac_ratio_median": clean(median(op_rows, "aic_mac_ratio")),
                        "cube_utilization_pct_median": clean(median(op_rows, "cube_utilization(%)")),
                        "vector_ratio_median": clean(median(op_rows, "aiv_vec_ratio")),
                        "aic_scalar_ratio_median": clean(median(op_rows, "aic_scalar_ratio")),
                        "aiv_scalar_ratio_median": clean(median(op_rows, "aiv_scalar_ratio")),
                        "mte1_ratio_median": clean(median(op_rows, "aic_mte1_ratio")),
                        "aic_mte2_ratio_median": clean(median(op_rows, "aic_mte2_ratio")),
                        "aiv_mte2_ratio_median": clean(median(op_rows, "aiv_mte2_ratio")),
                        "aiv_mte3_ratio_median": clean(median(op_rows, "aiv_mte3_ratio")),
                        "fixpipe_ratio_median": clean(median(op_rows, "aic_fixpipe_ratio")),
                    }
                )

    matmul_rows.sort(key=lambda row: int(row["width"]))
    return matmul_rows, five_op_rows, validation


def parse_roofline_log(path: Path) -> tuple[str, list[str]]:
    lines = path.read_text().splitlines()
    roofline = ""
    performance: list[str] = []
    for index, line in enumerate(lines):
        if "RoofLine Summary Report" in line:
            for candidate in lines[index + 1 :]:
                if candidate.strip():
                    roofline = candidate.strip()
                    break
        if "Performance Summary Report" in line:
            started = False
            for candidate in lines[index + 1 :]:
                if not candidate.strip():
                    if started:
                        break
                    continue
                started = True
                performance.append(candidate.strip())
    return roofline, performance


def collect_roofline(raw_root: Path, sweep_rows: dict[int, dict[str, object]]) -> tuple[list[dict[str, object]], dict[str, object], str]:
    rows: list[dict[str, object]] = []
    validation: dict[str, object] = {}
    report_lines: list[str] = [
        "msprof op method note:",
        "  A first 512 run without --kernel-name selected the Cast kernel.",
        "  The final experiments use --kernel-name=MatMul and --aic-metrics=Default,Occupancy,Roofline.",
        "",
    ]
    for width in ROOFLINE_WIDTHS:
        op_dirs = sorted((raw_root / "msprof_op" / f"width_{width}_matmul").glob("OPPROF_*"))
        if not op_dirs:
            raise ValueError(f"No msprof op output for width {width}")
        op_dir = op_dirs[-1]
        basic = read_csv(op_dir / "OpBasicInfo.csv")[0]
        memory = read_csv(op_dir / "Memory.csv")
        duration_us = float(basic["Task Duration(us)"])
        block_dim = int(basic["Block Dim"])
        op_name = basic["Op Name"]
        op_type = basic["Op Type"]
        read_kb = sum(float(row["read_main_memory_datas(KB)"]) for row in memory)
        write_kb = sum(float(row["write_main_memory_datas(KB)"]) for row in memory)
        read_bw_sum = sum(float(row["aic_main_mem_read_bw(GB/s)"]) for row in memory)
        write_bw_sum = sum(float(row["aic_main_mem_write_bw(GB/s)"]) for row in memory)
        ideal_bytes = 2.0 * (64 * width + width * width + 64 * width)
        flops = 2.0 * 64 * width * width
        measured_bytes = (read_kb + write_kb) * 1024.0
        ideal_ai = flops / ideal_bytes
        measured_ai = flops / measured_bytes
        theoretical_bound_type = "memory"
        ideal_memory_bound_us = ideal_bytes / (THEORETICAL_HBM_BANDWIDTH_GBS * 1e9) * 1e6
        theoretical_compute_bound_us = flops / (APPROX_THEORETICAL_PEAK_TFLOPS * 1e12) * 1e6
        ridge = (APPROX_THEORETICAL_PEAK_TFLOPS * 1e12) / (THEORETICAL_HBM_BANDWIDTH_GBS * 1e9)
        msprof_tflops = flops / (duration_us * 1e-6) / 1e12
        measured_traffic_bw = measured_bytes / (duration_us * 1e-6) / 1e9
        noprofiler = sweep_rows[width]
        log_path = raw_root / "logs" / f"msprof_op_width_{width}_matmul.log"
        roofline_summary, performance_summary = parse_roofline_log(log_path)
        visualize_ok = (op_dir / "visualize_data.bin").is_file()
        validation[f"width_{width}"] = {
            "OpBasicInfo_present": (op_dir / "OpBasicInfo.csv").is_file(),
            "Memory_present": (op_dir / "Memory.csv").is_file(),
            "visualize_data_bin_present": visualize_ok,
            "roofline_summary": roofline_summary,
            "pass": bool(visualize_ok and roofline_summary),
        }
        rows.append(
            {
                "width": width,
                "op_name": op_name,
                "op_type": op_type,
                "task_duration_us": duration_us,
                "block_dim": block_dim,
                "ideal_bytes": round(ideal_bytes, 1),
                "read_bytes_msprof": round(read_kb * 1024.0, 1),
                "write_bytes_msprof": round(write_kb * 1024.0, 1),
                "measured_traffic_ai": round(measured_ai, 6),
                "ideal_traffic_ai": round(ideal_ai, 6),
                "theoretical_memory_bound_us": round(ideal_memory_bound_us, 6),
                "theoretical_compute_bound_us": round(theoretical_compute_bound_us, 6),
                "theoretical_ridge_flops_per_byte": round(ridge, 3),
                "theoretical_bound_type": theoretical_bound_type,
                "msprof_tflops": round(msprof_tflops, 6),
                "measured_traffic_bw_gbs": round(measured_traffic_bw, 6),
                "read_bw_sum_gbs": round(read_bw_sum, 6),
                "write_bw_sum_gbs": round(write_bw_sum, 6),
                "noprofiler_median_ms": noprofiler["timing"]["median_ms"],
                "noprofiler_effective_tflops": round(noprofiler["effective_tflops"], 6),
                "roofline_summary": roofline_summary,
                "performance_summary": "; ".join(performance_summary),
            }
        )
        report_lines.append(f"width={width}")
        report_lines.append(f"  op_name={op_name}")
        report_lines.append(f"  RoofLine Summary Report: {roofline_summary}")
        report_lines.extend(f"  Performance Summary Report: {line}" for line in performance_summary)
        report_lines.append("")
    return rows, validation, "\n".join(report_lines)


def main() -> None:
    args = parse_args()
    raw_root: Path = args.raw_root
    out_root: Path = args.out_root
    results = out_root / "results"
    data_dir = out_root / "data"
    checksums_dir = out_root / "checksums"

    sweep = json.loads((raw_root / "timing" / "matmul_sweep.json").read_text())
    sweep_rows = {int(row["width"]): row for row in sweep["rows"]}
    sweep_widths = [int(row["width"]) for row in sweep["rows"]]
    sweep_samples_validation = validate_sweep_samples(sweep["rows"])

    matmul_rows, five_op_rows, profile_validation = collect_profiles(raw_root)
    profile_widths = [int(row["width"]) for row in matmul_rows]
    coverage_validation = validate_profile_coverage(
        profile_widths,
        sweep_widths,
        profile_validation,
        sweep["iterations"],
    )
    roofline_rows, roofline_validation, roofline_report = collect_roofline(raw_root, sweep_rows)

    sweep_out: list[dict[str, object]] = []
    for width in sorted(sweep_rows):
        row = sweep_rows[width]
        correctness = row["correctness"]
        sweep_out.append(
            {
                "width": width,
                "warmup": sweep["warmup"],
                "iterations": sweep["iterations"],
                "median_ms": row["timing"]["median_ms"],
                "min_ms": row["timing"]["min_ms"],
                "p90_ms": row["timing"]["p90_ms"],
                "mean_ms": row["timing"]["mean_ms"],
                "effective_tflops": round(row["effective_tflops"], 6),
                "effective_bandwidth_gbs": round(row["effective_bandwidth_gbs"], 6),
                "ideal_bytes": row["ideal_bytes"],
                "flops": row["flops"],
                "arithmetic_intensity_flops_per_byte": round(
                    row["arithmetic_intensity_flops_per_byte"], 6
                ),
                "relative_l2": round(correctness["relative_l2"], 9),
                "max_abs_error": correctness["max_abs_error"],
                "allclose": correctness["allclose"],
                "finite": correctness["finite"],
                "correctness_passed": correctness["passed"],
                "reference_seconds": correctness["reference_seconds"],
            }
        )

    write_csv(results / "matmul_width_sweep.csv", sweep_out)
    write_csv(results / "profile_matmul_metrics.csv", matmul_rows)
    write_csv(results / "profile_five_op_small_large.csv", five_op_rows)
    write_csv(results / "msprof_op_roofline.csv", roofline_rows)
    (results / "msprof_op_roofline_reports.txt").write_text(roofline_report + "\n")
    (results / "environment.json").write_text(
        json.dumps(sweep["environment"], indent=2, sort_keys=True) + "\n"
    )

    small_large_validation: dict[str, object] = {}
    for label in ("small", "large"):
        rows = [row for row in five_op_rows if row["label"] == label]
        matmul = next(row for row in rows if "MatMul" in row["op_type"])
        vector_ops = [row for row in rows if row["op_type"] != matmul["op_type"]]
        small_large_validation[label] = {
            "matmul_cube_ratio_nonzero": (matmul["cube_mac_ratio_median"] or 0) > 0,
            "matmul_mte2_ratio_nonzero": (matmul["aic_mte2_ratio_median"] or 0) > 0,
            "vector_rows_have_aiv_vec": all((row["vector_ratio_median"] or 0) > 0 for row in vector_ops),
            "vector_rows_have_aiv_scalar": all((row["aiv_scalar_ratio_median"] or 0) > 0 for row in vector_ops),
            "vector_rows_have_aiv_mte": all(
                (row["aiv_mte2_ratio_median"] or 0) > 0 for row in vector_ops
            ),
            "pass": bool(
                (matmul["cube_mac_ratio_median"] or 0) > 0
                and (matmul["aic_mte2_ratio_median"] or 0) > 0
                and all((row["vector_ratio_median"] or 0) > 0 for row in vector_ops)
                and all((row["aiv_scalar_ratio_median"] or 0) > 0 for row in vector_ops)
                and all((row["aiv_mte2_ratio_median"] or 0) > 0 for row in vector_ops)
            ),
        }

    validation = {
        "profiles": profile_validation,
        "coverage": coverage_validation,
        "sweep_samples": sweep_samples_validation,
        "sweep": {
            "rows": len(sweep_out),
            "all_correctness_passed": all(row["correctness_passed"] for row in sweep_out),
            "finite": all(row["finite"] for row in sweep_out),
            "allclose": all(row["allclose"] for row in sweep_out),
        },
        "small_large_pipe_metrics": small_large_validation,
        "msprof_op": roofline_validation,
        "all_passed": bool(
            coverage_validation["pass"]
            and sweep_samples_validation["pass"]
            and all(item["pass"] for item in profile_validation.values())
            and all(row["correctness_passed"] for row in sweep_out)
            and all(row["pass"] for row in small_large_validation.values())
            and all(item["pass"] for item in roofline_validation.values())
        ),
    }
    (results / "validation.json").write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n")

    data_dir.mkdir(parents=True, exist_ok=True)
    for label, target_name in (("small", "kernel_details_small.csv"), ("large", "kernel_details_large.csv")):
        kernel_path = Path(
            glob.glob(
                str(raw_root / "profiles" / label / "**" / "kernel_details.csv"),
                recursive=True,
            )[0]
        )
        shutil.copy2(kernel_path, data_dir / target_name)

    for width in ROOFLINE_WIDTHS:
        op_dir = sorted((raw_root / "msprof_op" / f"width_{width}_matmul").glob("OPPROF_*"))[-1]
        target_dir = data_dir / "msprof_op" / f"width_{width}"
        target_dir.mkdir(parents=True, exist_ok=True)
        for name in ("OpBasicInfo.csv", "PipeUtilization.csv", "ArithmeticUtilization.csv", "Memory.csv"):
            shutil.copy2(op_dir / name, target_dir / name)

    checksums_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(raw_root / "SHA256SUMS", checksums_dir / "SHA256SUMS")

    print(f"results={results}")
    print(f"validation_all_passed={validation['all_passed']}")
    if not validation["all_passed"]:
        print("Validation failed; exiting nonzero.", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
