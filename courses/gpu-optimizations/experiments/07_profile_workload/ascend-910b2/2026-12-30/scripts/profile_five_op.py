#!/usr/bin/env python3
"""Profile the original Lab 07 BF16 five-op workload with torch_npu.profiler.

This uses ProfilerLevel.Level1 and AiCMetrics.PipeUtilization and writes the
complete torch_npu tensorboard_trace_handler output directory, which is the
MindStudio Insight-importable directory containing kernel_details.csv.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lab07_common as common


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--warmup", type=int, default=common.WARMUP)
    parser.add_argument("--iterations", type=int, default=common.ITERATIONS)
    parser.add_argument("--seed", type=int, default=common.DEFAULT_SEED)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def profiling_config(torch_npu: object) -> object:
    profiler = torch_npu.profiler
    metrics_cls = getattr(profiler, "AiCMetrics", None)
    if metrics_cls is None:
        metrics_cls = getattr(profiler, "AICMetrics")
    config_cls = getattr(profiler, "_ExperimentalConfig", None)
    if config_cls is None:
        config_cls = profiler.ExperimentalConfig
    return config_cls(
        profiler_level=profiler.ProfilerLevel.Level1,
        aic_metrics=metrics_cls.PipeUtilization,
    )


def main() -> None:
    args = parse_args()
    if args.warmup < 0 or args.iterations <= 0:
        raise SystemExit("warmup must be >= 0 and iterations must be > 0")

    output_root: Path = args.output_root
    if output_root.exists() and any(output_root.iterdir()):
        raise SystemExit(f"Refusing to reuse non-empty output root: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)

    torch, torch_npu = common.require_runtime()
    environment = common.print_environment(torch, torch_npu)
    x, weight = common.build_inputs(torch, args.width, args.seed)

    for _ in range(args.warmup):
        loss = common.labeled_five_op_workload(torch, x, weight)
    torch.npu.synchronize()

    started = time.perf_counter()
    handler = torch_npu.profiler.tensorboard_trace_handler(
        str(output_root), worker_name=args.label, analyse_flag=True
    )
    experimental_config = profiling_config(torch_npu)
    schedule = torch_npu.profiler.schedule(
        wait=0,
        active=args.iterations,
        warmup=0,
        repeat=1,
        skip_first=0,
    )
    with torch_npu.profiler.profile(
        activities=[
            torch_npu.profiler.ProfilerActivity.CPU,
            torch_npu.profiler.ProfilerActivity.NPU,
        ],
        record_shapes=True,
        profile_memory=False,
        schedule=schedule,
        experimental_config=experimental_config,
        on_trace_ready=handler,
    ) as prof:
        for _ in range(args.iterations):
            loss = common.labeled_five_op_workload(torch, x, weight)
            prof.step()
        torch.npu.synchronize()

    kernel_details = common.find_kernel_details(output_root)
    record = {
        "label": args.label,
        "width": args.width,
        "workload": "x(64,width) @ weight(width,width) bf16 -> gelu -> float -> square -> mean",
        "operators": ["matmul", "gelu", "cast_to_float", "square", "mean"],
        "warmup": args.warmup,
        "iterations": args.iterations,
        "seed": args.seed,
        "profiler_level": "Level1",
        "aic_metrics": "PipeUtilization",
        "record_shapes": True,
        "output_root": str(output_root),
        "kernel_details": str(kernel_details) if kernel_details else None,
        "profile_wall_seconds": common.wait_seconds(started),
        "loss_finite": bool(torch.isfinite(loss).item()),
        "environment": environment,
    }
    common.write_json(output_root / "run.json", record)
    print(json.dumps(record, indent=2, sort_keys=True), flush=True)
    if kernel_details is None:
        raise SystemExit(
            "Profiler finished but kernel_details.csv was not found under output root"
        )


if __name__ == "__main__":
    main()
