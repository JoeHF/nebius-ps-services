#!/usr/bin/env python3
"""Independent no-profiler BF16 MatMul timing and correctness width sweep.

For each width, timing uses torch.npu.Event around exactly ``x @ weight``
after five warmups and 20 measured iterations. Correctness compares the NPU
BF16 MatMul result against a full CPU float32 reference.
"""

from __future__ import annotations

import argparse
import gc
import time
from datetime import datetime, timezone
from pathlib import Path

import lab07_common as common


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--widths",
        default=",".join(str(w) for w in common.SWEEP_WIDTHS),
        help="Comma-separated widths",
    )
    parser.add_argument("--warmup", type=int, default=common.WARMUP)
    parser.add_argument("--iterations", type=int, default=common.ITERATIONS)
    parser.add_argument("--seed", type=int, default=common.DEFAULT_SEED)
    parser.add_argument(
        "--output", type=Path, default=Path("matmul_sweep.json")
    )
    return parser.parse_args()


def measured_matmul(
    torch: object, x: object, weight: object, *, warmup: int, iterations: int
) -> list[float]:
    for _ in range(warmup):
        operator = x @ weight
    torch.npu.synchronize()
    samples: list[float] = []
    for _ in range(iterations):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        operator = x @ weight
        end.record()
        end.synchronize()
        samples.append(float(start.elapsed_time(end)))
    return samples


def main() -> None:
    args = parse_args()
    widths = [int(value) for value in args.widths.split(",") if value.strip()]
    if not widths:
        raise SystemExit("No widths supplied")
    if args.warmup < 0 or args.iterations <= 0:
        raise SystemExit("warmup must be >= 0 and iterations must be > 0")

    torch, torch_npu = common.require_runtime()
    environment = common.print_environment(torch, torch_npu)
    output: Path = args.output
    rows: list[dict[str, object]] = []

    payload: dict[str, object] = {
        "experiment": "lab07_ascend_width_sweep",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "environment": environment,
        "warmup": args.warmup,
        "iterations": args.iterations,
        "seed": args.seed,
        "timing_method": "torch.npu.Event around x @ weight only; no profiler",
        "correctness_method": "full CPU float32 reference x_cpu @ weight_cpu",
        "rows": rows,
    }

    for width in widths:
        started = time.perf_counter()
        x, weight = common.build_inputs(torch, width, args.seed)
        x_shape = [64, width]
        weight_shape = [width, width]

        samples = measured_matmul(
            torch, x, weight, warmup=args.warmup, iterations=args.iterations
        )
        timing = common.summarize_ms(samples)

        output_npu = x @ weight
        torch.npu.synchronize()
        output_cpu = output_npu.float().cpu()

        reference_started = time.perf_counter()
        x_cpu = x.cpu().float()
        weight_cpu = weight.cpu().float()
        reference = x_cpu @ weight_cpu
        reference_seconds = round(time.perf_counter() - reference_started, 3)

        diff = output_cpu - reference
        reference_norm = float(torch.linalg.vector_norm(reference))
        relative_l2 = float(torch.linalg.vector_norm(diff) / reference_norm)
        max_abs_error = float(diff.abs().max())
        rtol = 2e-2
        atol = 1.0
        allclose = bool(torch.allclose(output_cpu, reference, rtol=rtol, atol=atol))
        finite = bool(torch.isfinite(output_cpu).all().item())

        flops = 2.0 * 64 * width * width
        ideal_bytes = 2.0 * (64 * width + width * width + 64 * width)
        effective_tflops = flops / (timing["median_ms"] * 1e-3) / 1e12
        effective_bandwidth_gbs = ideal_bytes / (timing["median_ms"] * 1e-3) / 1e9
        arithmetic_intensity = flops / ideal_bytes

        row = {
            "width": width,
            "x_shape": x_shape,
            "weight_shape": weight_shape,
            "samples_ms": [round(value, 6) for value in samples],
            "timing": timing,
            "flops": flops,
            "ideal_bytes": ideal_bytes,
            "effective_tflops": effective_tflops,
            "effective_bandwidth_gbs": effective_bandwidth_gbs,
            "arithmetic_intensity_flops_per_byte": arithmetic_intensity,
            "correctness": {
                "finite": finite,
                "allclose": allclose,
                "rtol": rtol,
                "atol": atol,
                "relative_l2": relative_l2,
                "relative_l2_threshold": 2e-2,
                "max_abs_error": max_abs_error,
                "reference_seconds": reference_seconds,
                "reference_dtype": "float32",
                "reference_device": "cpu",
                "passed": bool(finite and allclose and relative_l2 <= 2e-2),
            },
            "elapsed_seconds": common.wait_seconds(started),
        }
        rows.append(row)
        payload["updated_utc"] = datetime.now(timezone.utc).isoformat()
        common.write_json(output, payload)

        print(
            f"width={width} median_ms={timing['median_ms']} "
            f"tflops={effective_tflops:.3f} "
            f"rel_l2={relative_l2:.6g} finite={finite} allclose={allclose}",
            flush=True,
        )

        del output_npu, output_cpu, x_cpu, weight_cpu, reference, diff, x, weight
        gc.collect()
        if hasattr(torch.npu, "empty_cache"):
            torch.npu.empty_cache()

    payload["finished_utc"] = datetime.now(timezone.utc).isoformat()
    common.write_json(output, payload)
    print(f"wrote {output}", flush=True)


if __name__ == "__main__":
    main()
