#!/usr/bin/env python3
"""Reproducible early-launch RSI harness for Lab 14 on Ascend.

The experiment keeps the Lab 14 launch workload fixed:

    input: 262144 float32 values, seed 17
    chain: 12 iterations of tanh(x * 1.001 + 0.01)

Each round changes only the host/operator launch path. Timings use the same
NPU event method as `labs_ascend/ascend_common.py` (warmup 5, 20 measured
iterations), and every candidate must pass the same allclose gate.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable


def event_times_ms(
    torch: Any, operation: Callable[[], Any], *, warmup: int, iterations: int
) -> list[float]:
    for _ in range(warmup):
        operation()
    torch.npu.synchronize()
    samples: list[float] = []
    for _ in range(iterations):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        operation()
        end.record()
        end.synchronize()
        samples.append(float(start.elapsed_time(end)))
    return samples


def summarize(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)
    p90_index = max(0, math.ceil(0.9 * len(ordered)) - 1)
    return {
        "median_ms": round(statistics.median(samples), 6),
        "min_ms": round(min(samples), 6),
        "p90_ms": round(ordered[p90_index], 6),
        "mean_ms": round(statistics.fmean(samples), 6),
    }


def build_baseline(torch: Any, values: Any, steps: int) -> Callable[[], Any]:
    def pointwise_chain() -> Any:
        output = values
        for _ in range(steps):
            output = torch.tanh(output * 1.001 + 0.01)
        return output

    return pointwise_chain


def build_inplace(torch: Any, values: Any, steps: int) -> Callable[[], Any]:
    def pointwise_chain() -> Any:
        output = values.clone()
        for _ in range(steps):
            output.mul_(1.001).add_(0.01).tanh_()
        return output

    return pointwise_chain


def build_addcmul(torch: Any, values: Any, steps: int) -> Callable[[], Any]:
    addend = torch.tensor(0.01, device=values.device, dtype=values.dtype)
    scale = torch.tensor(1.001, device=values.device, dtype=values.dtype)

    def pointwise_chain() -> Any:
        output = values.clone()
        for _ in range(steps):
            torch.addcmul(addend, output, scale, out=output)
            output.tanh_()
        return output

    return pointwise_chain


def build_compiled(
    torch: Any,
    values: Any,
    steps: int,
    *,
    backend: str,
) -> tuple[Callable[[], Any], float]:
    def pointwise_chain(input_tensor: Any) -> Any:
        output = input_tensor
        for _ in range(steps):
            output = torch.tanh(output * 1.001 + 0.01)
        return output

    started = time.perf_counter()
    compiled = torch.compile(pointwise_chain, fullgraph=True, backend=backend)
    compiled(values)
    torch.npu.synchronize()
    compile_seconds = time.perf_counter() - started
    return (lambda: compiled(values)), compile_seconds


def build_compiled_addcmul(
    torch: Any,
    values: Any,
    steps: int,
    *,
    backend: str,
) -> tuple[Callable[[], Any], float]:
    addend = torch.tensor(0.01, device=values.device, dtype=values.dtype)
    scale = torch.tensor(1.001, device=values.device, dtype=values.dtype)

    def pointwise_chain(input_tensor: Any) -> Any:
        output = input_tensor.clone()
        for _ in range(steps):
            torch.addcmul(addend, output, scale, out=output)
            output.tanh_()
        return output

    started = time.perf_counter()
    compiled = torch.compile(pointwise_chain, fullgraph=True, backend=backend)
    compiled(values)
    torch.npu.synchronize()
    compile_seconds = time.perf_counter() - started
    return (lambda: compiled(values)), compile_seconds


def build_npu_graph(
    torch: Any, values: Any, steps: int, *, variant: str
) -> tuple[Callable[[], Any], float, dict[str, Any]]:
    output = torch.empty_like(values)
    addend = None
    scale = None
    if variant == "addcmul":
        # Host-to-device scalar creation is not allowed while a graph is
        # capturing. Create these constants before capture.
        addend = torch.tensor(0.01, device=values.device, dtype=values.dtype)
        scale = torch.tensor(1.001, device=values.device, dtype=values.dtype)
    graph = torch.npu.NPUGraph()
    torch.npu.synchronize()
    started = time.perf_counter()
    with torch.npu.graph(graph):
        if variant == "inplace":
            output.copy_(values)
            for _ in range(steps):
                output.mul_(1.001).add_(0.01).tanh_()
        elif variant == "addcmul":
            assert addend is not None and scale is not None
            output.copy_(values)
            for _ in range(steps):
                torch.addcmul(addend, output, scale, out=output)
                output.tanh_()
        else:
            raise ValueError(f"Unknown graph variant: {variant}")
    setup_seconds = time.perf_counter() - started

    def replay() -> Any:
        # Keep every captured buffer alive, including the stable input tensor
        # and the scalar constants. Without these strong references, eager
        # allocation can reuse freed memory after build_npu_graph returns.
        _ = (values, output, graph, addend, scale)
        graph.replay()
        return output

    return replay, setup_seconds, {"graph_variant": variant}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate",
        choices=(
            "baseline",
            "inplace",
            "addcmul",
            "compile_aot_eager",
            "compile_aot_eager_addcmul",
            "compile_npu",
            "compile_npu_addcmul",
            "graph_inplace",
            "graph_addcmul",
        ),
        required=True,
    )
    parser.add_argument("--elements", type=int, default=262_144)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output-dir", type=Path, default=Path("raw"))
    parser.add_argument("--profile-file", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import torch
    import torch_npu

    torch.manual_seed(args.seed)
    torch.npu.manual_seed_all(args.seed)
    values = torch.randn(
        args.elements, device="npu", dtype=torch.float32
    )
    reference_function = build_baseline(torch, values, args.steps)
    expected = reference_function().detach().cpu()

    compile_seconds = None
    setup_seconds = None
    extra: dict[str, Any] = {}
    if args.candidate == "baseline":
        operation = reference_function
    elif args.candidate == "inplace":
        operation = build_inplace(torch, values, args.steps)
    elif args.candidate == "addcmul":
        operation = build_addcmul(torch, values, args.steps)
    elif args.candidate == "compile_aot_eager":
        operation, compile_seconds = build_compiled(
            torch, values, args.steps, backend="aot_eager"
        )
    elif args.candidate == "compile_aot_eager_addcmul":
        operation, compile_seconds = build_compiled_addcmul(
            torch, values, args.steps, backend="aot_eager"
        )
    elif args.candidate == "compile_npu":
        operation, compile_seconds = build_compiled(
            torch, values, args.steps, backend="npu"
        )
    elif args.candidate == "compile_npu_addcmul":
        operation, compile_seconds = build_compiled_addcmul(
            torch, values, args.steps, backend="npu"
        )
    elif args.candidate == "graph_inplace":
        operation, setup_seconds, extra = build_npu_graph(
            torch, values, args.steps, variant="inplace"
        )
    elif args.candidate == "graph_addcmul":
        operation, setup_seconds, extra = build_npu_graph(
            torch, values, args.steps, variant="addcmul"
        )
    else:
        raise AssertionError(args.candidate)

    graph_checks = None
    if args.candidate.startswith("graph_"):
        original_values = values.clone()
        initial_ok = bool(
            torch.allclose(operation().detach().cpu(), expected, rtol=1e-5, atol=1e-6)
        )
        gc.collect()
        allocation_churn = [torch.zeros_like(values) for _ in range(16)] + [
            torch.zeros((), device=values.device, dtype=values.dtype)
            for _ in range(24)
        ]
        reallocation_ok = bool(
            torch.allclose(operation().detach().cpu(), expected, rtol=1e-5, atol=1e-6)
        )
        values.fill_(0.5)
        changed_expected = (
            build_baseline(torch, values, args.steps)().detach().cpu()
        )
        input_change_ok = bool(
            torch.allclose(
                operation().detach().cpu(), changed_expected, rtol=1e-5, atol=1e-6
            )
        )
        values.copy_(original_values)
        input_restored = bool(torch.equal(values, original_values))
        restored_ok = bool(
            torch.allclose(operation().detach().cpu(), expected, rtol=1e-5, atol=1e-6)
        )
        del allocation_churn
        gc.collect()
        graph_checks = {
            "initial": initial_ok,
            "reallocation": reallocation_ok,
            "input_change": input_change_ok,
            "input_restored": input_restored,
            "restored_output": restored_ok,
        }

    actual = operation()
    torch.npu.synchronize()
    actual_cpu = actual.detach().cpu()
    allclose = bool(
        torch.allclose(actual_cpu, expected, rtol=1e-5, atol=1e-6)
    )
    finite = bool(torch.isfinite(actual_cpu).all().item())
    max_abs_error = float((actual_cpu - expected).abs().max().item())

    samples = event_times_ms(
        torch,
        operation,
        warmup=args.warmup,
        iterations=args.iterations,
    )
    timing = summarize(samples)

    profile_path = None
    if args.profile_file is not None:
        from torch_npu.profiler import ProfilerActivity, profile

        args.profile_file.parent.mkdir(parents=True, exist_ok=True)
        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.NPU],
            record_shapes=True,
            profile_memory=True,
        ) as profiler:
            for _ in range(3):
                operation()
        profiler.export_chrome_trace(str(args.profile_file))
        profile_path = str(args.profile_file)

    record = {
        "candidate": args.candidate,
        "semantics": "12x tanh(x*1.001+0.01), float32, fixed 262144-element input",
        "input": {
            "elements": args.elements,
            "dtype": "float32",
            "seed": args.seed,
            "steps": args.steps,
        },
        "timing_method": "torch.npu.Event; warmup then per-iteration start/end event",
        "warmup": args.warmup,
        "iterations": args.iterations,
        "timing": timing,
        "samples_ms": [round(value, 6) for value in samples],
        "correctness": {
            "allclose": allclose,
            "finite": finite,
            "rtol": 1e-5,
            "atol": 1e-6,
            "max_abs_error": max_abs_error,
        },
        "compile_seconds": compile_seconds,
        "setup_seconds": setup_seconds,
        "extra": extra,
        "graph_checks": graph_checks,
        "profile_file": profile_path,
        "environment": {
            "torch_version": torch.__version__,
            "torch_npu_version": getattr(torch_npu, "__version__", "unknown"),
            "device_name": torch.npu.get_device_name(0),
            "device_memory_mb": round(
                torch.npu.get_device_properties(0).total_memory / 2**20
            ),
        },
        "harness_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    target = args.output_dir / (
        f"lab14-launch-{args.candidate}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
    )
    target.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(json.dumps(record, indent=2, sort_keys=True))
    print(f"WROTE {target}")
    if not (allclose and finite):
        raise SystemExit("Candidate failed correctness gate")
    if graph_checks is not None and not all(graph_checks.values()):
        raise SystemExit("Graph dependency stability check failed")


if __name__ == "__main__":
    main()
