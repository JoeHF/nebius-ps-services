"""Shared Lab 01 timing core for CUDA and Ascend implementations."""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

_ORIGINAL_LABS = Path(__file__).resolve().parent.parent / "labs"
if str(_ORIGINAL_LABS) not in sys.path:
    sys.path.insert(0, str(_ORIGINAL_LABS))

from common import add_common_args, summarize_ms, validate_common_args  # noqa: E402

from .backend import Backend  # noqa: E402


def main(backend: Backend) -> None:
    parser = argparse.ArgumentParser(
        description="Show why host wall-clock timing without synchronization is misleading."
    )
    add_common_args(parser)
    args = parser.parse_args()
    validate_common_args(args)
    torch = backend.load_torch()
    environment = backend.require_environment(torch)
    backend.seed_everything(torch, args.seed)
    size = 2_048 if args.workload == "small" else 8_192
    a = torch.randn(
        (size, size), device=backend.device, dtype=torch.bfloat16
    )
    b = torch.randn(
        (size, size), device=backend.device, dtype=torch.bfloat16
    )

    def operation() -> object:
        return a @ b

    for _ in range(args.warmup):
        operation()
    backend.synchronize(torch)

    unsynchronized = []
    for _ in range(args.iterations):
        start = time.perf_counter()
        operation()
        unsynchronized.append((time.perf_counter() - start) * 1_000)
    backend.synchronize(torch)

    synchronized = []
    for _ in range(args.iterations):
        start = time.perf_counter()
        operation()
        backend.synchronize(torch)
        synchronized.append((time.perf_counter() - start) * 1_000)

    event_samples = backend.times_ms(
        torch, operation, warmup=args.warmup, iterations=args.iterations
    )
    event_summary = summarize_ms(event_samples)
    measurements = {
        "host_without_sync_median_ms": round(statistics.median(unsynchronized), 4),
        "host_with_sync_median_ms": round(statistics.median(synchronized), 4),
        "device_events": event_summary,
    }
    if backend.event_field != "device_events":
        measurements[backend.event_field] = event_summary

    target = backend.write_result(
        args,
        lab_id="01_timing_basics",
        environment=environment,
        measurements=measurements,
        correctness={
            "finite_output": bool(torch.isfinite(operation()).all().item())
        },
    )
    print(f"Completed timing comparison: {target}")
