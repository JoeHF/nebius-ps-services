"""Shared Lab 02 synchronization experiment for CUDA and Ascend."""

from __future__ import annotations

import argparse
import math
import statistics
import sys
import time
from pathlib import Path

_ORIGINAL_LABS = Path(__file__).resolve().parent.parent / "labs"
if str(_ORIGINAL_LABS) not in sys.path:
    sys.path.insert(0, str(_ORIGINAL_LABS))

from common import (  # noqa: E402
    add_common_args,
    resolve_int_override,
    validate_common_args,
)

from .backend import Backend  # noqa: E402


def measure(
    torch: object,
    backend: Backend,
    function: object,
    warmup: int,
    iterations: int,
) -> float:
    for _ in range(warmup):
        function()
    backend.synchronize(torch)
    samples = []
    for _ in range(iterations):
        backend.synchronize(torch)
        start = time.perf_counter()
        function()
        backend.synchronize(torch)
        samples.append((time.perf_counter() - start) * 1_000)
    return statistics.median(samples)


def main(backend: Backend) -> None:
    parser = argparse.ArgumentParser(
        description="Compare per-step .item() synchronization with one delayed reduction."
    )
    add_common_args(parser)
    parser.add_argument("--steps", type=int, default=None)
    args = parser.parse_args()
    validate_common_args(args)
    steps = resolve_int_override(
        args.steps,
        25 if args.workload == "small" else 200,
        option="--steps",
    )
    torch = backend.load_torch()
    environment = backend.require_environment(torch)
    backend.seed_everything(torch, args.seed)
    x = torch.randn(8_000_000, device=backend.device)

    def synchronized_loop() -> float:
        total = 0.0
        for _ in range(steps):
            total += (x.square().mean()).item()
        return total

    def delayed_loop() -> float:
        values = []
        for _ in range(steps):
            values.append(x.square().mean())
        return float(torch.stack(values).sum().item())

    sync_ms = measure(
        torch, backend, synchronized_loop, args.warmup, args.iterations
    )
    delayed_ms = measure(torch, backend, delayed_loop, args.warmup, args.iterations)
    expected = synchronized_loop()
    actual = delayed_loop()
    correct = (
        math.isfinite(expected)
        and math.isfinite(actual)
        and abs(expected - actual) <= 1e-6 + abs(expected) * 1e-5
    )
    if not correct:
        raise SystemExit("The two reduction strategies returned different values.")
    target = backend.write_result(
        args,
        lab_id="02_sync_trap",
        environment=environment,
        measurements={
            "steps": steps,
            "per_step_item_median_ms": round(sync_ms, 4),
            "delayed_item_median_ms": round(delayed_ms, 4),
        },
        correctness={"equivalent_sum": True},
    )
    print(f"Completed synchronization experiment: {target}")
