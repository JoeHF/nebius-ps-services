"""Shared helpers for the Lab 07 Ascend extension experiments.

The workload intentionally keeps the original Lab 07 BF16 five-op chain:

    hidden = x @ weight
    loss = gelu(hidden).float().square().mean()

with x shaped (64, width) and weight shaped (width, width).
"""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

SMALL_WIDTH = 2048
LARGE_WIDTH = 8192
SWEEP_WIDTHS = (256, 512, 1024, 2048, 4096, 8192, 16384)
DEFAULT_SEED = 17
WARMUP = 5
ITERATIONS = 20


def require_runtime() -> tuple[Any, Any]:
    import torch
    import torch_npu

    if not torch.npu.is_available():
        raise SystemExit("Ascend NPU is unavailable")
    return torch, torch_npu


def seed_everything(torch: Any, seed: int) -> None:
    torch.manual_seed(seed)
    if hasattr(torch.npu, "manual_seed_all"):
        torch.npu.manual_seed_all(seed)
    else:
        torch.npu.manual_seed(seed)


def canary_version(module: Any) -> str:
    for attr in ("version",):
        value = getattr(module, attr, None)
        if value is not None:
            return str(value)
    return getattr(module, "__version__", "unknown")


def environment_info(torch: Any, torch_npu: Any) -> dict[str, Any]:
    props = torch.npu.get_device_properties(torch.npu.current_device())
    cann_version = "unknown"
    try:
        from torch_npu.utils import get_cann_version

        cann_version = str(get_cann_version())
    except Exception:
        try:
            cann_version = str(torch_npu.version.cann)
        except Exception:
            pass
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "torch_npu": getattr(torch_npu, "__version__", "unknown"),
        "cann": cann_version,
        "device_name": getattr(props, "name", torch.npu.get_device_name(0)),
        "device_memory_gib": round(props.total_memory / 2**30, 1),
    }


def build_inputs(torch: Any, width: int, seed: int, device: str = "npu") -> tuple[Any, Any]:
    seed_everything(torch, seed)
    x = torch.randn((64, width), device=device, dtype=torch.bfloat16)
    weight = torch.randn((width, width), device=device, dtype=torch.bfloat16)
    torch.npu.synchronize()
    return x, weight


def five_op_workload(torch: Any, x: Any, weight: Any) -> Any:
    hidden = x @ weight
    return torch.nn.functional.gelu(hidden).float().square().mean()


def labeled_five_op_workload(torch: Any, x: Any, weight: Any) -> Any:
    with torch.profiler.record_function("train_step"):
        with torch.profiler.record_function("projection"):
            hidden = x @ weight
        with torch.profiler.record_function("activation_and_reduction"):
            return torch.nn.functional.gelu(hidden).float().square().mean()


def summarize_ms(samples: list[float]) -> dict[str, float]:
    import math
    import statistics

    ordered = sorted(samples)
    p90_index = max(0, math.ceil(0.9 * len(ordered)) - 1)
    return {
        "median_ms": round(statistics.median(samples), 6),
        "min_ms": round(min(samples), 6),
        "p90_ms": round(ordered[p90_index], 6),
        "mean_ms": round(statistics.fmean(samples), 6),
    }


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def find_kernel_details(root: Path) -> Path | None:
    matches = sorted(root.rglob("kernel_details.csv"), key=lambda p: p.stat().st_mtime)
    return matches[-1] if matches else None


def wait_seconds(started: float) -> float:
    return round(time.perf_counter() - started, 3)


def print_environment(torch: Any, torch_npu: Any) -> dict[str, Any]:
    info = environment_info(torch, torch_npu)
    print(json.dumps(info, indent=2, sort_keys=True), flush=True)
    return info
