"""Ascend helpers for the GPU Optimization labs.

The backend-neutral helpers are reused from ``labs/common.py`` unchanged.
This module only replaces the CUDA-specific environment, seeding, timing,
provenance, and capture hooks with ``torch_npu`` equivalents.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Callable

# Reuse the original lab helpers rather than copying them. The original
# directory is added to sys.path because both lab directories are scripts,
# not packages.
_ORIGINAL_LABS = Path(__file__).resolve().parent.parent / "labs"
if str(_ORIGINAL_LABS) not in sys.path:
    sys.path.insert(0, str(_ORIGINAL_LABS))

from common import (  # noqa: E402
    add_common_args,
    close_distributed,
    configure_slurm_distributed_env,
    open_private_exclusive,
    resolve_int_override,
    resolve_run_id,
    summarize_ms,
    validate_common_args,
    write_json_exclusive,
)
from course_evidence import atomic_result, enrich_result  # noqa: E402

__all__ = [
    "add_common_args",
    "annotated_operation",
    "close_distributed",
    "configure_slurm_distributed_env",
    "load_torch",
    "npu_times_ms",
    "open_private_exclusive",
    "require_course_npu",
    "resolve_int_override",
    "resolve_run_id",
    "seed_everything",
    "summarize_ms",
    "validate_common_args",
    "write_json_exclusive",
    "write_result",
]


def annotated_operation(operation: Callable[..., Any], name: str) -> Callable[..., Any]:
    """Return the operation unchanged; NVTX capture is CUDA-specific.

    CPU-submission capture is intentionally not wired to NVTX here. The two
    host measurements and the NPU event timing in Lab 01 do not need capture
    markers, and the CUDA ``course_evidence`` implementation would call
    ``torch.cuda.nvtx`` if capture were enabled.
    """

    return operation


def load_torch() -> Any:
    try:
        import torch
        import torch_npu  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "PyTorch and torch_npu are required; use an Ascend-compatible "
            "environment."
        ) from exc
    return torch


def seed_everything(torch: Any, seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if hasattr(torch, "npu") and torch.npu.is_available():
        if hasattr(torch.npu, "manual_seed_all"):
            torch.npu.manual_seed_all(seed)
        else:
            torch.npu.manual_seed(seed)


def _npu_family(name: str) -> str:
    match = re.search(r"Ascend[\s_-]*910B", name, re.IGNORECASE)
    if "VNPU" in name.upper() or not match:
        raise ValueError(f"Expected a full Ascend 910B; detected {name!r}")
    return "Ascend 910B"


def _cann_version(torch_npu: Any) -> str:
    try:
        from torch_npu.utils import get_cann_version

        return str(get_cann_version())
    except Exception:
        try:
            return str(torch_npu.version.cann)
        except Exception:
            return "unknown"


def require_course_npu(torch: Any) -> dict[str, Any]:
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        raise SystemExit("NPU is unavailable; allocate an Ascend 910B.")
    props = torch.npu.get_device_properties(torch.npu.current_device())
    name = getattr(props, "name", "")
    if not name:
        name = torch.npu.get_device_name(torch.npu.current_device())
    try:
        family = _npu_family(name)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    torch_npu = sys.modules.get("torch_npu")
    return {
        "accelerator_family": family,
        "accelerator_name": name,
        "memory_gib": round(props.total_memory / 2**30, 1),
        "torch_version": torch.__version__,
        "torch_npu_version": getattr(torch_npu, "__version__", "unknown"),
        "cann_version": _cann_version(torch_npu),
    }


def npu_times_ms(
    torch: Any,
    operation: Callable[[], Any],
    *,
    warmup: int,
    iterations: int,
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


def write_result(
    args: Any,
    *,
    lab_id: str,
    environment: dict[str, Any],
    measurements: dict[str, Any],
    correctness: dict[str, Any],
) -> Path:
    """Write a result using the original schema and Ascend source provenance."""

    failed_checks = sorted(key for key, value in correctness.items() if value is False)
    if failed_checks:
        raise SystemExit("Failed correctness checks: " + ", ".join(failed_checks))
    run_id = resolve_run_id(getattr(args, "run_id", None))
    target = args.output_dir / f"{lab_id}-run-{run_id}.json"
    payload = {
        "schema": "gpu-course-result/v1",
        "lab_id": lab_id,
        "profile": args.workload,
        "run_id": run_id,
        "seed": args.seed,
        "environment": environment,
        "measurements": measurements,
        "correctness": correctness,
    }
    enriched = enrich_result(payload)

    # enrich_result discovers helpers relative to the CUDA lab directory.
    # Replace that hash with one over the Ascend lab directory.
    code = Path(__file__).resolve().parent
    source = code / f"{lab_id}.py"
    parameters = enriched.setdefault("experiment", {}).setdefault("parameters", {})
    if source.is_file():
        helpers = sorted(p for p in code.glob("*.py") if not p.name[0].isdigit())
        digest = hashlib.sha256()
        for path in [source, *helpers]:
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
        parameters["implementation_sha256"] = digest.hexdigest()
    else:
        parameters.pop("implementation_sha256", None)

    document = json.dumps(enriched, indent=2, sort_keys=True) + "\n"
    atomic_result(target, document)
    return target
