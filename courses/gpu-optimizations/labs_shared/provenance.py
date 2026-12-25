"""Shared result provenance for the CUDA and Ascend lab backends."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

_GPU_OPTIMIZATIONS = Path(__file__).resolve().parent.parent
_LABS = _GPU_OPTIMIZATIONS / "labs"
for _path in (_GPU_OPTIMIZATIONS, _LABS):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from common import resolve_run_id  # noqa: E402
from course_evidence import atomic_result, enrich_result  # noqa: E402


def implementation_files(
    lab_id: str, backend: str, *, root: Path | None = None
) -> list[Path]:
    """Return the source files that determine one lab's implementation hash."""

    gpu_root = Path(root) if root is not None else _GPU_OPTIMIZATIONS
    labs = gpu_root / "labs"
    shared = gpu_root / "labs_shared"
    if backend == "cuda":
        source = labs / f"{lab_id}.py"
        backend_source = labs / "cuda_backend.py"
        backend_dependencies = []
    elif backend == "npu":
        ascend_labs = gpu_root / "labs_ascend"
        source = ascend_labs / f"{lab_id}.py"
        backend_source = ascend_labs / "npu_backend.py"
        backend_dependencies = [ascend_labs / "ascend_common.py"]
    else:
        raise ValueError(f"Unknown backend: {backend}")
    return [
        source,
        backend_source,
        *backend_dependencies,
        labs / "common.py",
        labs / "course_evidence.py",
        shared / "__init__.py",
        shared / "backend.py",
        shared / f"lab{lab_id}.py",
        shared / "provenance.py",
    ]


def implementation_sha256(
    lab_id: str, backend: str, *, root: Path | None = None
) -> str:
    """Hash the entry point, backend, shared core, and shared helpers."""

    gpu_root = Path(root) if root is not None else _GPU_OPTIMIZATIONS
    digest = hashlib.sha256()
    for path in implementation_files(lab_id, backend, root=gpu_root):
        digest.update(path.relative_to(gpu_root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def write_result(
    args: Any,
    *,
    lab_id: str,
    backend: str,
    environment: dict[str, Any],
    measurements: dict[str, Any],
    correctness: dict[str, Any],
) -> Path:
    """Write a result with a platform-specific implementation fingerprint."""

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
    parameters = enriched.setdefault("experiment", {}).setdefault("parameters", {})
    parameters["implementation_sha256"] = implementation_sha256(lab_id, backend)
    document = json.dumps(enriched, indent=2, sort_keys=True) + "\n"
    atomic_result(target, document)
    return target
