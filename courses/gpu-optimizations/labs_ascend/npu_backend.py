"""Ascend implementation of the shared lab Backend contract."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Callable

_GPU_OPTIMIZATIONS = Path(__file__).resolve().parent.parent
_ASCEND_LABS = Path(__file__).resolve().parent
for _path in (_GPU_OPTIMIZATIONS, _ASCEND_LABS):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from ascend_common import (  # noqa: E402
    load_torch as _load_torch,
    npu_times_ms,
    require_course_npu,
    seed_everything as _seed_everything,
)
from labs_shared.backend import Backend  # noqa: E402
from labs_shared.provenance import write_result as _write_result  # noqa: E402


class NpuBackend(Backend):
    name = "npu"
    device = "npu"
    event_field = "npu_events"
    profile_range_field = "profile_npu_range"
    profiler_table_field = "top_npu_table"
    external_profiler_message = "Captured by an external Ascend profiler."

    @property
    def compile_backend(self) -> str:
        """Return the explicit compile backend; default is not auto-detected."""

        return os.environ.get("COURSE_ASCEND_COMPILE_BACKEND", "aot_eager")

    def load_torch(self) -> Any:
        return _load_torch()

    def require_environment(self, torch: Any) -> dict[str, Any]:
        environment = require_course_npu(torch)
        environment["backend"] = "npu"
        return environment

    def seed_everything(self, torch: Any, seed: int) -> None:
        _seed_everything(torch, seed)

    def synchronize(self, torch: Any) -> None:
        torch.npu.synchronize()

    def times_ms(
        self,
        torch: Any,
        operation: Callable[[], Any],
        *,
        warmup: int,
        iterations: int,
    ) -> list[float]:
        return npu_times_ms(
            torch, operation, warmup=warmup, iterations=iterations
        )

    def write_result(
        self,
        args: Any,
        *,
        lab_id: str,
        environment: dict[str, Any],
        measurements: dict[str, Any],
        correctness: dict[str, Any],
    ) -> Path:
        return _write_result(
            args,
            lab_id=lab_id,
            backend=self.name,
            environment=environment,
            measurements=measurements,
            correctness=correctness,
        )

    def profile_range(self, torch: Any, name: str) -> Any:
        return torch.profiler.record_function(name)

    def profile_context(
        self,
        torch: Any,
        *,
        record_shapes: bool,
        profile_memory: bool,
    ) -> Any:
        from torch_npu.profiler import profile, ProfilerActivity

        return profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.NPU],
            record_shapes=record_shapes,
            profile_memory=profile_memory,
        )

    def profiler_step(self, profiler: Any) -> None:
        # torch_npu.profiler warns when step() is called without a schedule.
        return None

    def profiler_summary(self, profiler: Any) -> str:
        return (
            "torch_npu.profiler does not expose PyTorch key_averages(); "
            "inspect the exported trace or run the native Ascend profiler."
        )

    def compile_function(
        self, torch: Any, function: Callable[[], Any]
    ) -> Callable[[], Any]:
        return torch.compile(
            function, fullgraph=True, backend=self.compile_backend
        )


backend = NpuBackend()
