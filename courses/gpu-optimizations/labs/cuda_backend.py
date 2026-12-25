"""CUDA implementation of the shared lab Backend contract."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

_GPU_OPTIMIZATIONS = Path(__file__).resolve().parent.parent
_LABS = Path(__file__).resolve().parent
for _path in (_GPU_OPTIMIZATIONS, _LABS):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from common import (  # noqa: E402
    cuda_times_ms,
    load_torch as _load_torch,
    require_course_gpu,
    seed_everything as _seed_everything,
)
from labs_shared.backend import Backend  # noqa: E402
from labs_shared.provenance import write_result as _write_result  # noqa: E402


class CudaBackend(Backend):
    name = "cuda"
    device = "cuda"
    event_field = "cuda_events"
    profile_range_field = "profile_nvtx_range"
    profiler_table_field = "top_cuda_table"
    external_profiler_message = "Captured by the external NVIDIA profiler."
    compile_backend = "inductor"

    def load_torch(self) -> Any:
        return _load_torch()

    def require_environment(self, torch: Any) -> dict[str, Any]:
        environment = require_course_gpu(torch)
        environment["backend"] = "cuda"
        return environment

    def seed_everything(self, torch: Any, seed: int) -> None:
        _seed_everything(torch, seed)

    def synchronize(self, torch: Any) -> None:
        torch.cuda.synchronize()

    def times_ms(
        self,
        torch: Any,
        operation: Callable[[], Any],
        *,
        warmup: int,
        iterations: int,
    ) -> list[float]:
        return cuda_times_ms(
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
        return torch.cuda.nvtx.range(name)

    def profile_context(
        self,
        torch: Any,
        *,
        record_shapes: bool,
        profile_memory: bool,
    ) -> Any:
        return torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            record_shapes=record_shapes,
            profile_memory=profile_memory,
        )

    def profiler_step(self, profiler: Any) -> None:
        profiler.step()

    def profiler_summary(self, profiler: Any) -> str:
        return profiler.key_averages().table(
            sort_by="self_cuda_time_total", row_limit=8
        )

    def compile_function(
        self, torch: Any, function: Callable[[], Any]
    ) -> Callable[[], Any]:
        return torch.compile(function, fullgraph=True)


backend = CudaBackend()
