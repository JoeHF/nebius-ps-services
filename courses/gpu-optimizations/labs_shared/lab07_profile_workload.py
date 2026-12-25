"""Shared Lab 07 profiling workload for CUDA and Ascend."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_ORIGINAL_LABS = Path(__file__).resolve().parent.parent / "labs"
if str(_ORIGINAL_LABS) not in sys.path:
    sys.path.insert(0, str(_ORIGINAL_LABS))

from common import add_common_args, validate_common_args  # noqa: E402

from .backend import Backend  # noqa: E402


def main(backend: Backend) -> None:
    parser = argparse.ArgumentParser(
        description="Create labeled PyTorch regions for system and kernel profiling."
    )
    add_common_args(parser)
    parser.add_argument("--export-trace", action="store_true")
    parser.add_argument(
        "--external-only",
        action="store_true",
        help="Run labeled regions without nesting the built-in profiler.",
    )
    args = parser.parse_args()
    validate_common_args(args)
    torch = backend.load_torch()
    environment = backend.require_environment(torch)
    backend.seed_everything(torch, args.seed)
    width = 2_048 if args.workload == "small" else 8_192
    x = torch.randn(
        (64, width), device=backend.device, dtype=torch.bfloat16
    )
    weight = torch.randn(
        (width, width), device=backend.device, dtype=torch.bfloat16
    )

    def workload() -> object:
        with backend.profile_range(torch, "train_step"):
            with backend.profile_range(torch, "projection"):
                hidden = x @ weight
            with backend.profile_range(torch, "activation_and_reduction"):
                return torch.nn.functional.gelu(hidden).float().square().mean()

    for _ in range(args.warmup):
        workload()
    backend.synchronize(torch)

    profiler = None
    loss = None
    if args.external_only:
        for _ in range(args.iterations):
            loss = workload()
        backend.synchronize(torch)
    else:
        os.environ["COURSE_PROFILE_TOOL"] = "torch"
        with backend.profile_context(
            torch, record_shapes=True, profile_memory=True
        ) as profiler:
            for _ in range(args.iterations):
                loss = workload()
                backend.profiler_step(profiler)

    assert loss is not None
    trace_path = None
    if args.export_trace:
        if profiler is None:
            raise SystemExit(
                "--export-trace requires the built-in profiler; "
                "omit --external-only."
            )
        args.output_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        trace_directory = args.output_dir / f"07-profile-run-{args.run_id}"
        try:
            trace_directory.mkdir(mode=0o700)
        except FileExistsError as exc:
            raise SystemExit(
                f"Refusing to reuse an existing trace directory: {trace_directory}"
            ) from exc
        trace_path = trace_directory / "trace.json"
        profiler.export_chrome_trace(str(trace_path))
        os.chmod(trace_path, 0o600)

    top = (
        backend.external_profiler_message
        if profiler is None
        else backend.profiler_summary(profiler)
    )
    measurements = {
        "trace_exported": trace_path is not None,
        "top_device_table": top,
    }
    if backend.profiler_table_field != "top_device_table":
        measurements[backend.profiler_table_field] = top

    target = backend.write_result(
        args,
        lab_id="07_profile_workload",
        environment=environment,
        measurements=measurements,
        correctness={"finite_loss": bool(torch.isfinite(loss).item())},
    )
    print(top)
    print(f"Completed profiling workload: {target}")
