#!/usr/bin/env python3
"""Survey PyTorch's float32 matmul precision settings on the same GEMM."""

from __future__ import annotations

import argparse

from common import (
    add_common_args,
    cuda_times_ms,
    load_torch,
    require_course_gpu,
    resolve_int_override,
    seed_everything,
    summarize_ms,
    validate_common_args,
    write_result,
)

SETTINGS = ["highest", "high", "medium"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--matrix-size", type=int, default=2048)
    args = parser.parse_args()
    validate_common_args(args)
    size = resolve_int_override(
        args.matrix_size, 2048, option="--matrix-size", minimum=256
    )
    torch = load_torch()
    environment = require_course_gpu(torch)
    seed_everything(torch, args.seed)
    a32 = torch.randn((size, size), device="cuda", dtype=torch.float32)
    b32 = torch.randn((size, size), device="cuda", dtype=torch.float32)
    torch.set_float32_matmul_precision("highest")
    reference = a32 @ b32
    rows = []
    for setting in SETTINGS:
        torch.set_float32_matmul_precision(setting)

        def operation(a: object = a32, b: object = b32) -> object:
            return a @ b

        samples = cuda_times_ms(
            torch,
            operation,
            warmup=args.warmup,
            iterations=args.iterations,
        )
        output = operation().float()
        relative_l2 = float(
            ((output - reference).norm() / reference.norm()).item()
        )
        rows.append(
            {
                "setting": setting,
                "torch_matmul_precision": torch.get_float32_matmul_precision(),
                "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
                "timing": summarize_ms(samples),
                "relative_l2_error": round(relative_l2, 7),
            }
        )
    torch.set_float32_matmul_precision("highest")
    target = write_result(
        args,
        lab_id="02_tensor_core_precision_modes",
        environment=environment,
        measurements={"matrix_size": size, "settings": rows},
        correctness={"diagnostic": True},
    )
    print(f"Wrote precision-mode survey: {target}")


if __name__ == "__main__":
    main()
