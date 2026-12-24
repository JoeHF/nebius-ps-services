#!/usr/bin/env python3
"""Compare GPU FP32 highest against a CPU FP32 GEMM on identical inputs."""

from __future__ import annotations

import argparse

from common import (
    add_common_args,
    load_torch,
    require_course_gpu,
    seed_everything,
    validate_common_args,
    write_result,
)

SIZES = [512, 1024, 2048]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    args = parser.parse_args()
    validate_common_args(args)
    torch = load_torch()
    environment = require_course_gpu(torch)
    torch.set_float32_matmul_precision("highest")
    rows = []
    for size in SIZES:
        seed_everything(torch, args.seed)
        a = torch.randn((size, size), dtype=torch.float32)
        b = torch.randn((size, size), dtype=torch.float32)
        cpu = a @ b
        gpu = (a.cuda() @ b.cuda()).cpu()
        difference = gpu - cpu
        rows.append(
            {
                "matrix_size": size,
                "torch_equal": bool(torch.equal(gpu, cpu)),
                "allclose_default": bool(torch.allclose(gpu, cpu)),
                "max_abs_error": float(difference.abs().max().item()),
                "relative_l2_error": float(
                    (difference.norm() / cpu.norm()).item()
                ),
            }
        )
    target = write_result(
        args,
        lab_id="02_tensor_core_precision_cpu_reference",
        environment=environment,
        measurements={
            "sizes": rows,
            "cpu_threads": torch.get_num_threads(),
            "torch_matmul_precision": torch.get_float32_matmul_precision(),
        },
        correctness={"diagnostic": True},
    )
    print(f"Wrote CPU/GPU reference comparison: {target}")


if __name__ == "__main__":
    main()
