#!/usr/bin/env python3
"""Numerical stress checks for Lab 02 precision modes.

The original Lab 02 uses standard-normal inputs, so FP16's small exponent range
is not exercised. This diagnostic keeps the same reference and precision modes,
but scales the inputs over a wide range and adds a cancellation case.
"""

from __future__ import annotations

import argparse

from common import (
    add_common_args,
    load_torch,
    require_course_gpu,
    resolve_int_override,
    seed_everything,
    validate_common_args,
    write_result,
)

MODES = [
    ("fp32_highest", "float32", "highest"),
    ("tf32_high", "float32", "high"),
    ("bf16", "bfloat16", "high"),
    ("fp16", "float16", "high"),
]
SCALES = [1e-6, 1e-4, 1e-2, 1.0, 1e2, 1e3, 2e4]


def dtype_for(torch: object, name: str) -> object:
    return getattr(torch, name)


def analyze(torch: object, reference: object, output: object) -> dict[str, object]:
    result = {
        "output_finite": bool(torch.isfinite(output).all().item()),
        "output_inf_count": int((~torch.isfinite(output)).sum().item()),
    }
    reference_norm = float(reference.norm().item())
    result["reference_norm"] = reference_norm
    if result["output_finite"] and reference_norm > 0:
        difference = output.float() - reference
        result["relative_l2_error"] = float(
            (difference.norm() / reference_norm).item()
        )
        result["max_abs_error"] = float(difference.abs().max().item())
    else:
        result["relative_l2_error"] = None
        result["max_abs_error"] = None
    return result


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
    torch.set_float32_matmul_precision("highest")
    cases = []

    for scale in SCALES:
        seed_everything(torch, args.seed)
        a32 = torch.randn((size, size), device="cuda", dtype=torch.float32) * scale
        b32 = torch.randn((size, size), device="cuda", dtype=torch.float32) * scale
        torch.set_float32_matmul_precision("highest")
        reference = a32 @ b32
        rows = []
        for name, dtype_name, precision in MODES:
            torch.set_float32_matmul_precision(precision)
            dtype = dtype_for(torch, dtype_name)
            a = a32.to(dtype)
            b = b32.to(dtype)
            input_finite = bool(
                torch.isfinite(a).all().item() and torch.isfinite(b).all().item()
            )
            output = a @ b
            row = {
                "mode": name,
                "dtype": dtype_name,
                "precision": precision,
                "input_finite": input_finite,
                "input_inf_count": int(
                    (~torch.isfinite(a)).sum().item()
                    + (~torch.isfinite(b)).sum().item()
                ),
            }
            row.update(analyze(torch, reference, output))
            rows.append(row)
        cases.append({"case": f"scale_{scale:g}", "scale": scale, "modes": rows})

    # Cancellation stress: two large rank-1 terms should cancel in FP32.
    seed_everything(torch, args.seed)
    a32 = torch.randn((size, size), device="cuda", dtype=torch.float32)
    b32 = torch.randn((size, size), device="cuda", dtype=torch.float32)
    a32[:, 0] = 1e4
    b32[0, :] = 1e4
    a32[:, 1] = 1e4
    b32[1, :] = -1e4
    torch.set_float32_matmul_precision("highest")
    reference = a32 @ b32
    rows = []
    for name, dtype_name, precision in MODES:
        torch.set_float32_matmul_precision(precision)
        dtype = dtype_for(torch, dtype_name)
        a = a32.to(dtype)
        b = b32.to(dtype)
        input_finite = bool(
            torch.isfinite(a).all().item() and torch.isfinite(b).all().item()
        )
        output = a @ b
        row = {
            "mode": name,
            "dtype": dtype_name,
            "precision": precision,
            "input_finite": input_finite,
            "input_inf_count": int(
                (~torch.isfinite(a)).sum().item()
                + (~torch.isfinite(b)).sum().item()
            ),
        }
        row.update(analyze(torch, reference, output))
        rows.append(row)
    cases.append({"case": "cancellation", "scale": None, "modes": rows})
    torch.set_float32_matmul_precision("highest")

    target = write_result(
        args,
        lab_id="02_tensor_core_precision_stress",
        environment=environment,
        measurements={"matrix_size": size, "cases": cases},
        correctness={"diagnostic": True},
    )
    print(f"Wrote stress diagnostics: {target}")


if __name__ == "__main__":
    main()
