#!/usr/bin/env python3
"""Small PyTorch MatMul application for the msprof-op Roofline probe.

This launches the same BF16 MatMul shapes used by the Lab 07 extension:
x(64, width) @ weight(width, width). It is run under ``msprof op`` for the
selected widths (512, 2048, 8192).
"""

from __future__ import annotations

import argparse

import lab07_common as common


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--seed", type=int, default=common.DEFAULT_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.warmup < 0 or args.iterations <= 0:
        raise SystemExit("warmup must be >= 0 and iterations must be > 0")
    torch, torch_npu = common.require_runtime()
    common.print_environment(torch, torch_npu)
    x, weight = common.build_inputs(torch, args.width, args.seed)
    for _ in range(args.warmup):
        result = x @ weight
    torch.npu.synchronize()
    for _ in range(args.iterations):
        result = x @ weight
        torch.npu.synchronize()
    print(f"MatMul width={args.width} iterations={args.iterations}", flush=True)


if __name__ == "__main__":
    main()
