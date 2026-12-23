#!/usr/bin/env python3
"""Re-run the Lab 01 RTX 4090 extended crossover sampling.

Run this with the Python interpreter that has the Lab 01 torch/CUDA
environment. It patches only the `sizes` block of the Lab 01 script in a
temporary copy, then runs the unmodified CPU, CUDA-event resident and
transfer-inclusive code paths.

Example (from this directory, with the AutoDL lab environment active):
    python reproduce.py --out-dir reproduced
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
LAB = REPO / "courses/gpu-fundamentals/labs/01_cpu_gpu_crossover.py"

RUN_SETS = [
    {
        "name": "wide",
        "sizes": [
            1024, 4096, 16384, 22479, 30841, 42313, 58054, 65536, 79649,
            109278, 149929, 205702, 262144, 282222, 387207, 531246, 728866,
            1000000, 4000000, 16000000, 32000000,
        ],
        "rounds": ["forward", "reverse", "forward"],
        "run_ids": ["c0ffee000001", "c0ffee000002", "c0ffee000003"],
    },
    {
        "name": "local-dense",
        "sizes": [
            31000, 32000, 32768, 33000, 33500, 34000, 35000, 36000, 38000,
            40000, 42000, 18000000, 20000000, 22000000, 24000000,
            26000000, 28000000, 30000000,
        ],
        "rounds": ["forward", "reverse", "forward"],
        "run_ids": ["c0ffee000011", "c0ffee000012", "c0ffee000013"],
    },
    {
        "name": "transfer",
        "sizes": [5000000, 6000000, 8000000, 10000000, 12000000, 14000000],
        "rounds": ["forward", "reverse", "forward"],
        "run_ids": ["c0ffee000021", "c0ffee000022", "c0ffee000023"],
    },
]

# These compact probe rounds are merged into the summary medians. They are
# stored as boundary/measurements.txt rather than full run JSON.
BOUNDARY_SETS = [
    {
        "sizes": [32000, 32767, 32768, 32769, 33000, 34000, 36000, 40000],
        "rounds": ["forward", "reverse", "forward"],
        "run_ids": ["c0ffee000031", "c0ffee000032", "c0ffee000033"],
    },
    {
        "sizes": [
            5000000, 6000000, 7000000, 8000000, 9000000, 10000000,
            11000000, 12000000, 13000000, 14000000, 15000000,
        ],
        # probe.txt executes forward/reverse/forward. The archived
        # boundary/measurements.txt may show a different array order because it
        # was collected from temporary JSON files rather than in execution order.
        "rounds": ["forward", "reverse", "forward"],
        "run_ids": ["c0ffee000041", "c0ffee000042", "c0ffee000043"],
    },
]


def patched_source(source: str, sizes: list[int]) -> str:
    """Replace only the script's sizes block with the requested sizes."""
    start = source.index("    sizes = ")
    end = source.index("    rows =", start)
    return source[:start] + "    sizes = " + repr(sizes) + "\n" + source[end:]


def ordered(sizes: list[int], mode: str) -> list[int]:
    if mode == "forward":
        return list(sizes)
    if mode == "reverse":
        return list(reversed(sizes))
    raise ValueError(f"unknown round mode: {mode}")


def run_lab(source: str, sizes: list[int], out_dir: Path, run_id: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / LAB.name
        script.write_text(patched_source(source, sizes))

        env = os.environ.copy()
        labs = str(LAB.parent)
        env["PYTHONPATH"] = labs + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["COURSE_CAPTURE"] = "0"
        env["COURSE_ALLOW_RTX4090"] = "1"
        env["COURSE_RUN_ID"] = run_id
        # The measured run had OMP_NUM_THREADS unset; keep that condition.
        env.pop("OMP_NUM_THREADS", None)

        cmd = [
            sys.executable,
            "-B",
            str(script),
            "--warmup",
            "10",
            "--iterations",
            "30",
            "--workload",
            "small",
            "--seed",
            "17",
            "--output-dir",
            str(out_dir),
        ]
        print(f"run {run_id}: sizes={len(sizes)} mode={'reverse' if sizes == sorted(sizes, reverse=True) else 'forward'}")
        subprocess.run(cmd, cwd=REPO, env=env, check=True)

    result = out_dir / f"01_cpu_gpu_crossover-run-{run_id}.json"
    if not result.is_file():
        raise RuntimeError(f"expected result file was not created: {result}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=HERE / "reproduced",
        help="new output directory (default: ./reproduced)",
    )
    args = parser.parse_args()
    args.out_dir = args.out_dir.expanduser().resolve()

    if not LAB.is_file():
        raise SystemExit(f"Lab 01 source not found: {LAB}")
    source = LAB.read_text()

    raw_out = args.out_dir / "raw"
    if raw_out.exists() and any(raw_out.iterdir()):
        raise SystemExit(f"output directory is not empty: {raw_out}")

    for run_set in RUN_SETS:
        for mode, run_id in zip(run_set["rounds"], run_set["run_ids"]):
            sizes = ordered(run_set["sizes"], mode)
            print(f"[{run_set['name']}] {mode} {len(sizes)} sizes")
            run_lab(source, sizes, raw_out, run_id)

    boundary_rounds = []
    for probe_set in BOUNDARY_SETS:
        for mode, run_id in zip(probe_set["rounds"], probe_set["run_ids"]):
            sizes = ordered(probe_set["sizes"], mode)
            print(f"[boundary] {mode} {len(sizes)} sizes")
            with tempfile.TemporaryDirectory() as tmp:
                result = run_lab(source, sizes, Path(tmp), run_id)
                data = json.loads(result.read_text())
                boundary_rounds.append(data["measurements"]["sizes"])

    boundary_dir = args.out_dir / "boundary"
    boundary_dir.mkdir(parents=True, exist_ok=True)
    boundary_file = boundary_dir / "measurements.txt"
    boundary_file.write_text(
        json.dumps(boundary_rounds, separators=(",", ":")) + "\n"
    )
    print(f"wrote {len(boundary_rounds)} boundary probe rounds to {boundary_file}")
    print(f"raw output: {raw_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
