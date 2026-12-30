# Lab 07: profiling workload

This lab runs a small labeled training step and records it so the system and
kernel timeline can be inspected. It is not a timing table: the primary
artifacts are the captured trace and the result JSON.

## Results by platform

### Ascend 910B2

Run date: 2026-12-25

Result directory: [`ascend-910b2/2026-12-25/`](ascend-910b2/2026-12-25/)

| workload | iterations | trace exported | finite loss | trace events | NPU kernel events | train_step regions |
|---|---:|---|---|---:|---:|---:|
| small | 20 | yes | yes | 2937 | 100 | 20 |
| large | 20 | yes | yes | 2813 | 100 | 20 |

Both runs used `torch_npu.profiler` with CPU and NPU activities. The exact
trace counts and the trace-derived kernel observations are in the
[run README](ascend-910b2/2026-12-25/README.md).

`torch_npu.profiler` does not expose PyTorch's `key_averages()` table, so the
result JSON records the trace artifact rather than a CUDA-style operator
table.

### Ascend 910B2 extension

Run date: 2026-12-30

Result directory: [`ascend-910b2/2026-12-30/`](ascend-910b2/2026-12-30/)

This extension keeps the original five-op BF16 workload and adds:

- `torch_npu.profiler` Level1 + PipeUtilization for the small/large workloads
  and the full width sweep, with complete MindStudio Insight importable
  directories;
- independent no-profiler MatMul event timing and CPU-reference correctness for
  widths 256–16384;
- `msprof op` hardware-depth and Roofline probes at widths 512/2048/8192;
- validation, four figures, and the derived tables in the
  [extension README](ascend-910b2/2026-12-30/README.md).

### NVIDIA RTX 4090

The 4090 comparison has not been recorded yet. When available, place it under
`nvidia-rtx4090/<date>/` and add its results to this table.
