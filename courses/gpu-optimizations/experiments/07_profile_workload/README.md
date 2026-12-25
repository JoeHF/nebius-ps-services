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

### NVIDIA RTX 4090

The 4090 comparison has not been recorded yet. When available, place it under
`nvidia-rtx4090/<date>/` and add its results to this table.
