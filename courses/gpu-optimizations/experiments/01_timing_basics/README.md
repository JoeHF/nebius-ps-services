# Lab 01: timing basics

This lab compares three ways of reading timing from a host-driven matrix
multiply:

1. `host_without_sync`: measure only the host time spent submitting the work
2. `host_with_sync`: measure host submission plus synchronization
3. device events: record start and end events on the accelerator timeline

## Results by platform

### Ascend 910B2

Run date: 2026-12-25  
Result directory: [`ascend-910b2/2026-12-25/`](ascend-910b2/2026-12-25/)

| workload | matrix | host_without_sync | host_with_sync | device event median |
|---|---:|---:|---:|---:|
| small | 2048 | 0.0217 ms | 0.1200 ms | 0.1033 ms |
| large | 8192 | 0.0235 ms | 3.7728 ms | 3.7714 ms |

### NVIDIA RTX 4090

The 4090 comparison has not been recorded yet. When available, place it under
`nvidia-rtx4090/<date>/` and add its results to this table.

## Interpretation

The Ascend results show the expected ordering:

```text
host_without_sync < device events < host_with_sync
```

- `host_without_sync` is only the CPU enqueue time; it does not wait for the
  matrix multiply to finish.
- `host_with_sync` includes host submission, device execution, and host
  synchronization overhead.
- The event measurement stays on the device timeline between two recorded
  events. As discussed in the timing analysis, host launch gaps can still
  appear as device idle time inside that interval.

This comparison is about measurement semantics, not about one accelerator
being faster than another. Use the raw environment and timing files when
comparing the 4090 and 910B2 runs.

The current summary uses the shared-core runs. Earlier pre-refactor raw files
are kept under `ascend-910b2/2026-12-25/raw/pre-shared-core/` for traceability.
