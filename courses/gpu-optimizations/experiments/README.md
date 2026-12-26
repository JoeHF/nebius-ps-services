# GPU Optimization experiment records

This directory stores measured results separately from the runnable lab code.

## Layout

```text
experiments/<lab>/<platform>/<date>/
```

- `<lab>`: lab id, for example `01_timing_basics`
- `<platform>`: observed accelerator family, for example `nvidia-rtx4090` or
  `ascend-910b2`
- `<date>`: local run date in `YYYY-MM-DD` form; append a batch suffix if
  multiple batches are recorded on one day

The runnable code remains in:

- `../labs/` for the CUDA implementation
- `../labs_ascend/` for the Ascend implementation
- `../labs_shared/` for shared experiment bodies and the backend contract

The experiment directory contains the raw JSON results, summaries, charts, and
the commands/environment notes needed to interpret them. It does not copy the
lab source code.

## Platform naming

Use the observed device name rather than a generic `gpu` or `npu` label:

```text
nvidia-rtx4090
ascend-910b2
```

If a second device revision is used, add a suffix to the platform directory
rather than mixing both revisions in one run directory.

## Cross-platform conventions

- Keep the same `lab_id` and the same metric names across platforms where
  possible.
- New runs using the shared core write a backend-neutral `device_events`
  field and retain the legacy backend-specific field (`cuda_events` or
  `npu_events`) for existing dashboards. The raw Ascend results dated
  2026-12-25 predate this refactor and contain `npu_events` only.
- With `device_events`, the backend can be selected from `environment.backend`
  (`cuda` or `npu`).
- Record the device, driver/runtime, PyTorch, and backend versions in each run
  README.
- Keep machine-specific paths, hostnames, and credentials out of result JSON.
- Put the command that produced the result in the run README; the result's
  implementation hash is not a substitute for the exact command and settings.

## Current records

- `01_timing_basics/ascend-910b2/2026-12-25/`: Ascend 910B2 Lab 01 results
  (pre-shared-core runs are kept under `raw/pre-shared-core/`)
- `02_sync_trap/ascend-910b2/2026-12-25/`: Ascend 910B2 Lab 02 results
- `07_profile_workload/ascend-910b2/2026-12-25/`: Ascend 910B2 Lab 07 result
  JSON and exported profiling traces
- `14_profiler_bottlenecks/ascend-910b2/2026-12-26/`: Ascend 910B2 Lab 14
  launch RSI rounds, final validation, and profiles
- NVIDIA RTX 4090 results for Labs 01, 02, 07, and 14 are not recorded here
  yet;
  add them under `01_timing_basics/nvidia-rtx4090/`,
  `02_sync_trap/nvidia-rtx4090/`, `07_profile_workload/nvidia-rtx4090/`,
  and `14_profiler_bottlenecks/nvidia-rtx4090/`.

The current Lab 01 and Lab 02 Ascend raw files predate the shared-source
provenance contract. Their recorded fingerprints do not match the current
HEAD, and no matching source snapshot was preserved. The exact acquisition
revisions are unknown; the raw measurements are retained unchanged. See each
run README for the recorded hashes and impact.
