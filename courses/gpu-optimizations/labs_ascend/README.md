# GPU Performance Optimization — Ascend 910B labs

This directory is the Ascend 910B/torch_npu counterpart of
`../labs`. It currently provides Labs 01, 02, 07, and 14. The experiment
bodies are shared through `../labs_shared/`; this directory supplies the
Ascend entry points and NPU backend adapter.

## Requirements

- Ascend 910B NPU
- PyTorch plus a matching `torch_npu` package and CANN installation
- Run from an environment where `torch_npu` can be imported

## Run Lab 01

```bash
python -B 01_timing_basics.py \
  --workload small \
  --warmup 5 \
  --iterations 20 \
  --output-dir results
```

The command writes a `01_timing_basics-run-<run_id>.json` result containing:

- `host_without_sync_median_ms`: host enqueue time; not GPU completion
- `host_with_sync_median_ms`: host enqueue plus NPU execution and synchronization
- `device_events`: start/end accelerator event interval
- `npu_events`: legacy/backend-specific alias of the same event summary

## Run Lab 02

```bash
python -B 02_sync_trap.py \
  --workload small \
  --warmup 5 \
  --iterations 20 \
  --output-dir results
```

Lab 02 writes:

- `steps`: number of reduction steps
- `per_step_item_median_ms`: loop with one `.item()` per step
- `delayed_item_median_ms`: one `.item()` after batching the per-step results

## Run Lab 07

```bash
python -B 07_profile_workload.py \
  --workload small \
  --export-trace \
  --output-dir results
```

The Ascend backend uses `torch_npu.profiler` with CPU/NPU activities. The
PyTorch NVTX range API is not available on Ascend, so the regions use
`torch.profiler.record_function` labels. `torch_npu.profiler` does not expose
PyTorch's `key_averages()` summary; the result records a note and the exported
trace is the primary artifact.

## Run Lab 14

```bash
python -B 14_profiler_bottlenecks.py \
  --workload small \
  --case sync \
  --mode baseline \
  --output-dir results
```

Supported cases are `sync`, `launch`, `memory`, and `compute`; each can use
`baseline` or `optimized`.

The `optimized` launch and memory cases use `torch.compile`. On this Ascend
image the default `inductor` path requires `triton`, and the `npu` backend
requires `torchair`; if neither is installed, the backend falls back to
`aot_eager`. Override it with:

```bash
COURSE_ASCEND_COMPILE_BACKEND=npu python -B 14_profiler_bottlenecks.py ...
```

If the backend is the default `aot_eager`, the compiled path may not perform
the same operator fusion as the CUDA/Inductor path; the result records
`compile_backend` so this is visible.

## Reuse boundary

The shared experiment body is in `../labs_shared/lab01_timing_basics.py`. The
platform-specific pieces are split between:

- `npu_backend.py` — implements the shared `Backend` contract
- `ascend_common.py` — imports backend-neutral helpers from
  `../labs/common.py` and supplies NPU helpers

`ascend_common.py` overrides only the NPU-specific parts:

- `load_torch` imports `torch_npu`
- `require_course_npu` verifies an Ascend 910B
- seeding uses `torch.npu.manual_seed_all`
- timing uses `torch.npu.Event` and `torch.npu.synchronize`
- result provenance hashes the Ascend lab sources

NVTX capture from `COURSE_CAPTURE=1` is not wired for Ascend yet; the native
`torch_npu.profiler` and `record_function` path is used for profiling.

## VS Code / Pylance

`ascend_common.py` imports shared helpers with `from common` while the file
`common.py` lives in the sibling `../labs` directory. The repository's
`.vscode/settings.json` adds `courses/gpu-optimizations`,
`courses/gpu-optimizations/labs`, and
`courses/gpu-optimizations/labs_ascend` to `python.analysis.extraPaths`, so
Pylance can resolve `common`, `labs_shared`, and `ascend_common`. If you open
only `labs_ascend` as a workspace, add the corresponding parent paths to
`python.analysis.extraPaths` manually.
