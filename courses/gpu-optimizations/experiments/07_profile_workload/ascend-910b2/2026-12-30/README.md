# Lab 07 Ascend extension — 2026-12-30

Status: **measured on Ascend 910B2**. This is an extension of the original
Lab 07 profiling workload; the original five-op BF16 chain is unchanged:

```text
hidden = x @ weight
loss   = gelu(hidden).float().square().mean()
```

with `x: (64, W)`, `weight: (W, W)`, both `bfloat16`, seed `17`.

## Environment

| Item | Value |
|---|---|
| Device | Ascend910B2, 64 GB HBM class (torch reports 61.0 GiB) |
| CANN | 9.0.0 |
| torch / torch_npu | 2.10.0+cpu / 2.10.0 |
| npu-smi | 25.5.6 |
| Host | Kunpeng-920, aarch64 Linux 5.15 |
| Profiler | `torch_npu.profiler`, `ProfilerLevel.Level1`, `AiCMetrics.PipeUtilization` |
| msprof op | CANN 9.0.0; `--aic-metrics=Default,Occupancy,Roofline` |

## What was run

### 1. Small/large five-op profiling

- `small`: `W=2048`
- `large`: `W=8192`
- 5 warmups outside the profiler, 20 measured iterations
- `torch_npu.profiler` Level1 + PipeUtilization
- `tensorboard_trace_handler` output: full MindStudio Insight-importable
  directory, including `ASCEND_PROFILER_OUTPUT/kernel_details.csv` and
  `trace_view.json`
- The profiler uses `schedule(wait=0, active=20, warmup=0, repeat=1,
  skip_first=0)` and one `prof.step()` per measured iteration. The "profiler
  won't be using warmup" warning is expected because the five warmups are
  deliberately outside the profiler.

The same profiling command was also run for the width sweep so that Cube/MTE
metrics are available for every width:

| label | width | purpose |
|---|---:|---|
| `width_256` | 256 | width sweep |
| `width_512` | 512 | width sweep / msprof-op probe |
| `width_1024` | 1024 | width sweep |
| `small` | 2048 | small workload / width sweep / msprof-op probe |
| `width_4096` | 4096 | width sweep |
| `large` | 8192 | large workload / width sweep / msprof-op probe |
| `width_16384` | 16384 | width sweep |

### 2. Independent no-profiler MatMul sweep

[`scripts/measure_matmul_sweep.py`](scripts/measure_matmul_sweep.py) measures
only `x @ weight` with `torch.npu.Event`, 5 warmups and 20 measured iterations.
It is run outside any profiler. Correctness is checked against a full CPU
float32 reference (`x_cpu @ weight_cpu`), using `rtol=2e-2`, `atol=1.0`; the
reported relative L2 is `||npu - reference|| / ||reference||`.

### 3. msprof-op hardware/Roofline probe

[`scripts/msprof_op_matmul.py`](scripts/msprof_op_matmul.py) is a small PyTorch
MatMul application. For `W=512, 2048, 8192` it was run under:

```bash
msprof op \
  --output=<output-dir> \
  --launch-count=1 \
  --warm-up=0 \
  --kernel-name=MatMul \
  --aic-metrics=Default,Occupancy,Roofline \
  python3 -B msprof_op_matmul.py --width <W> --warmup 0 --iterations 1
```

`--kernel-name=MatMul` is required for this workload. A first 512 probe without
it profiled the preceding `Cast` kernel; the probe output and log are retained
in the raw archive, and the final 512/2048/8192 runs use the MatMul kernel.

The successful runs generated `PipeUtilization.csv`,
`ArithmeticUtilization.csv`, `Memory.csv`, `MemoryL0.csv`, `MemoryUB.csv`,
`L2Cache.csv`, `ResourceConflictRatio.csv`, `OpBasicInfo.csv`, and
`visualize_data.bin` (the MindStudio Insight import artifact).

## Validation

[`results/validation.json`](results/validation.json) reports `all_passed=true`:

- each of the 7 final profile directories has **100 kernel rows** (20 measured
  iterations × 5 operations), exactly 20 rows for each of MatMul, Gelu, Cast,
  Pows, and ReduceMean;
- required PipeUtilization fields are present (`aic_mac_ratio`,
  `aiv_vec_ratio`, `aic_scalar_ratio`, `aiv_scalar_ratio`, MTE ratios,
  `Duration(us)`, `cube_utilization(%)`);
- for small/large, MatMul Cube and MTE metrics are nonzero, while the vector
  operations have nonzero AIV Vector/Scalar/MTE metrics;
- every profile directory contains `trace_view.json` and `kernel_details.csv`;
- the analysis gate requires exactly the seven unique widths and 20 samples per
  operation/group (and 20 measured sweep iterations); a missing or duplicate
  group fails the analyzer with a nonzero exit code;
- every `matmul_sweep.json` row must contain exactly 20 positive, finite
  `samples_ms` values; a truncated or non-positive sample list fails the
  analyzer with a nonzero exit code;
- all seven no-profiler sweep rows have finite results, pass allclose, and
  relative L2 is about `1.65e-3`;
- the three msprof-op runs contain `visualize_data.bin` and a non-empty
  Roofline summary.

Selected small/large `kernel_details.csv` files are committed under
[`data/`](data/); full raw profiles remain outside the repository.

## Small/large five-op profile

The table below reports medians over the 20 measured rows per operation.
`Cube MAC%` is `aic_mac_ratio`; `Vector%` is `aiv_vec_ratio`; `Scalar%` uses
`aic_scalar_ratio` for the cube MatMul and `aiv_scalar_ratio` for vector ops;
`MTE1%` is AIC MTE1; `MTE2%` and `MTE3%` use AIC MTE2 for MatMul and AIV
MTE2/MTE3 for vector ops. `cube_utilization(%)` is reported separately in
[`results/profile_five_op_small_large.csv`](results/profile_five_op_small_large.csv).

### small (W=2048)

| Op | Median duration (us) | Cube MAC% | Vector% | Scalar% | MTE1% | MTE2% | MTE3% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cast | 6.03 | 0.00 | 1.30 | 22.50 | 0.00 | 17.90 | 28.00 |
| Gelu | 6.72 | 0.00 | 13.00 | 20.95 | 0.00 | 12.85 | 9.90 |
| MatMulV2 | 8.56 | 38.55 | 0.00 | 44.00 | 50.25 | 73.15 | 0.00 |
| Pows | 7.39 | 0.00 | 1.05 | 31.15 | 0.00 | 34.40 | 10.85 |
| ReduceMean | 13.95 | 0.00 | 2.85 | 45.60 | 0.00 | 7.40 | 2.20 |

### large (W=8192)

| Op | Median duration (us) | Cube MAC% | Vector% | Scalar% | MTE1% | MTE2% | MTE3% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cast | 6.76 | 0.00 | 2.30 | 16.75 | 0.00 | 32.50 | 36.45 |
| Gelu | 8.12 | 0.00 | 27.50 | 14.00 | 0.00 | 20.05 | 8.30 |
| MatMulV2 | 76.36 | 59.55 | 0.00 | 47.60 | 80.90 | 93.75 | 0.00 |
| Pows | 8.18 | 0.00 | 1.80 | 20.50 | 0.00 | 40.10 | 7.60 |
| ReduceMean | 13.00 | 0.00 | 8.90 | 62.05 | 0.00 | 32.50 | 2.80 |

For `large`, MatMul Cube utilization is `cube_utilization(%)=63.39` and
MTE2 pipe ratio is 93.75%; the remaining vector stages are much shorter
(6.8–13.0 us each). For `small`, MatMul Cube utilization is 57.04% and MTE2 is
73.15%.

## Width sweep

### MatMul timing, Cube, and MTE

`No-profiler event median` is the `torch.npu.Event` median around one
`x @ weight` per iteration. `Profile MatMul kernel` is the median profiler
kernel duration over 20 measured rows; Cube/MTE below are the corresponding
PipeUtilization medians. `Eff TFLOPS = 2 * 64 * W * W / (median_ms * 1e-3) /
1e12`.

| W | No-profiler event median (ms) | Profile MatMul kernel median (us) | Cube MAC% | cube_util% | MTE1% | MTE2% | Scalar% | Eff TFLOPS | Rel L2 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 0.10272 | 3.53 | 4.65 | 42.75 | 10.00 | 28.15 | 69.35 | 0.08 | 0.001652 |
| 512 | 0.10051 | 4.40 | 8.70 | 47.40 | 26.85 | 37.40 | 66.50 | 0.33 | 0.001663 |
| 1024 | 0.10478 | 9.11 | 9.10 | 62.62 | 14.30 | 60.05 | 37.95 | 1.28 | 0.001663 |
| 2048 | 0.10660 | 8.56 | 38.55 | 57.04 | 50.25 | 73.15 | 44.00 | 5.04 | 0.001650 |
| 4096 | 0.10339 | 20.33 | 57.30 | 62.18 | 80.05 | 84.95 | 52.00 | 20.77 | 0.001661 |
| 8192 | 0.10833 | 76.36 | 59.55 | 63.39 | 80.90 | 93.75 | 47.60 | 79.29 | 0.001657 |
| 16384 | 0.44567 | 422.13 | 29.20 | 90.28 | 34.00 | 98.30 | 19.85 | 77.10 | 0.001665 |

The no-profiler event timing includes host enqueue/event overhead; on this
setup its floor is about 0.10 ms. That is why widths 256–8192 cluster near
0.10 ms while the profiler kernel duration scales from 3.53 us to 76.36 us.
At 16384 the matmul exceeds the event floor and the no-profiler median rises
to 0.446 ms. The profiler-based Cube/MTE data therefore uses the kernel rows,
not the event medians.

The effective TFLOPS values above deliberately use the no-profiler event
median, as requested; they are not kernel-only TFLOPS. For example, using the
profile MatMul kernel duration for W=8192 would give about
`8.59e9 / 76.36e-6 / 1e12 = 112.5` TFLOPS, but that is not the reported
no-profiler timing.

### Four figures

- [MatMul event latency](plots/matmul_latency.png) — median and p90, no profiler
- [Effective TFLOPS](plots/matmul_effective_tflops.png) — no-profiler median
  and shape-based FLOPs
- [Cube metrics](plots/cube_pipe_metrics.png) — `aic_mac_ratio` and
  `cube_utilization(%)`, both in percent
- [MTE metrics](plots/mte_pipe_metrics.png) — AIC MTE1/MTE2 PipeUtilization
  ratios for the MatMul kernel

`cube_utilization(%)` and `aic_mac_ratio` are different definitions and are
both plotted:

- `aic_mac_ratio`: the Cube MAC instruction-cycle ratio within the AI Core's
  measured cycles.
- `cube_utilization(%)`: the profiler's Cube operator utilization metric,
  normalized over the chip's cube cores. `Block Num` is 16 at widths
  256/512/2048/4096/8192, 22 at 1024, and 24 at 16384 (where the kernel changes
  from MatMulV2 to MatMulV3), so the two lines should not be interpreted as
  the same quantity.

## Roofline / msprof-op probe

### Method and evidence

`msprof op` is usable on this 910B2 with the command in section 3. It reports
qualitative Roofline and Performance Summary text and writes
`visualize_data.bin` plus the per-core metric CSVs. The CLI does **not** print a
numeric roofline ceiling in its text output; the numeric ceiling below is
derived from the shape's ideal byte count and a published device ceiling, with
the msprof evidence kept alongside it. MindStudio Insight is not installed on
the Mac, so the `visualize_data.bin` files remain in the raw archive for the
user's own Insight import.

The tool labels the bottleneck:

| W | msprof op RoofLine Summary | Profile reports |
|---:|---|---|
| 512 | `latency bound:pipeline caused` | MTE1/2/3 active bandwidth <80%; aicore compute usage <20% |
| 2048 | `latency bound:memory caused` | MTE1/2/3 active bandwidth <80%; aicore compute usage <20% |
| 8192 | `latency bound:memory caused` | MTE1/2/3 active bandwidth <80% |

### Arithmetic intensity and ceiling basis

For one `x(64,W) @ weight(W,W)` BF16 matmul:

```text
FLOPs = 2 * 64 * W^2
ideal bytes = 2 * (64*W + W*W + 64*W)
AI = FLOPs / ideal bytes = 64*W / (W + 128)
```

The published Atlas 800T A2 AI processor specification lists 64 GB HBM,
`1600 GB/s` HBM bandwidth, and `313` or `376 TFLOPS@FP16` depending on the
configured model option. Assuming BF16 Cube throughput is the corresponding
FP16 class value, the compute/bandwidth ridge is `195.6–235 FLOP/byte`.
The three Roofline widths have ideal AI `51.2–63.0 FLOP/byte`; across the full
width sweep the range is `42.67–63.50 FLOP/byte`. All are below both ridge
values, so the ideal model is **memory-bound**:

```text
ideal memory bound (us) = ideal bytes / (1600 * 1e9) * 1e6
optimistic compute bound (us) = FLOPs / (376 * 1e12) * 1e6
```

The msprof `Memory.csv` GM traffic totals are larger than the ideal byte
count. Those GM counters are a memory-pipeline aggregate and do not separate
L2 hits from HBM traffic; they are therefore used only as an **estimated**
traffic proxy under the assumption that all counted GM bytes map to HBM. The
table below reports both the ideal AI and this GM-traffic estimate, its
bandwidth calculation, and the ideal/GM-estimate memory-bound times. `msprof
task` is the single profiled MatMul task duration.

| W | Ideal AI (FLOP/B) | GM-traffic AI (FLOP/B) | msprof task (us) | GM traffic (GB/s, estimate) | Ideal mem bound (us) | GM-estimate mem bound (us) | msprof TFLOPS | Roofline |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 512 | 51.200 | 13.803 | 5.08 | 478.5 | 0.410 | 1.519 | 6.61 | pipeline |
| 2048 | 60.235 | 41.776 | 15.90 | 808.3 | 5.571 | 8.032 | 33.77 | memory |
| 8192 | 63.015 | 50.880 | 118.78 | 1421.3 | 85.197 | 105.517 | 72.32 | memory |

At W=8192 the GM-traffic estimate is 1.42 TB/s. If those GM bytes were all
served from HBM, this would correspond to about 89% of the published 1.6 TB/s
ceiling; that is an **estimate, not a proven measured HBM utilization**,
because L2 hits are not separated. The GM-estimate memory bound (105.517 us)
is 88.8% of the 118.78 us profiled task, i.e. the task duration is 12.57%
above that bound. The msprof tool itself reports `latency bound:memory
caused` for this width.

At 512 the tool reports `latency bound:pipeline caused`; at 2048 it reports
`latency bound:memory caused`. The ideal and GM-estimate bounds are smaller
than the single-task durations in all three cases. We report the tool's
classifications and the numeric estimates without attributing the gap to
tiling, launch, occupancy, or other unmeasured causes.

For comparison, the no-profiler event medians for 512/2048/8192 are
0.10051/0.10660/0.10833 ms. Those include the host-event overhead floor; they
are not the same measurement as the profiled MatMul task durations.

The official hardware specification used for the ceiling is:
[Atlas 800T A2 AI processor technical specifications](https://support.huawei.com/enterprise/zh/doc/EDOC1100317202/f3dba488).

## Reproduce

The scripts are in [`scripts/`](scripts/). On the NPU host:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
ROOT=/data/lab07-ascend-expansion-2026-12-30
cd "$ROOT/scripts"

# small/large; repeat with the other widths/labels for the full sweep
python3 -B profile_five_op.py \
  --width 2048 --label small --warmup 5 --iterations 20 \
  --output-root "$ROOT/profiles/small"
python3 -B profile_five_op.py \
  --width 8192 --label large --warmup 5 --iterations 20 \
  --output-root "$ROOT/profiles/large"

# independent no-profiler timing and CPU-reference correctness
python3 -B measure_matmul_sweep.py \
  --warmup 5 --iterations 20 \
  --output "$ROOT/timing/matmul_sweep.json"

# msprof-op Roofline probe
msprof op \
  --output="$ROOT/msprof_op/width_512_matmul" \
  --launch-count=1 --warm-up=0 --kernel-name=MatMul \
  --aic-metrics=Default,Occupancy,Roofline \
  python3 -B msprof_op_matmul.py --width 512 --warmup 0 --iterations 1
```

After copying the raw archive to the Mac, regenerate the committed tables and
validation:

```bash
RAW_ROOT=/path/to/raw-lab07-extension
python3 scripts/analyze_lab07_extension.py --raw-root "$RAW_ROOT"
python3 scripts/plot_lab07_extension.py   # requires matplotlib
```

The raw profile directories are the complete MindStudio Insight importable
directories. The raw archive also includes full `trace_view.json`,
`visualize_data.bin`, logs, and the environment capture. The raw archive was
verified with its SHA-256 manifest; the same manifest is copied to
[`checksums/SHA256SUMS`](checksums/SHA256SUMS).

## Limitations / notes

- No Mac MindStudio Insight installation was performed; `visualize_data.bin`
  and the full raw directories are left for the user's Insight import.
- The msprof-op numeric ceiling is derived from the published spec because the
  CLI text output does not expose numeric ridge/ceiling values. The qualitative
  `RoofLine Summary Report` is retained verbatim. The 313 TFLOPS option would
  lower the compute ceiling and raise the ridge to 195.6 FLOP/B, still above
  every measured ideal AI.
- `cube_utilization(%)`, `aic_mac_ratio`, and the various AIC/AIV MTE ratios
  are different metrics; the plots and CSV columns preserve their names.
- For MatMul rows, AIV Vector is zero because the cube kernel runs on AI_CORE.
  The vector stages have nonzero AIV Vector/Scalar/MTE metrics in the
  small/large table.
- The no-profiler event timing is a per-iteration end-to-end event interval and
  includes host dispatch overhead; see the event-floor discussion above.
- `msprof op` used one launch (`--launch-count=1`, `--warm-up=0`) for
  Roofline evidence; it is not a 20-iteration latency measurement.
- The first 512 msprof-op attempt selected `Cast` because no kernel filter was
  supplied; that raw probe is retained, and the final results use
  `--kernel-name=MatMul`.
- The full raw data is on the Mac outside this repository; no large raw
  directories, credentials, or external endpoints are committed.
