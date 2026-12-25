# Lab 07 on Ascend 910B2 — 2026-12-25

## Environment

| Item | Value |
|---|---|
| Device | Ascend910B2 |
| Device family | Ascend 910B |
| NPU memory | 61.0 GiB |
| CANN | 9.0.0 |
| Driver / npu-smi | 25.5.6 |
| PyTorch | 2.10.0+cpu |
| torch_npu | 2.10.0 |
| Backend | npu |
| Host | aarch64 Linux |

## Commands

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh

cd courses/gpu-optimizations/labs_ascend

python3 -B 07_profile_workload.py \
  --workload small \
  --warmup 5 \
  --iterations 20 \
  --export-trace \
  --output-dir results

python3 -B 07_profile_workload.py \
  --workload large \
  --warmup 5 \
  --iterations 20 \
  --export-trace \
  --output-dir results
```

## Results

| workload | run id | warmup | iterations | trace exported | finite loss | trace events | CPU op events | NPU kernel events | train_step regions | matmul kernel median |
|---|---|---|---:|---|---|---:|---:|---:|---:|---:|
| small | `59b3dd3b02e1` | 5 | 20 | yes | yes | 2937 | 500 | 100 | 20 | 8.26 µs |
| large | `97c9bc2add8d` | 5 | 20 | yes | yes | 2813 | 500 | 100 | 20 | 76.72 µs |

Raw files:

- [`raw/07_profile_workload-run-59b3dd3b02e1.json`](raw/07_profile_workload-run-59b3dd3b02e1.json) — small
- [`raw/07_profile_workload-run-97c9bc2add8d.json`](raw/07_profile_workload-run-97c9bc2add8d.json) — large
- [`traces/07-profile-run-59b3dd3b02e1/trace.json`](traces/07-profile-run-59b3dd3b02e1/trace.json) — small trace
- [`traces/07-profile-run-97c9bc2add8d/trace.json`](traces/07-profile-run-97c9bc2add8d/trace.json) — large trace

Machine-readable summary: [`summary.csv`](summary.csv).

Both results record `implementation_sha256`:

```text
7340d02708be3bf641b74d8fe02a78c7b63cb1a3a0e741f4d9e34ce444b43f67
```

That fingerprint matches the current `labs_ascend` entry point, the NPU
backend, `ascend_common.py`, the shared Lab 07 core, and the shared helpers.

## How to read `trace.json`

The exported file is a Chrome trace-like JSON document. For Ascend it is a
top-level JSON array of events, not a summary object. Load it into
`chrome://tracing` or Perfetto to inspect the timeline.

Each event describes a span or a point in time. The most useful fields are:

| Field | Meaning |
|---|---|
| `ph` | Event phase: `X` is a complete span with a duration; `C` is a counter sample; `s`/`f` are flow start/finish markers; `M` is metadata |
| `name` | Event name, for example a PyTorch op, an annotation, or an NPU kernel |
| `cat` | Category; `cpu_op` is host-side, `None` is used for NPU kernel events in this export |
| `pid`, `tid` | Process and thread identifiers; `M` events give their human-readable names |
| `ts` | Start timestamp; in this Ascend export it is microseconds since the Unix epoch |
| `dur` | Duration in microseconds |
| `args` | Event-specific metadata such as tensor shapes, stream id, task id, or correlation ids |

### Process rows

The metadata events create several rows:

- `Python` / `CPU`: host-side PyTorch work.
- `Ascend Hardware` / `Stream 46` / `NPU 0`: device kernel execution.
- `QoS`, `HBM`, `NPU MEM`, `Acc PMU`, `AI Core Freq`, `LLC`, and
  `Overlap Analysis`: hardware/queue measurements and analysis views.
- `HostToDevice`, `async_npu`, `async_task_queue`, `enqueue`, and `dequeue`
  events describe the host-to-NPU queue and data-transfer path.

### Step annotations and kernels

The profiler captured the 20 measured iterations, not the warmup calls. In each
trace there are:

- 20 `train_step` regions;
- 20 `projection` regions and 20 `activation_and_reduction` regions nested
  inside them;
- 100 NPU kernel events: 20 each of matmul, GELU, cast, square/pow, and mean.

The small trace's matmul kernel median is 8.26 µs; the large trace's is
76.72 µs. The mean kernel is around 13.5 µs on both workloads. These are
single-run trace observations, not a latency benchmark.

The `projection` annotation wraps the matmul; `activation_and_reduction`
wraps GELU, cast, square/pow, and mean. The metadata `Input Dims` on the CPU
matmul events records the tensor shapes, so a small trace shows
`64,2048;2048,2048` while a large trace shows `64,8192;8192,8192`.

### Host-to-device flow

The complete host-to-device path is visible as a chain of events:

```text
CPU enqueue
  -> async_task_queue / enqueue
  -> dequeue / async_npu
  -> Ascend Hardware kernel
```

Flow and correlation fields (`id`, `correlation_id`, `connection_id`) link the
CPU launch to the corresponding NPU queue and device work. This is useful for
answering whether a gap is host-side launch overhead, queue delay, or actual
device execution time.

## Notes

- `torch_npu.profiler` does not expose PyTorch's `key_averages()` table, so
  `top_device_table` and `top_npu_table` contain a note and the trace is the
  primary artifact.
- The profiler emitted its default AIC-metrics and schedule warnings during
  these runs; the trace was still exported and both `finite_loss` checks
  passed.
- The raw JSON files are the recorded outputs for the two measured workloads;
  the traces contain the corresponding timeline data.
