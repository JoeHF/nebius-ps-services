# Native Qwen4-35B-A3B baseline — 2026-12-26

Status: **measured**. This is the first real baseline on the Ascend 910B2
service after the native OPP fix. It uses the official non-thinking request
switch. No compatibility fallback is active in the measured service.

These are **short reachability probes** (2 completion tokens each), not a
sustained-decoding or production-load measurement. A separate 64-token
streaming generation check is in
[`sustained_decode_results.md`](sustained_decode_results.md).

## Service configuration

- Model: `Qwen4-35B-A3B` (`Eco-Tech/Qwen4-35B-A3B-w4a8`, 14 safetensors)
- Device: one Ascend 910B2, 64 GB HBM
- vLLM-Ascend `0.1.dev1+g65ada0c40`, image CANN 9.3.0, torch_npu
  `2.10.0.post7`
- TP1, `--max-model-len 8192`, `--max-num-seqs 1`,
  `--max-num-batched-tokens 4096`, `--gpu-memory-utilization 0.90`,
  `--quantization ascend`, `--enable-prefix-caching`, `--reasoning-parser qwen4`,
  Engram CPU offload, `--enforce-eager`
- Endpoint: `http://127.0.0.1:8000/v1` (remote loopback only)
- Native operator setup: copied `custom_transformer` and `fla_probe` vendors
  with both `ASCEND_CUSTOM_OPP_PATH` and `LD_LIBRARY_PATH`; see
  [`scripts/setup_native_opp.sh`](scripts/setup_native_opp.sh).

## Measurement setup

- Client: [`scripts/benchmark_openai.py`](scripts/benchmark_openai.py)
- Mode: chat completions, `temperature=0`, `top_p=1`, `max_tokens=32`
- Official non-thinking switch:
  `chat_template_kwargs: {"enable_thinking": false}`
- Prompt: `Reply with exactly: OK`
- Expected answer: substring `OK`
- Warmup: 2 requests with a **different** prompt, excluded from measured
  statistics
- Measured requests: 8 per configuration
- Concurrency: client concurrency 1 or 4
- Memory: `--npu-memory` samples `npu-smi info` during the measured window
- Raw response text, per-request timings, and warmup records are retained in
  the JSON files.

Because the server is configured with `max_num_seqs=1`, **concurrency 4 does
not execute four requests concurrently on the NPU**. It submits four client
requests; the server queues them. The higher E2E/TTFT at concurrency 4 is
therefore queueing behavior, not parallel decode throughput.

## Results

All four configurations had **8/8 successes**, failure rate **0**, and
**8/8 answer matches**. No reasoning content was observed.

| Mode | Client concurrency | TTFT median / p90 | E2E median / p90 | TPOT median / p90 | Request throughput | Output-token throughput |
|---|---:|---:|---:|---:|---:|---:|
| non-streaming | 1 | n/a | 841.945 / 874.849 ms | n/a | 1.179714 req/s | 2.359427 tok/s |
| non-streaming | 4 | n/a | 3416.713 / 3452.285 ms | n/a | 1.165118 req/s | 2.330237 tok/s |
| streaming | 1 | 588.044 / 592.454 ms | 877.505 / 883.452 ms | 289.751 / 291.764 ms | 1.138302 req/s | 2.276604 tok/s |
| streaming | 4 | 3239.873 / 3245.458 ms | 3537.440 / 3545.039 ms | 297.568 / 299.580 ms | 1.129196 req/s | 2.258391 tok/s |

Additional facts from the same runs:

- Input/output tokens per measured request: 28 prompt / 2 completion.
- Streaming TTFT is measured at the first non-empty content chunk. Metadata-only
  and role-only chunks are excluded: the first streaming record has
  `first_role_ms=587.038`, `first_content_ms=587.115`, one role-only chunk, and
  one usage-only chunk.
- Non-streaming TTFT is recorded as `null`; only E2E is observable.
- TPOT uses `(e2e_ms - ttft_ms) / (completion_tokens - 1)`.
- HBM usage during measurement was about **57,200 MB / 65,536 MB**.
- The server had `--enable-prefix-caching` enabled and the same prompt was
  repeated. The first request of a run and later cache-hit requests are all
  present in the raw records; warmup used a different prompt.
- The final measured records start at `09:40:58 UTC` and end at
  `09:41:32 UTC`. A preceding smoke run was excluded.

## Reviewer acceptance (not part of the baseline)

An independent reviewer tested the service over an SSH tunnel during the
window `09:39–09:40:18 UTC` and reported two successful real requests:

- Non-streaming: `chatcmpl-82cced670e644d20`; asked to compute `22 + 17`;
  returned `239f39aa=39` (correct).
- Streaming: `chatcmpl-9ce8fdb1609f8791`; asked to compute `83 + 74`;
  returned `79f71205=157` (correct).

The two arithmetic tasks are the reviewer's requested questions, not
prompt/completion token counts.

Those two requests are **excluded** from the baseline and are not in the raw
files below. The final baseline starts at `09:40:58 UTC`, after the reviewer
window ended, so there is no overlap.

## Native minimal reproduction

The native FLA `CausalConv1d` path was verified independently with
[`scripts/verify_native_causal_conv.py`](scripts/verify_native_causal_conv.py)
using non-empty state slot 1:

```text
output shape        (64, 56, 128)
relative L2         0.001662375289015472
finite              True
state_matches       True
NATIVE_CAUSAL_CONV_OK
```

The reviewer's independent comparison measured relative L2 `0.0016663` and
matched state. The command is in `startup_rsi.md`.

## Raw files

- [`raw/baseline-2026-12-26/benchmark-non_streaming-c1-20261226T094105Z.json`](raw/baseline-2026-12-26/benchmark-non_streaming-c1-20261226T094105Z.json)
- [`raw/baseline-2026-12-26/benchmark-non_streaming-c4-20261226T094114Z.json`](raw/baseline-2026-12-26/benchmark-non_streaming-c4-20261226T094114Z.json)
- [`raw/baseline-2026-12-26/benchmark-streaming-c1-20261226T094123Z.json`](raw/baseline-2026-12-26/benchmark-streaming-c1-20261226T094123Z.json)
- [`raw/baseline-2026-12-26/benchmark-streaming-c4-20261226T094132Z.json`](raw/baseline-2026-12-26/benchmark-streaming-c4-20261226T094132Z.json)
