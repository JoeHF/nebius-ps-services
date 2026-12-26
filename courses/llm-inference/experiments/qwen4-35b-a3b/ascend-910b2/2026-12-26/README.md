# Qwen4-35B-A3B on Ascend 910B2 — native inference baseline and startup RSI

Status: **native service measured**. The real model is running on the loopback
endpoint. A short-probe baseline is in
[`baseline_results.md`](baseline_results.md), a separate 64-token streaming
generation check is in
[`sustained_decode_results.md`](sustained_decode_results.md), and the complete
startup debug trail is in [`startup_rsi.md`](startup_rsi.md).

## Target

- Original model: `Qwen/Qwen4-35B-A3B`
- A2 deployment checkpoint: `Eco-Tech/Qwen4-35B-A3B-w4a8`
- Platform: Ascend 910B2, 64 GB HBM, 21 vCPU, 200 GB RAM
- Official image: `quay.io/ascend/vllm-ascend:qwen4-35b-a3b` (ARM64)
- Runtime: vLLM-Ascend `0.1.dev1+g65ada0c40`, image CANN 9.3.0,
  torch_npu `2.10.0.post7`, TP1, W4A8 quantization
- Bind: `127.0.0.1:8000` (loopback only)

## Native OPP requirement

CANN 9.3 in the image ships built-in operator schemas that shadow the custom
operators used by Qwen4 GDN/QSA. The working configuration copies both custom
vendors out of the extracted image and adds both to the process environment
before Python starts:

```bash
bash scripts/setup_native_opp.sh
```

The script produces the following paths (they are also staged on the target at
`/data/ascend-rsi/qwen4/scripts/setup_native_opp.sh`):

```text
/data/q4-review/custom_transformer
/data/q4-review/fla_probe
```

and the startup wrapper sets:

```bash
export ASCEND_CUSTOM_OPP_PATH=/data/q4-review/custom_transformer:/data/q4-review/fla_probe
export LD_LIBRARY_PATH=/data/q4-review/custom_transformer/op_api/lib:/data/q4-review/fla_probe/op_api/lib:$LD_LIBRARY_PATH
```

These exports happen inside the extracted-image shell **before** importing
torch/torch_npu. The copies are visible both outside and inside proot. The host
driver and the original image files are not modified.

The native path was verified with
[`scripts/verify_native_causal_conv.py`](scripts/verify_native_causal_conv.py):
relative L2 `0.001662375`, state match, and finite output on non-empty cache
slot 1. The reviewer independently measured relative L2 `0.0016663` and state
match.

A PyTorch causal-convolution compatibility fallback was explored during the
outage but was not used for the final measured service. Its evidence is in the
startup RSI log; the original `gdn.py` and built-in tiling library were
restored before the native baseline.

## Actual serving settings

[`scripts/start_vllm.sh`](scripts/start_vllm.sh) starts:

- `--host 127.0.0.1`, port `8000`
- `--tensor-parallel-size 1`
- `--max-model-len 8192`
- `--max-num-seqs 1`
- `--max-num-batched-tokens 4096`
- `--gpu-memory-utilization 0.90`
- `--quantization ascend`
- `--enable-prefix-caching`
- `--reasoning-parser qwen4`
- `--engram-config '{"cpu_offload":true,"dp_shared_memory":false}'`
- `--enforce-eager`

The model and the native operator path boot successfully with these settings.
The host program files, driver, and machine identity are unchanged.

## OCI extraction safety

[`scripts/extract_q4_image.py`](scripts/extract_q4_image.py) verifies the arm64
manifest, config, and every layer (size and SHA-256) **before** it touches the
rootfs target.

Default behavior refuses an existing `/data/vllm-ascend/rootfs`; it does not
delete it. This also applies when the extraction is invoked by
[`scripts/wait_extract_q4.py`](scripts/wait_extract_q4.py), because the waiter
runs the extractor without a rebuild flag. To replace an existing target, the
explicit option is required after verifying the image:

```bash
python3 scripts/extract_q4_image.py --rebuild-rootfs
```

The target is exact and fixed: `/data/vllm-ascend/rootfs`. `Q4_ROOTFS_DIR` is
accepted only when it names that exact path; it cannot widen the deletion
scope. Same-prefix paths such as `rootfs-backup`, `..` traversal, symlink
targets, and symlink parent directories are rejected even with
`--rebuild-rootfs`. `Q4_REVIEW_DIR` only selects the read-only image source
directory.

## Measurement contract

The client is [`scripts/benchmark_openai.py`](scripts/benchmark_openai.py).
It uses only the Python standard library and an OpenAI chat-completions
endpoint.

### Boundary and TTFT

- Request boundary: immediately before the HTTP request is sent.
- **TTFT** is the request boundary to the **first non-empty assistant content
  chunk**.
- Role-only, usage-only, empty-delta, and other metadata chunks do not set
  TTFT. Separate timestamps are retained for the first role, reasoning, content,
  and usage events.
- `reasoning_content`/`reasoning` is tracked separately and does not set TTFT
  for content.
- The baseline uses the official non-thinking switch
  `chat_template_kwargs: {"enable_thinking": false}`. `--enable-thinking`
  opts into a separate thinking run.
- Non-streaming requests record TTFT as `null`; incremental first content is not
  observable.

### TPOT

For streaming successes with a known `ttft_ms` and more than one completion
token:

```text
TPOT = (e2e_ms - ttft_ms) / (completion_tokens - 1)
```

TPOT is `null` when undefined. It is also `null` whenever reasoning content is
observed, so reasoning tokens cannot become the denominator.

### Warmup, failures, throughput, and memory

- Warmup requests use a separate prompt, run before measured requests, and are
  excluded from measured latency, failure, and throughput statistics.
- `failure_rate = failed measured requests / all measured requests`.
- Request throughput uses successful measured requests divided by full
  concurrent wall time; input/output token throughput uses API token counts.
- `--include-text` retains raw response text.
- `--expected-substring` records answer-match checks separately from protocol
  failure rate.
- `--npu-memory` samples `npu-smi info` during measurement and records HBM
  used min/median/max and capacity.

## Baseline results

See [`baseline_results.md`](baseline_results.md) for the full table, reviewer
acceptance, queueing caveat, and raw-file links. In short:

- 4 configurations: non-streaming/streaming × client concurrency 1/4
- 2 warmups per configuration, 8 measured requests per configuration
- 32/32 measured successes, 0 failures, 32/32 answer matches, no reasoning
- Streaming, concurrency 1: TTFT 588.044 ms, E2E 877.505 ms, TPOT 289.751 ms
- Server `max_num_seqs=1`: client concurrency 4 queues requests
- HBM about 57.2 GB of 65.5 GB during the measured runs

The two independent reviewer acceptance requests in `09:39–09:40:18 UTC` are
recorded separately and are not part of the baseline; final baseline records
start at `09:40:58 UTC`.

These four runs are short reachability probes (2 completion tokens each); they
must not be used to infer sustained-decode or production-load throughput.

## Sustained-decode check

[`sustained_decode_results.md`](sustained_decode_results.md) records a
separate, serial, streaming concurrency-1 run using the same non-thinking
service configuration. The model was asked to list the integers 1–100, with
`max_tokens=64`, 1 warmup, and 6 measured requests:

- 6/6 success, 0 failures
- 64 completion tokens and `finish_reason=length` for every request
- median TTFT `629.736 ms`, TPOT `334.299 ms`, E2E `21690.552 ms`
- aggregate output-token throughput `2.978650 tok/s`
- all six outputs were identical 64-character strings because of the identical
  prompt, deterministic decoding, and the 64-token cap; the full text and the
  repeated-prefix caveat are recorded there
- the original four short-probe files remain untouched

## Offline validation

The client's standard-library tests remain reproducible without network or NPU:

```bash
cd scripts
python3 -B -m unittest -v test_benchmark_openai
python3 -B -m unittest -v test_extract_q4_image
```

## Files

- [`baseline_results.md`](baseline_results.md) — measured baseline, reviewer
  acceptance, raw data links
- [`sustained_decode_results.md`](sustained_decode_results.md) — 64-token
  streaming generation check and prefix-repeat caveat
- [`startup_rsi.md`](startup_rsi.md) — every startup round, failure evidence,
  native fix, rollback decisions
- [`scripts/benchmark_openai.py`](scripts/benchmark_openai.py) — measurement
  client
- [`scripts/test_benchmark_openai.py`](scripts/test_benchmark_openai.py) —
  offline tests
- [`scripts/setup_native_opp.sh`](scripts/setup_native_opp.sh) — self-contained
  vendor copy script
- [`scripts/start_vllm.sh`](scripts/start_vllm.sh) — loopback-only startup
  wrapper
- [`scripts/verify_native_causal_conv.py`](scripts/verify_native_causal_conv.py)
  — native FLA operator verification
- [`scripts/verify_sustained_decode.py`](scripts/verify_sustained_decode.py) —
  sustained-decode output and timing verification
- [`scripts/extract_q4_image.py`](scripts/extract_q4_image.py) and
  [`scripts/wait_extract_q4.py`](scripts/wait_extract_q4.py) — OCI extraction
  helpers
- [`scripts/test_extract_q4_image.py`](scripts/test_extract_q4_image.py) —
  temporary-directory overwrite and path-safety regression tests

No API key, external IP, or public bind endpoint is stored in the scripts.
