# Qwen4-35B-A3B on Ascend 910B2 — inference RSI (stage 0)

Status: **pre-start draft**. This stage records the deployment target, the
measurement contract, reproducible client/server scripts, and the startup RSI
log. It contains **no measured inference results** and must not be read as a
benchmark report.

## Target

- Original model: `Qwen/Qwen4-35B-A3B`
- A2 deployment checkpoint: `Eco-Tech/Qwen4-35B-A3B-w4a8`
- Platform: Ascend 910B2, 64 GB HBM, 21 vCPU, 200 GB RAM
- Official image: `quay.io/ascend/vllm-ascend:qwen4-35b-a3b` (ARM64)
- Serving path: vLLM-Ascend, TP1, small context, low concurrency,
  W4A8 quantization, Engram CPU offload, loopback-only HTTP endpoint
- Planned bind: `127.0.0.1:8000`

## Current stage

Artifact acquisition is still in progress. The model weights and the official
image layers are not complete in this checkout, so no vLLM process has been
started and no measured request results exist yet. The setup and startup-RSI
evidence will be added only after verified extraction and a real run.

The staged startup wrapper is
[`scripts/start_vllm.sh`](scripts/start_vllm.sh). Its first-attempt settings
are:

- `--host 127.0.0.1`, port `8000`
- `--tensor-parallel-size 1`
- `--max-model-len 8192`
- `--max-num-seqs 1`
- `--max-num-batched-tokens 4096`
- `--quantization ascend`
- `--engram-config '{"cpu_offload":true,"dp_shared_memory":false}'`
- `--enforce-eager`

The script is a proposed first attempt, not a claim that these flags are
already known to boot successfully. Startup failures and flag adaptations are
recorded in [`startup_rsi.md`](startup_rsi.md).

## Inference measurement contract

The client is [`scripts/benchmark_openai.py`](scripts/benchmark_openai.py).
It uses only the Python standard library and an OpenAI chat-completions
endpoint.

### Boundary and TTFT

- Request boundary: immediately before the HTTP request is sent.
- **TTFT** is the request boundary to the **first non-empty assistant content
  chunk**.
- Role-only chunks, usage-only chunks, empty `delta.content` chunks, and other
  metadata do not set TTFT. The client also records `first_role_ms`,
  `first_reasoning_ms`, `first_delta_ms`, and `usage_ms` separately.
- `reasoning_content`/`reasoning` is tracked separately and does not set TTFT
  for content.
- The baseline sends the official non-thinking request switch
  `chat_template_kwargs: {"enable_thinking": false}`; `--enable-thinking`
  opts into a separate thinking run.
- For non-streaming requests, incremental first content is not observable.
  `ttft_ms` is recorded as `null` and `ttft_observable` is `false`; E2E
  latency and token counts are still recorded.

### TPOT

For a streaming success with a known `ttft_ms` and more than one completion
token:

```text
TPOT = (e2e_ms - ttft_ms) / (completion_tokens - 1)
```

TPOT is `null` when it is undefined. For non-streaming requests, per-request
`e2e_ms / completion_tokens` is not labeled TPOT.

To keep reasoning tokens out of the denominator, TPOT is also `null` whenever
the client observes reasoning content. The record retains
`thinking_observed` so the baseline can be checked for unexpected thinking.

### Warmup separation

Warmup requests run before measured requests and are excluded from the
measured failure rate, latency, and throughput statistics. The default warmup
prompt differs from the measured prompt; the JSON records both prompt hashes
and the warmup request records separately. This avoids silently mixing
warmup and measured runs.

### Failures and throughput

- A measured failure is a request with an HTTP/error failure, no non-empty
  content, malformed stream data, or a stream that does not finish with
  `[DONE]`.
- `failure_rate = failed measured requests / all measured requests`.
- `request_throughput_per_second` uses successful measured requests divided by
  the full concurrent wall time.
- `output_token_throughput_per_second` and
  `input_token_throughput_per_second` use the API usage token counts divided
  by the full concurrent wall time.
- Per-request token speeds are also retained.
- `--expected-substring` records a per-request answer-match result and a
  summary count without conflating it with protocol failure rate.

### Memory

With `--npu-memory`, the client samples `npu-smi info` while the measured
requests run. It records HBM used min/median/max, capacity, and raw samples in
the result JSON. If `npu-smi` is unavailable, memory is reported as
unavailable rather than as zero.

### Planned measurement matrix

The exact inference prompt, token limit, and other request details are still
to be supplied. The intended phase matrix is:

- non-streaming and streaming;
- separate warmup;
- concurrency 1;
- concurrency 4 if the single-card service remains stable;
- fixed sampler/model/config and raw request samples retained when requested.

## Offline self-test

Unit checks (parser and formula tests, no network or NPU):

```bash
cd scripts
python3 -B -m unittest -v test_benchmark_openai
```

A temporary loopback mock server was also used to exercise actual HTTP
non-streaming and SSE streaming paths (including role-only, empty-content,
usage-only, and `[DONE]` chunks). That mock data is **not** stored in this
repository and is not presented as a measurement.

Current offline test status (2026-12-26): eight unit tests passed; the temporary
loopback mock server passed streaming at concurrency 1 and 4 and non-streaming
at concurrency 2. Those synthetic runs were not saved to the repository.

## Environment notes

- The service is always loopback-bound (`127.0.0.1`); the client rejects
  non-loopback API hosts.
- No API key or external IP is stored in the scripts. An optional key is read
  from `VLLM_API_KEY` (or `--api-key-env`).
- The host driver is not modified. The official image is extracted under
  `/data` and run with proot using the host NPU driver.
- Model and image downloads are managed outside the repository; the scripts
  verify SHA-256 digest filenames directly and do not depend on `pull.log`.

## Scripts

- [`scripts/benchmark_openai.py`](scripts/benchmark_openai.py) — OpenAI client,
  TTFT/TPOT/failure/throughput/HBM measurement
- [`scripts/test_benchmark_openai.py`](scripts/test_benchmark_openai.py) —
  offline standard-library unit checks
- [`scripts/start_vllm.sh`](scripts/start_vllm.sh) — loopback-only vLLM-Ascend
  startup wrapper
- [`scripts/extract_q4_image.py`](scripts/extract_q4_image.py) — verify and
  extract the arm64 OCI image from SHA-256 layer files
- [`scripts/wait_extract_q4.py`](scripts/wait_extract_q4.py) — wait for the
  complete digest set and run extraction
