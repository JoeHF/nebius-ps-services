# Sustained-decode streaming check — 2026-12-26

Status: **measured on the already-running native service**. This is a
generation-length check, not a production-load test. The existing short-probe
records under `raw/baseline-2026-12-26/` are left unchanged and are not reused
as sustained-decode evidence.

## Configuration

- Service configuration was **not changed and was not restarted**.
- Native FLA + custom_transformer path (see
  [`baseline_results.md`](baseline_results.md) and
  [`startup_rsi.md`](startup_rsi.md)).
- Endpoint: `http://127.0.0.1:8000/v1` (remote loopback only)
- Mode: streaming chat completions
- Concurrency: 1, serial
- `temperature=0`, `top_p=1`
- `max_tokens=64`
- Official non-thinking switch:
  `chat_template_kwargs: {"enable_thinking": false}`
- Prompt: `List the integers from 1 to 100 in order, one per line, starting at 1. Do not add commentary.`
- Warmup: 1 request with a different prompt, excluded from measured stats
- Measured requests: 6 (at least the requested 4)
- Memory: `npu-smi info` sampled during the measured window

The warmup request returned `OK` with 2 completion tokens, `finish_reason=stop`,
TTFT `596.492 ms`, and E2E `897.048 ms`.

## Per-request results

Prompt tokens were 51 for every measured request. All six requests succeeded
with `finish_reason=length`, `completion_tokens=64`, and no observed reasoning
content.

| Request | TTFT ms | TPOT ms | E2E ms | Completion tokens | Finish reason |
|---:|---:|---:|---:|---:|---|
| 0 | 603.210 | 309.126 | 20078.168 | 64 | length |
| 1 | 614.027 | 326.151 | 21161.517 | 64 | length |
| 2 | 630.873 | 331.277 | 21501.304 | 64 | length |
| 3 | 628.599 | 337.321 | 21879.799 | 64 | length |
| 4 | 637.690 | 340.692 | 22101.296 | 64 | length |
| 5 | 636.278 | 342.137 | 22190.937 | 64 | length |

## Medians and aggregate throughput

| Metric | Median |
|---|---:|
| TTFT | 629.736 ms |
| TPOT | 334.299 ms |
| E2E | 21690.552 ms |

- P90: TTFT `637.690 ms`, TPOT `342.137 ms`, E2E `22190.937 ms`
- Measured wall time: `128.91746 s`
- Measured totals: 306 prompt tokens + 384 completion tokens
- Aggregate request throughput: `0.046541 req/s`
- Aggregate output-token throughput: `2.978650 tok/s`
- Aggregate input-token throughput: `2.373612 tok/s`
- Median per-request output-token rate: about `2.9508 tok/s`
- HBM during the runs: `57,199–57,201 MB` of `65,536 MB`
- TPOT formula: `(e2e_ms - ttft_ms) / (completion_tokens - 1)`

## Complete returned text

All six complete `response_text` values are byte-identical. The 64-token limit
stops after the complete integers 1–24 and the first digit `2` of 25. The
returned text is 64 characters and ends mid-number because of the token limit;
this is expected for a 64-token cap and is why `finish_reason` is `length`.
The exact text is:

```text
1
2
3
4
5
6
7
8
9
10
11
12
13
14
15
16
17
18
19
20
21
22
23
24
2
```

The complete per-request text is also recorded in
[`raw/sustained-decode-2026-12-26/responses.txt`](raw/sustained-decode-2026-12-26/responses.txt)
and in the raw JSON `response_text` fields. The raw JSON is authoritative; the
text file only labels and displays the six exact values.

## Verification

The raw JSON was checked programmatically:

- 6 measured records, 6 successes, 0 failures
- Every `completion_tokens` is 64; every `finish_reason` is `length`
- Every `prompt_tokens` is 51
- Every `thinking_observed` is false
- Every `response_text` is the same 64-character string
- The sequence is 1–24 and then the first digit of 25; the model did not reach
  100 because the requested cap was 64 tokens
- Common prefix of all six response texts: the entire 64-character output

Run [`scripts/verify_sustained_decode.py`](scripts/verify_sustained_decode.py)
against the raw JSON to reproduce these checks:

```bash
python3 scripts/verify_sustained_decode.py \
  raw/sustained-decode-2026-12-26/benchmark-streaming-c1-20261226T094811Z.json
```

## Prefix repetition and cache caveat

The measured prompt is the **same 51-token prompt** in all six requests, and the
server has `--enable-prefix-caching` enabled. Therefore the prompt prefix is
repeated; later requests may reuse the cached prompt prefix. The single warmup
used a different prompt and did not prefill this exact prompt. The first
measured request had TTFT 603.2 ms; later requests had TTFT 614.0–637.7 ms, so
this run does not show a clear cache-hit latency reduction.

Because `temperature=0` and the response is capped at 64 tokens, all six
returned outputs are identical (the full 64-character output is a repeated
prefix). This is a repeated-prefix, deterministic short-generation check, not a
diverse workload, and it must not be used to infer production-load throughput
or general output quality. The four short-probe files remain separate
reachability records and are not mixed into this result.

## Reproduction

On the inference host, with the native service already running and CANN
environment sourced so `npu-smi` is available:

```bash
python3 /data/ascend-rsi/qwen4/benchmark_openai.py \
  --api-base http://127.0.0.1:8000/v1 \
  --model Qwen4-35B-A3B \
  --mode streaming \
  --warmup 1 \
  --requests 6 \
  --concurrency 1 \
  --prompt "List the integers from 1 to 100 in order, one per line, starting at 1. Do not add commentary." \
  --max-tokens 64 \
  --include-text \
  --npu-memory \
  --output-dir /data/ascend-rsi/qwen4/results-sustained
```

## Raw file

- [`raw/sustained-decode-2026-12-26/benchmark-streaming-c1-20261226T094811Z.json`](raw/sustained-decode-2026-12-26/benchmark-streaming-c1-20261226T094811Z.json)
- [`raw/sustained-decode-2026-12-26/responses.txt`](raw/sustained-decode-2026-12-26/responses.txt)
