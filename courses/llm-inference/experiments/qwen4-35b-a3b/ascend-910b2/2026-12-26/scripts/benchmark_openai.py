#!/usr/bin/env python3
"""Loopback-only OpenAI-compatible inference benchmark for Qwen4-35B-A3B.

Definitions (kept in one place so non-streaming and streaming runs are
comparable):

* request boundary: immediately before the HTTP request is sent;
* TTFT: request boundary to the first non-empty assistant content chunk. Role
  chunks, usage-only chunks, empty deltas, and other metadata do not set TTFT;
* non-streaming: TTFT is not observable incrementally and is recorded as null;
* TPOT: (e2e_ms - ttft_ms) / (completion_tokens - 1), only for streaming
  successes with completion_tokens > 1;
* warmup requests use a separate prompt and are excluded from measured
  failure/latency/throughput statistics;
* failure rate: failed measured requests / all measured requests.

The API key, if needed, is read from an environment variable; it is never
written to results. The default endpoint is loopback, and non-loopback hosts
are rejected.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import hashlib
import json
import math
import os
import re
import shlex
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
DEFAULT_API_BASE = os.environ.get("VLLM_API_BASE", "http://127.0.0.1:8000/v1")
DEFAULT_MODEL = os.environ.get("VLLM_MODEL", "Qwen4-35B-A3B")
TTFT_DEFINITION = (
    "request boundary to first non-empty assistant content chunk; "
    "role, usage-only, empty-delta, and other metadata chunks do not count"
)
TPOT_FORMULA = "(e2e_ms - ttft_ms) / (completion_tokens - 1)"
DEFAULT_WARMUP_PROMPT = "Warm-up request: reply with OK."


def content_text(value: Any) -> str:
    """Extract text from an OpenAI content string or list of content parts."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for part in value:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""


def reasoning_text(delta: dict[str, Any]) -> str:
    for key in ("reasoning_content", "reasoning", "reasoning_text"):
        value = delta.get(key)
        if isinstance(value, str) and value:
            return value
        if isinstance(value, list):
            text = content_text(value)
            if text:
                return text
    return ""


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def distribution(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "min_ms": None,
            "median_ms": None,
            "p90_ms": None,
            "p99_ms": None,
            "max_ms": None,
        }
    return {
        "count": len(values),
        "min_ms": round(min(values), 3),
        "median_ms": round(statistics.median(values), 3),
        "p90_ms": round(percentile(values, 0.90) or 0.0, 3),
        "p99_ms": round(percentile(values, 0.99) or 0.0, 3),
        "max_ms": round(max(values), 3),
    }


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(float(value)):
        return None
    return int(value)


class StreamAccumulator:
    """Process one streaming chat-completions response."""

    def __init__(self, started: float):
        self.started = started
        self.first_role_ms: float | None = None
        self.first_delta_ms: float | None = None
        self.first_reasoning_ms: float | None = None
        self.first_content_ms: float | None = None
        self.usage_ms: float | None = None
        self.done_ms: float | None = None
        self.finish_reason: str | None = None
        self.usage: dict[str, Any] | None = None
        self.content_chunks: list[str] = []
        self.reasoning_chunks: list[str] = []
        self.metadata_only_chunks = 0
        self.role_only_chunks = 0
        self.empty_delta_chunks = 0
        self.malformed_chunks = 0
        self.saw_done = False
        self.error: str | None = None
        self._chunk_count = 0

    def elapsed_ms(self, now: float) -> float:
        return (now - self.started) * 1_000.0

    def add_chunk(self, chunk: Any, now: float) -> None:
        self._chunk_count += 1
        if not isinstance(chunk, dict):
            self.malformed_chunks += 1
            return
        if chunk.get("error") is not None:
            self.error = str(chunk["error"])[:500]
            return

        usage = chunk.get("usage")
        if isinstance(usage, dict) and usage:
            self.usage = usage
            if self.usage_ms is None:
                self.usage_ms = self.elapsed_ms(now)

        choices = chunk.get("choices")
        if not isinstance(choices, list) or not choices:
            self.metadata_only_chunks += 1
            return

        choice = choices[0]
        delta = choice.get("delta") or {}
        if not isinstance(delta, dict):
            self.malformed_chunks += 1
            return

        role = delta.get("role")
        content = content_text(delta.get("content"))
        reasoning = reasoning_text(delta)
        if role:
            if self.first_role_ms is None:
                self.first_role_ms = self.elapsed_ms(now)
        if content or reasoning or role:
            if self.first_delta_ms is None:
                self.first_delta_ms = self.elapsed_ms(now)
        if content:
            if self.first_content_ms is None:
                self.first_content_ms = self.elapsed_ms(now)
            self.content_chunks.append(content)
        if reasoning:
            if self.first_reasoning_ms is None:
                self.first_reasoning_ms = self.elapsed_ms(now)
            self.reasoning_chunks.append(reasoning)
        if not content and not reasoning:
            if role:
                self.role_only_chunks += 1
            else:
                self.empty_delta_chunks += 1

        finish = choice.get("finish_reason")
        if finish is not None:
            self.finish_reason = str(finish)

    def finalize(self, now: float, status: int | None, error: str | None = None) -> dict[str, Any]:
        e2e_ms = self.elapsed_ms(now)
        usage = self.usage or {}
        prompt_tokens = _int_or_none(usage.get("prompt_tokens"))
        completion_tokens = _int_or_none(usage.get("completion_tokens"))
        total_tokens = _int_or_none(usage.get("total_tokens"))
        ttft_ms = self.first_content_ms
        tpot_ms = None
        if (
            ttft_ms is not None
            and completion_tokens is not None
            and completion_tokens > 1
            and self.first_reasoning_ms is None
        ):
            tpot_ms = (e2e_ms - ttft_ms) / (completion_tokens - 1)
        output_tps = (
            completion_tokens / (e2e_ms / 1_000.0)
            if completion_tokens is not None and e2e_ms > 0
            else None
        )
        decode_tps = (
            (completion_tokens - 1) / ((e2e_ms - ttft_ms) / 1_000.0)
            if ttft_ms is not None
            and completion_tokens is not None
            and completion_tokens > 1
            and e2e_ms > ttft_ms
            else None
        )
        error = error or self.error
        if self.malformed_chunks:
            error = error or f"{self.malformed_chunks} malformed stream chunk(s)"
        ok = (
            status == 200
            and error is None
            and bool(self.content_chunks)
            and self.saw_done
        )
        return {
            "mode": "streaming",
            "ok": ok,
            "http_status": status,
            "error": error,
            "ttft_ms": ttft_ms,
            "ttft_observable": True,
            "e2e_ms": e2e_ms,
            "tpot_ms": tpot_ms,
            "first_role_ms": self.first_role_ms,
            "first_delta_ms": self.first_delta_ms,
            "first_reasoning_ms": self.first_reasoning_ms,
            "first_content_ms": self.first_content_ms,
            "usage_ms": self.usage_ms,
            "done_ms": self.done_ms,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "finish_reason": self.finish_reason,
            "saw_done": self.saw_done,
            "metadata_only_chunks": self.metadata_only_chunks,
            "role_only_chunks": self.role_only_chunks,
            "empty_delta_chunks": self.empty_delta_chunks,
            "malformed_chunks": self.malformed_chunks,
            "content_chunks": len(self.content_chunks),
            "reasoning_chunks": len(self.reasoning_chunks),
            "thinking_observed": self.first_reasoning_ms is not None,
            "chunks": self._chunk_count,
            "response_text": "".join(self.content_chunks),
            "reasoning_text": "".join(self.reasoning_chunks),
            "output_tokens_per_second": output_tps,
            "decode_tokens_per_second": decode_tps,
        }


def parse_hbm_usage(output: str) -> dict[str, Any] | None:
    """Parse total/used HBM from the two-ratio rows of `npu-smi info`."""
    devices: list[dict[str, int]] = []
    for line in output.splitlines():
        if "|" not in line:
            continue
        ratios = re.findall(r"\b(\d+)\s*/\s*(\d+)\b", line)
        if len(ratios) >= 2:
            used, total = (int(value) for value in ratios[-1])
            devices.append({"used_mb": used, "total_mb": total})
    if not devices:
        return None
    return {
        "used_mb": sum(item["used_mb"] for item in devices),
        "total_mb": sum(item["total_mb"] for item in devices),
        "devices": devices,
    }


class NpuMemorySampler:
    """Optional local NPU memory sampler; no network or credentials are used."""

    def __init__(self, command: str, interval_seconds: float):
        self.command = command
        self.interval_seconds = interval_seconds
        self.samples: list[dict[str, Any]] = []
        self.errors: list[str] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self) -> None:
        result = subprocess.run(
            shlex.split(self.command),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"NPU memory command exit={result.returncode}: "
                f"{result.stderr.strip()[:200]}"
            )
        parsed = parse_hbm_usage(result.stdout)
        if parsed is None:
            raise RuntimeError("NPU memory output had no HBM-Usage row")
        self.samples.append(parsed)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._sample()
            except Exception as exc:  # keep the API measurement running
                self.errors.append(f"{type(exc).__name__}: {exc}")
            self._stop.wait(self.interval_seconds)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        if not self.samples:
            return {
                "enabled": True,
                "available": False,
                "sample_count": 0,
                "error": self.errors[-1] if self.errors else None,
            }
        used = [float(sample["used_mb"]) for sample in self.samples]
        total = [float(sample["total_mb"]) for sample in self.samples]
        return {
            "enabled": True,
            "available": True,
            "sample_count": len(self.samples),
            "hbm_used_mb_min": round(min(used), 3),
            "hbm_used_mb_median": round(statistics.median(used), 3),
            "hbm_used_mb_max": round(max(used), 3),
            "hbm_total_mb": round(max(total), 3),
            "hbm_free_mb_min": round(max(0.0, max(total) - max(used)), 3),
            "samples": self.samples,
            "error": self.errors[-1] if self.errors else None,
        }


def auth_headers(api_key_env: str) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get(api_key_env)
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def build_record_base(index: int, started_utc: str, mode: str) -> dict[str, Any]:
    return {
        "index": index,
        "started_utc": started_utc,
        "mode": mode,
        "ok": False,
        "http_status": None,
        "error": None,
        "ttft_ms": None,
        "ttft_observable": mode == "streaming",
        "e2e_ms": None,
        "tpot_ms": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
        "finish_reason": None,
        "response_text": None,
        "answer_matches": None,
    }


def request_payload(args: argparse.Namespace, prompt: str) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "stream": args.mode == "streaming",
        "chat_template_kwargs": {"enable_thinking": args.enable_thinking},
    }
    if args.mode == "streaming":
        payload["stream_options"] = {"include_usage": True}
    return payload


def send_request(
    args: argparse.Namespace,
    endpoint: str,
    headers: dict[str, str],
    index: int,
    prompt: str,
    expected_substring: str | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    started_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    record = build_record_base(index, started_utc, args.mode)
    try:
        request = urllib.request.Request(
            endpoint,
            data=json.dumps(request_payload(args, prompt)).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
            status = getattr(response, "status", None)
            if args.mode == "streaming":
                accumulator = StreamAccumulator(started)
                for raw_line in response:
                    line = raw_line.decode("utf-8").strip()
                    if not line:
                        continue
                    if line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        accumulator.saw_done = True
                        accumulator.done_ms = accumulator.elapsed_ms(
                            time.perf_counter()
                        )
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        accumulator.malformed_chunks += 1
                        continue
                    accumulator.add_chunk(chunk, time.perf_counter())
                now = time.perf_counter()
                stream_record = accumulator.finalize(now, status)
                stream_record["started_utc"] = started_utc
                stream_record["index"] = index
                stream_record["answer_matches"] = (
                    expected_substring in "".join(accumulator.content_chunks)
                    if expected_substring is not None
                    else None
                )
                if not args.include_text:
                    stream_record["response_text"] = None
                    stream_record["reasoning_text"] = None
                return stream_record

            body = response.read()
            now = time.perf_counter()
            document = json.loads(body.decode("utf-8"))
            if document.get("error") is not None:
                record["error"] = str(document["error"])[:500]
            choices = document.get("choices") or []
            message = choices[0].get("message", {}) if choices else {}
            text = content_text(message.get("content"))
            response_reasoning = reasoning_text(message)
            usage = document.get("usage") or {}
            prompt_tokens = _int_or_none(usage.get("prompt_tokens"))
            completion_tokens = _int_or_none(usage.get("completion_tokens"))
            e2e_ms = (now - started) * 1_000.0
            record.update(
                {
                    "ok": bool(
                        status == 200
                        and record["error"] is None
                        and text
                        and not message.get("refusal")
                    ),
                    "http_status": status,
                    "e2e_ms": e2e_ms,
                    "ttft_ms": None,
                    "ttft_observable": False,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": _int_or_none(usage.get("total_tokens")),
                    "finish_reason": (
                        str(choices[0].get("finish_reason"))
                        if choices and choices[0].get("finish_reason") is not None
                        else None
                    ),
                    "response_text": text if args.include_text else None,
                    "completion_chars": len(text),
                    "answer_matches": (
                        expected_substring in text
                        if expected_substring is not None
                        else None
                    ),
                    "reasoning_text": (
                        response_reasoning if args.include_text else None
                    ),
                    "thinking_observed": bool(response_reasoning),
                    "output_tokens_per_second": (
                        completion_tokens / (e2e_ms / 1_000.0)
                        if completion_tokens is not None and e2e_ms > 0
                        else None
                    ),
                }
            )
            return record
    except urllib.error.HTTPError as exc:
        record["http_status"] = exc.code
        record["error"] = f"HTTP {exc.code}: {exc.reason}"
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    now = time.perf_counter()
    record["e2e_ms"] = (now - started) * 1_000.0
    return record


def summarize(records: list[dict[str, Any]], wall_seconds: float) -> dict[str, Any]:
    total = len(records)
    successes = [record for record in records if record.get("ok")]
    failures = total - len(successes)
    ttfts = [
        float(record["ttft_ms"])
        for record in successes
        if record.get("ttft_ms") is not None
    ]
    e2es = [
        float(record["e2e_ms"])
        for record in successes
        if record.get("e2e_ms") is not None
    ]
    tpots = [
        float(record["tpot_ms"])
        for record in successes
        if record.get("tpot_ms") is not None
    ]
    prompt_tokens = sum(
        int(record["prompt_tokens"])
        for record in successes
        if record.get("prompt_tokens") is not None
    )
    completion_tokens = sum(
        int(record["completion_tokens"])
        for record in successes
        if record.get("completion_tokens") is not None
    )
    answer_records = [
        record for record in successes if record.get("answer_matches") is not None
    ]
    return {
        "requests_total": total,
        "successes": len(successes),
        "failures": failures,
        "failure_rate": (failures / total) if total else None,
        "wall_seconds": round(wall_seconds, 6),
        "request_throughput_per_second": (
            round(len(successes) / wall_seconds, 6) if wall_seconds > 0 else None
        ),
        "output_token_throughput_per_second": (
            round(completion_tokens / wall_seconds, 6) if wall_seconds > 0 else None
        ),
        "input_token_throughput_per_second": (
            round(prompt_tokens / wall_seconds, 6) if wall_seconds > 0 else None
        ),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_observable": bool(ttfts),
        "ttft_ms": distribution(ttfts),
        "e2e_ms": distribution(e2es),
        "tpot_ms": distribution(tpots),
        "answer_checks": (
            {
                "checked": len(answer_records),
                "matched": sum(
                    1 for record in answer_records if record["answer_matches"]
                ),
            }
            if answer_records
            else None
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-base", default=DEFAULT_API_BASE)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--api-key-env", default="VLLM_API_KEY")
    parser.add_argument("--mode", choices=("streaming", "non_streaming"), required=True)
    parser.add_argument("--prompt", default="Who are you?")
    parser.add_argument("--warmup-prompt", default=DEFAULT_WARMUP_PROMPT)
    parser.add_argument("--expected-substring", default=None)
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Enable thinking/reasoning. The baseline leaves this off.",
    )
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--requests", type=int, default=4)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--include-text", action="store_true")
    parser.add_argument("--npu-memory", action="store_true")
    parser.add_argument("--npu-smi-command", default="npu-smi info")
    parser.add_argument("--npu-smi-interval", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    parsed = urllib.parse.urlparse(args.api_base)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in LOOPBACK_HOSTS:
        raise SystemExit("This benchmark only connects to a loopback API endpoint.")
    if args.requests < 1 or args.concurrency < 1:
        raise SystemExit("--requests and --concurrency must be positive")
    if args.warmup < 0:
        raise SystemExit("--warmup must be non-negative")
    if args.max_tokens < 1 or args.timeout <= 0:
        raise SystemExit("--max-tokens and --timeout must be positive")
    if args.npu_smi_interval <= 0:
        raise SystemExit("--npu-smi-interval must be positive")

    endpoint = args.api_base.rstrip("/") + "/chat/completions"
    headers = auth_headers(args.api_key_env)
    warmup_records = [
        send_request(args, endpoint, headers, index, args.warmup_prompt)
        for index in range(args.warmup)
    ]

    sampler = None
    if args.npu_memory:
        sampler = NpuMemorySampler(args.npu_smi_command, args.npu_smi_interval)
        sampler.start()

    wall_started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=args.concurrency
    ) as executor:
        futures = [
            executor.submit(
                send_request,
                args,
                endpoint,
                headers,
                index,
                args.prompt,
                args.expected_substring,
            )
            for index in range(args.requests)
        ]
        records = [future.result() for future in futures]
    wall_seconds = time.perf_counter() - wall_started
    memory = sampler.stop() if sampler is not None else {"enabled": False}

    created_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    summary = summarize(records, wall_seconds)
    warmup_successes = sum(1 for record in warmup_records if record.get("ok"))
    output = {
        "schema": "qwen4-inference-benchmark/v1",
        "created_utc": created_utc,
        "status": "measured",
        "api_base": args.api_base,
        "endpoint": endpoint,
        "model": args.model,
        "mode": args.mode,
        "config": {
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "warmup_requests": args.warmup,
            "requests": args.requests,
            "concurrency": args.concurrency,
            "timeout_seconds": args.timeout,
            "include_text": args.include_text,
            "enable_thinking": args.enable_thinking,
            "expected_substring": args.expected_substring,
            "prompt_sha256": hashlib.sha256(args.prompt.encode()).hexdigest(),
            "warmup_prompt_sha256": hashlib.sha256(
                args.warmup_prompt.encode()
            ).hexdigest(),
        },
        "definitions": {
            "ttft": TTFT_DEFINITION,
            "tpot_formula": TPOT_FORMULA,
            "request_boundary": "immediately before the HTTP request is sent",
            "failure_rate": "failed measured requests / all measured requests",
            "non_streaming_ttft": "not observable incrementally; recorded as null",
        },
        "warmup": {
            "requests": args.warmup,
            "successes": warmup_successes,
            "failures": args.warmup - warmup_successes,
            "excluded_from_measured_metrics": True,
            "distinct_prompt": args.warmup_prompt != args.prompt,
            "records": warmup_records,
        },
        "measured": {
            "wall_seconds": round(wall_seconds, 6),
            "summary": summary,
            "records": records,
        },
        "memory": memory,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target = args.output_dir / f"benchmark-{args.mode}-c{args.concurrency}-{stamp}.json"
    target.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"run_file": str(target), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
