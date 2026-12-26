"""Offline standard-library checks for the Qwen4 inference benchmark client."""

from __future__ import annotations

import sys
import unittest
from argparse import Namespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark_openai import (  # noqa: E402
    StreamAccumulator,
    content_text,
    parse_hbm_usage,
    request_payload,
    summarize,
)


class BenchmarkOpenAITests(unittest.TestCase):
    def test_ttft_ignores_role_usage_and_empty_content(self) -> None:
        accumulator = StreamAccumulator(0.0)
        accumulator.add_chunk(
            {"choices": [{"delta": {"role": "assistant"}}]}, 0.10
        )
        accumulator.add_chunk({"choices": []}, 0.15)
        accumulator.add_chunk({"choices": [{"delta": {"content": ""}}]}, 0.20)
        accumulator.add_chunk(
            {"choices": [{"delta": {"content": "Hello"}}]}, 0.30
        )
        accumulator.add_chunk(
            {"usage": {"prompt_tokens": 10, "completion_tokens": 3}}, 0.40
        )
        accumulator.saw_done = True
        record = accumulator.finalize(0.50, 200)

        self.assertAlmostEqual(record["ttft_ms"], 300.0)
        self.assertAlmostEqual(record["first_role_ms"], 100.0)
        self.assertAlmostEqual(record["usage_ms"], 400.0)
        self.assertAlmostEqual(record["tpot_ms"], 100.0)
        self.assertTrue(record["ok"])

    def test_reasoning_content_is_tracked_but_not_ttft(self) -> None:
        accumulator = StreamAccumulator(0.0)
        accumulator.add_chunk(
            {"choices": [{"delta": {"reasoning_content": "thinking"}}]}, 0.20
        )
        accumulator.add_chunk(
            {"choices": [{"delta": {"content": "answer"}}]}, 0.50
        )
        accumulator.add_chunk(
            {"usage": {"prompt_tokens": 5, "completion_tokens": 3}}, 0.60
        )
        accumulator.saw_done = True
        record = accumulator.finalize(0.70, 200)

        self.assertAlmostEqual(record["first_reasoning_ms"], 200.0)
        self.assertAlmostEqual(record["ttft_ms"], 500.0)
        self.assertEqual(record["reasoning_chunks"], 1)
        self.assertEqual(record["content_chunks"], 1)
        self.assertIsNone(record["tpot_ms"])
        self.assertTrue(record["thinking_observed"])

    def test_non_thinking_payload_uses_official_chat_template_switch(self) -> None:
        args = Namespace(
            model="Qwen4-35B-A3B",
            max_tokens=8,
            temperature=0.0,
            top_p=1.0,
            mode="streaming",
            enable_thinking=False,
        )
        payload = request_payload(args, "Reply with OK")
        self.assertEqual(
            payload["chat_template_kwargs"], {"enable_thinking": False}
        )

    def test_missing_content_or_done_is_failure(self) -> None:
        accumulator = StreamAccumulator(0.0)
        accumulator.add_chunk(
            {"choices": [{"delta": {"role": "assistant"}}]}, 0.10
        )
        record = accumulator.finalize(0.20, 200)

        self.assertFalse(record["ok"])
        self.assertIsNone(record["ttft_ms"])
        self.assertIsNone(record["tpot_ms"])

    def test_content_list_parts_are_text(self) -> None:
        self.assertEqual(
            content_text([{"type": "text", "text": "a"}, {"text": "b"}]),
            "ab",
        )
        self.assertEqual(content_text("plain"), "plain")
        self.assertEqual(content_text(None), "")

    def test_summary_separates_failures_and_throughput(self) -> None:
        records = [
            {
                "ok": True,
                "ttft_ms": 100.0,
                "e2e_ms": 200.0,
                "tpot_ms": 25.0,
                "prompt_tokens": 2,
                "completion_tokens": 5,
            },
            {
                "ok": False,
                "ttft_ms": None,
                "e2e_ms": 1000.0,
                "tpot_ms": None,
                "prompt_tokens": None,
                "completion_tokens": None,
            },
        ]
        summary = summarize(records, 2.0)

        self.assertEqual(summary["failure_rate"], 0.5)
        self.assertEqual(summary["request_throughput_per_second"], 0.5)
        self.assertEqual(summary["output_token_throughput_per_second"], 2.5)
        self.assertEqual(summary["ttft_ms"]["median_ms"], 100.0)
        self.assertEqual(summary["ttft_ms"]["count"], 1)

    def test_summary_reports_answer_checks_separately(self) -> None:
        records = [
            {
                "ok": True,
                "ttft_ms": 10.0,
                "e2e_ms": 20.0,
                "tpot_ms": None,
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "answer_matches": True,
            },
            {
                "ok": True,
                "ttft_ms": 10.0,
                "e2e_ms": 20.0,
                "tpot_ms": None,
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "answer_matches": False,
            },
        ]
        summary = summarize(records, 1.0)
        self.assertEqual(summary["answer_checks"], {"checked": 2, "matched": 1})

    def test_npu_smi_hbm_row_parser(self) -> None:
        output = """
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
| 2     910B2               | OK            | 89.3        36                0    / 0             |
| 0                         | 0000:81:00.0  | 0           0    / 0          3432 / 65536         |
"""
        parsed = parse_hbm_usage(output)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["used_mb"], 3432)
        self.assertEqual(parsed["total_mb"], 65536)


if __name__ == "__main__":
    unittest.main()
