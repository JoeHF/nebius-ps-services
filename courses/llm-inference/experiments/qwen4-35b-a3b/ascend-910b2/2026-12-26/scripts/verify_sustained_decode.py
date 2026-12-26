#!/usr/bin/env python3
"""Verify the recorded 64-token sustained-decode result."""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path


def main() -> None:
    path = Path(sys.argv[1])
    data = json.loads(path.read_text())
    records = data["measured"]["records"]
    expected_text = "\n".join(str(value) for value in range(1, 25)) + "\n2"
    assert len(records) == 6
    for record in records:
        assert record["ok"] is True
        assert record["prompt_tokens"] == 51
        assert record["completion_tokens"] == 64
        assert record["finish_reason"] == "length"
        assert record["thinking_observed"] is False
        assert record["response_text"] == expected_text
    ttfts = [record["ttft_ms"] for record in records]
    tpots = [record["tpot_ms"] for record in records]
    e2es = [record["e2e_ms"] for record in records]
    print("verified_records", len(records))
    print("expected_text_chars", len(expected_text))
    print("median_ttft_ms", statistics.median(ttfts))
    print("median_tpot_ms", statistics.median(tpots))
    print("median_e2e_ms", statistics.median(e2es))
    print("aggregate_output_tokens_per_second", data["measured"]["summary"]["output_token_throughput_per_second"])
    print("SUSTAINED_DECODE_VERIFIED")


if __name__ == "__main__":
    main()
