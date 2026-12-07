#!/usr/bin/env python3
"""Structured classifier for Vulkan batched/chained/ring A/B benchmark."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def classify_log_text(text: str) -> tuple[int, dict[str, Any]]:
    payload: dict[str, Any] | None = None
    for line in text.splitlines():
        if line.startswith("VULKAN_TIMELINE_SUBMIT_BENCH="):
            payload = json.loads(line.split("=", 1)[1])

    if payload is None:
        return 2, {"classification": "FAIL_MISSING_MARKER", "pass": False}

    modes = payload.get("modes", {})
    required_modes = ("sync", "chained", "ring2")
    if any(m not in modes for m in required_modes):
        return 2, {"classification": "FAIL_INCOMPLETE_MODES", "pass": False}

    all_oracle = bool(payload.get("all_oracle_pass")) and all(
        bool(modes[m].get("oracle_pass")) for m in required_modes
    )
    if not all_oracle:
        return 1, {"classification": "FAIL_ORACLE_MISMATCH", "pass": False, "payload": payload}

    positive_timings = all(
        isinstance(modes[m].get("mean_ms_per_batch"), (int, float))
        and modes[m]["mean_ms_per_batch"] > 0.0
        for m in required_modes
    )
    if not positive_timings:
        return 2, {"classification": "FAIL_INVALID_TIMING", "pass": False}

    return 0, {
        "classification": "PASS_VULKAN_TIMELINE_SUBMIT_BENCH",
        "pass": True,
        "device_name": payload.get("device_name"),
        "all_oracle_pass": True,
        "sync_ms_per_batch": modes["sync"]["mean_ms_per_batch"],
        "chained_ms_per_batch": modes["chained"]["mean_ms_per_batch"],
        "ring2_ms_per_batch": modes["ring2"]["mean_ms_per_batch"],
        "speedup_chained_vs_sync": payload.get("speedup_chained_vs_sync"),
        "speedup_ring2_vs_sync": payload.get("speedup_ring2_vs_sync"),
        "speedup_ring2_vs_chained": payload.get("speedup_ring2_vs_chained"),
    }


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("Usage: classify-vulkan-timeline-submit-bench.py <log-path>", file=sys.stderr)
        return 2
    rc, summary = classify_log_text(Path(args[0]).read_text(encoding="utf-8"))
    print("VULKAN_TIMELINE_SUBMIT_CLASSIFICATION=" + json.dumps(summary, sort_keys=True))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
