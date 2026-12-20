#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate a `run-radeon-regression-suite.sh --json-summary` receipt against
exact-SHA provenance, zero-failure gate completeness, and optional performance
regression bounds from `ci/rx7800xt-regression-baseline.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def validate_receipt(
    receipt: dict[str, Any],
    *,
    expected_sha: str | None = None,
    expected_profile: str | None = None,
    baseline: dict[str, Any] | None = None,
    max_duration_ratio: float = 2.0,
) -> tuple[bool, list[str]]:
    errors: list[str] = []

    overall = receipt.get("overall", receipt.get("status"))
    if overall != "PASS":
        errors.append(f"receipt overall/status is {overall!r}, expected 'PASS'")

    if int(receipt.get("failed", -1)) != 0:
        errors.append(f"failed={receipt.get('failed')} (must be 0)")

    if int(receipt.get("skipped", -1)) != 0:
        errors.append(f"skipped={receipt.get('skipped')} (must be 0)")

    passed = int(receipt.get("passed", 0))
    gates = receipt.get("gates", [])
    if not isinstance(gates, list) or passed <= 0 or passed != len(gates):
        errors.append(f"passed={passed} does not match len(gates)={len(gates) if isinstance(gates, list) else 'invalid'}")

    sha = str(receipt.get("git_sha", "") or "")
    if not sha or sha == "unknown":
        errors.append("git_sha is missing or unknown")
    elif expected_sha and not (sha.startswith(expected_sha) or expected_sha.startswith(sha)):
        errors.append(f"git_sha mismatch: receipt={sha!r} expected={expected_sha!r}")

    profile = str(receipt.get("profile", "") or "")
    if expected_profile and profile != expected_profile:
        errors.append(f"profile mismatch: receipt={profile!r} expected={expected_profile!r}")

    gate_map: dict[str, dict[str, Any]] = {}
    for g in gates:
        if not isinstance(g, dict):
            errors.append("non-dict entry in gates[]")
            continue
        name = str(g.get("name", ""))
        gate_map[name] = g
        if g.get("status") != "PASS":
            errors.append(f"gate {name!r} status={g.get('status')!r}")
        rc = g.get("exit_code", g.get("rc", -1))
        if int(rc) != 0:
            errors.append(f"gate {name!r} exit_code={rc}")
        if not bool(g.get("marker_matched", False)):
            errors.append(f"gate {name!r} marker_matched=False")

    if baseline:
        req_gates = baseline.get("profiles", {}).get(profile, [])
        missing = [name for name in req_gates if name not in gate_map]
        if missing:
            errors.append(f"missing required gates for profile {profile!r}: {missing}")

        max_s_map = baseline.get("gate_max_duration_s", {})
        for name, g in gate_map.items():
            if name in max_s_map:
                dur = float(g.get("duration_s", 0.0))
                limit = float(max_s_map[name]) * float(max_duration_ratio)
                if dur > limit:
                    errors.append(
                        f"gate {name!r} duration {dur:.1f}s exceeded bound {limit:.1f}s "
                        f"(baseline max {max_s_map[name]}s x {max_duration_ratio})"
                    )

    return (len(errors) == 0), errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate isaac-radeon-bridge regression JSON receipt.")
    parser.add_argument("receipt", type=Path, help="Path to summary.json emitted by run-radeon-regression-suite.sh")
    parser.add_argument("--expected-sha", default=None, help="Require receipt git_sha prefix match")
    parser.add_argument("--expected-profile", default=None, help="Require exact profile (offline|quick|full)")
    parser.add_argument(
        "--baseline",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "ci" / "rx7800xt-regression-baseline.json",
        help="Optional baseline JSON for required gate set and duration regression bounds",
    )
    parser.add_argument("--no-baseline", action="store_true", help="Disable baseline checks")
    parser.add_argument("--max-duration-ratio", type=float, default=2.0, help="Allowed multiplier over baseline gate max_s")
    args = parser.parse_args()

    receipt = json.loads(args.receipt.read_text(encoding="utf-8"))
    baseline = None
    if not args.no_baseline and args.baseline and args.baseline.is_file():
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))

    ok, errors = validate_receipt(
        receipt,
        expected_sha=args.expected_sha,
        expected_profile=args.expected_profile,
        baseline=baseline,
        max_duration_ratio=args.max_duration_ratio,
    )
    payload = {
        "status": "PASS" if ok else "FAIL",
        "git_sha": receipt.get("git_sha"),
        "profile": receipt.get("profile"),
        "passed": receipt.get("passed"),
        "failed": receipt.get("failed"),
        "duration_s": receipt.get("duration_s", receipt.get("total_s")),
        "errors": errors,
    }
    print(f"REGRESSION_RECEIPT_GUARD={json.dumps(payload, sort_keys=True)}")
    if not ok:
        for err in errors:
            print(f"RECEIPT_ERROR: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
