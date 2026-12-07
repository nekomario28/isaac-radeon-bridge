#!/usr/bin/env python3
import json
import re
import sys
from pathlib import Path

if len(sys.argv) != 2:
    raise SystemExit("usage: classify-live-imu-probe.py <log>")

text = Path(sys.argv[1]).read_text(errors="replace")
matches = re.findall(r"^CPU_PROVIDER_IMU_LIVE_PROBE=(\{.*\})$", text, re.M)
exit_matches = re.findall(r"^RUNNER_EXIT_CODE=(-?\d+)$", text, re.M)
runner_exit = int(exit_matches[-1]) if exit_matches else None

marker = None
parse_error = None
if matches:
    try:
        marker = json.loads(matches[-1])
    except Exception as exc:
        parse_error = f"{type(exc).__name__}: {exc}"

if marker is None:
    classification = "BLOCK_IMU_LIVE_PROBE_MARKER_MISSING"
    next_action = "inspect Kit startup or probe exception before velocity validation"
elif marker.get("official_imu_live_ready") and runner_exit == 0:
    classification = "PASS_CPU_PROVIDER_OFFICIAL_IMU_LIVE"
    next_action = "advance to contact reporting; preserve Raycast/static IMU/live IMU as regressions"
elif marker.get("official_imu_live_ready") and runner_exit not in (None, 0):
    classification = "BLOCK_RUNNER_NONZERO_AFTER_PASS_MARKER"
    next_action = "probe marker passed but runner exited nonzero; inspect shutdown/timeout"
else:
    classification = "BLOCK_CPU_PROVIDER_OFFICIAL_IMU_LIVE"
    next_action = "inspect live IMU marker: valid readings, angular velocity, orientation change, and provider timing"

print(json.dumps({
    "classification": classification,
    "runner_exit_code": runner_exit,
    "next_action": next_action,
    "marker": marker,
    "parse_error": parse_error,
}, indent=2, ensure_ascii=False))
