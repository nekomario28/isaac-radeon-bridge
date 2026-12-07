#!/usr/bin/env python3
import json
import re
import sys
from pathlib import Path

if len(sys.argv) != 2:
    raise SystemExit("usage: classify-imu-probe.py <kit.log>")

path = Path(sys.argv[1])
text = path.read_text(errors="replace")
marker_matches = re.findall(r"^CPU_PROVIDER_IMU_PROBE=(.+)$", text, re.M)
runner_matches = re.findall(r"^RUNNER_EXIT_CODE=(-?\d+)$", text, re.M)
runner_exit_code = int(runner_matches[-1]) if runner_matches else None

if not marker_matches:
    out = {
        "classification": "BLOCK_IMU_PROBE_MARKER_MISSING",
        "runner_exit_code": runner_exit_code,
        "marker": None,
        "next_action": "inspect Kit startup/import/async task failure before changing the CPU provider",
    }
else:
    try:
        marker = json.loads(marker_matches[-1])
    except Exception as exc:
        marker = {"parse_error": f"{type(exc).__name__}: {exc}", "raw": marker_matches[-1]}

    marker_pass = bool(
        isinstance(marker, dict)
        and marker.get("official_imu_static_ready")
        and marker.get("valid_readings")
        and marker.get("time_positive")
        and marker.get("static_no_gravity_ok")
        and marker.get("gravity_z_ok")
        and marker.get("angular_velocity_zero_ok")
        and marker.get("orientation_identity_ok")
    )

    if marker_pass and runner_exit_code in (None, 0):
        classification = "PASS_CPU_PROVIDER_OFFICIAL_IMU_STATIC"
        next_action = "add CPU rigid-body velocity support and exercise dynamic official IMU"
    elif marker_pass:
        classification = "BLOCK_RUNNER_NONZERO_AFTER_PASS_MARKER"
        next_action = f"IMU marker passed, but Kit/timeout exited with code {runner_exit_code}"
    else:
        classification = "BLOCK_CPU_PROVIDER_OFFICIAL_IMU_STATIC"
        next_action = "inspect create_sensor, reading validity, gravity, orientation, and static acceleration fields"

    out = {
        "classification": classification,
        "runner_exit_code": runner_exit_code,
        "marker": marker,
        "next_action": next_action,
    }

print(json.dumps(out, indent=2, ensure_ascii=False))
