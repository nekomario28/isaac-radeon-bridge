#!/usr/bin/env python3
import json
import re
import sys
from pathlib import Path

if len(sys.argv) != 2:
    raise SystemExit("usage: classify-effort-probe.py LOG")

text = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
marker = "CPU_PROVIDER_EFFORT_PROBE="
payload = None
for line in text.splitlines():
    if marker in line:
        raw = line.split(marker, 1)[1].strip()
        try:
            payload = json.loads(raw)
        except Exception:
            pass

runner_rc = None
m = re.search(r"RUNNER_EXIT_CODE=(\d+)", text)
if m:
    runner_rc = int(m.group(1))

if not isinstance(payload, dict):
    classification = "BLOCK_EFFORT_NO_MARKER"
elif runner_rc is None:
    classification = "BLOCK_EFFORT_NO_RUNNER_EXIT"
elif runner_rc != 0:
    classification = "BLOCK_EFFORT_RUNNER_EXIT"
elif payload.get("official_effort_ready") is True:
    classification = "PASS_CPU_PROVIDER_OFFICIAL_EFFORT"
elif payload.get("create_sensor") is not True:
    classification = "BLOCK_EFFORT_CREATE_SENSOR"
elif int(payload.get("valid_count", 0)) < 20:
    classification = "BLOCK_EFFORT_INVALID_READING"
elif payload.get("finite_values") is not True:
    classification = "BLOCK_EFFORT_NONFINITE"
elif payload.get("effort_nonzero") is not True:
    classification = "BLOCK_EFFORT_ZERO"
elif payload.get("stable_window") is not True:
    classification = "BLOCK_EFFORT_UNSTABLE"
elif payload.get("effort_about_expected") is not True:
    classification = "BLOCK_EFFORT_PHYSICS_VALUE"
else:
    classification = "BLOCK_CPU_PROVIDER_OFFICIAL_EFFORT"

print(json.dumps({
    "classification": classification,
    "runner_exit_code": runner_rc,
    "probe": payload,
}, indent=2, ensure_ascii=False))
