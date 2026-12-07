#!/usr/bin/env python3
import json
import re
import sys
from pathlib import Path

if len(sys.argv) != 2:
    raise SystemExit("usage: classify-p10-base-compat.py LOG")

text = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
marker = "P10_BASE_PHYSICS_PROBE="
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
    classification = "BLOCK_P10_NO_MARKER"
elif runner_rc is None:
    classification = "BLOCK_P10_NO_RUNNER_EXIT"
elif runner_rc != 0:
    classification = "BLOCK_P10_RUNNER_EXIT"
elif payload.get("p10_ready") is True:
    classification = "PASS_P10_BASE_CPU_PHYSICS"
elif payload.get("base_ready") is not True:
    classification = "BLOCK_P10_ISAAC_BASE"
elif payload.get("simulation_context_ready") is not True:
    classification = "BLOCK_P10_SIMULATION_CONTEXT"
elif payload.get("simulation_context_stepped") is not True:
    classification = "BLOCK_P10_PHYSICS_STEP"
elif payload.get("provider_ready") is not True:
    classification = "BLOCK_P10_CPU_PROVIDER"
else:
    sensors = payload.get("sensors") or {}
    failed = [name for name, value in sensors.items() if value is not True]
    if failed:
        classification = "BLOCK_P10_SENSOR_" + "_".join(name.upper() for name in failed)
    else:
        classification = "BLOCK_P10_INTEGRATION"

print(json.dumps({
    "classification": classification,
    "runner_exit_code": runner_rc,
    "probe": payload,
}, indent=2, ensure_ascii=False))
