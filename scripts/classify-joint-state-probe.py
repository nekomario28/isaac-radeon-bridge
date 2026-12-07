#!/usr/bin/env python3
import json
import re
import sys
from pathlib import Path

if len(sys.argv) != 2:
    raise SystemExit("usage: classify-joint-state-probe.py LOG")

text = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
marker = "CPU_PROVIDER_JOINT_STATE_PROBE="
payload = None
for line in text.splitlines():
    if marker in line:
        raw = line.split(marker, 1)[1].strip()
        try:
            payload = json.loads(raw)
        except Exception:
            pass

runner_rc = None
m = re.search(r"runner_exit_code=(\d+)", text)
if m:
    runner_rc = int(m.group(1))

if not isinstance(payload, dict):
    classification = "BLOCK_JOINT_STATE_NO_MARKER"
elif payload.get("official_joint_state_ready") is True and runner_rc in (None, 0):
    classification = "PASS_CPU_PROVIDER_OFFICIAL_JOINT_STATE"
elif payload.get("create_sensor") is not True:
    classification = "BLOCK_JOINT_STATE_CREATE_SENSOR"
elif not (payload.get("reading") or {}).get("is_valid"):
    classification = "BLOCK_JOINT_STATE_INVALID_READING"
elif payload.get("dof_count_one") is not True:
    classification = "BLOCK_JOINT_STATE_DOF_COUNT"
elif payload.get("dof_name_ok") is not True:
    classification = "BLOCK_JOINT_STATE_DOF_NAME"
elif payload.get("dof_type_revolute") is not True:
    classification = "BLOCK_JOINT_STATE_DOF_TYPE"
elif payload.get("finite_state") is not True:
    classification = "BLOCK_JOINT_STATE_NONFINITE"
elif payload.get("position_nonzero") is not True:
    classification = "BLOCK_JOINT_STATE_POSITION_STATIC"
else:
    classification = "BLOCK_CPU_PROVIDER_OFFICIAL_JOINT_STATE"

out = {
    "classification": classification,
    "runner_exit_code": runner_rc,
    "probe": payload,
}
print(json.dumps(out, indent=2, ensure_ascii=False))
