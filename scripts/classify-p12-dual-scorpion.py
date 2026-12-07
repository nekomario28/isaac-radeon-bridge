#!/usr/bin/env python3
import json
import math
import re
import sys
from pathlib import Path

EXPECTED_SHA = "82956e251d97201d0ac46a3f84cbb532d96d13b8"
EXPECTED_DOFS = {"joint0", "joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper"}
TARGET_JOINT3_RAD = math.radians(30.0)
MAX_TARGET_ERROR_RAD = 0.25
MIN_MULTI_DOF_SPREAD = 1.0e-4
MAX_COLLAPSED_SPREAD = 1.0e-6

if len(sys.argv) != 2:
    raise SystemExit("usage: classify-p12-dual-scorpion.py LOG")

text = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
marker = "P12_DUAL_SCORPION_PROBE="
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
rx_pinned = bool(re.search(r"^MESA_VK_DEVICE_SELECT_EFFECTIVE=1002:747e!$", text, re.MULTILINE))
sha_pinned = bool(re.search(rf"^DUAL_SCORPION_UPSTREAM_SHA={EXPECTED_SHA}$", text, re.MULTILINE))

joint3_position = None
command_target_ok = False
multi_dof_spread = None
multi_dof_distinct = False
binding_fallback_used = False
cpp_jointstate_distinct = False
python_jointstate_spread = None
python_jointstate_collapsed = False
if isinstance(payload, dict):
    try:
        joint3_position = float(payload.get("joint3_position"))
        command_target_ok = bool(
            math.isfinite(joint3_position)
            and joint3_position > 0.0
            and abs(joint3_position - TARGET_JOINT3_RAD) <= MAX_TARGET_ERROR_RAD
        )
    except (TypeError, ValueError):
        pass
    try:
        positions = [float(v) for v in ((payload.get("joint_state") or {}).get("positions") or [])]
        if len(positions) == len(EXPECTED_DOFS) and all(math.isfinite(v) for v in positions):
            multi_dof_spread = max(positions) - min(positions)
            multi_dof_distinct = multi_dof_spread >= MIN_MULTI_DOF_SPREAD
    except (TypeError, ValueError):
        pass
    binding_fallback_used = payload.get("joint_state_binding_fallback_used") is True
    cpp_jointstate_distinct = payload.get("cpp_jointstate_multi_dof_distinct") is True
    try:
        py_positions = [float(v) for v in ((payload.get("python_joint_state") or {}).get("positions") or [])]
        if len(py_positions) == len(EXPECTED_DOFS) and all(math.isfinite(v) for v in py_positions):
            python_jointstate_spread = max(py_positions) - min(py_positions)
            python_jointstate_collapsed = python_jointstate_spread <= MAX_COLLAPSED_SPREAD
    except (TypeError, ValueError):
        pass

if not isinstance(payload, dict):
    classification = "BLOCK_P12_NO_MARKER"
elif runner_rc is None:
    classification = "BLOCK_P12_NO_RUNNER_EXIT"
elif not rx_pinned:
    classification = "BLOCK_P12_RX7800XT_NOT_PINNED"
elif not sha_pinned or payload.get("upstream_pinned") is not True:
    classification = "BLOCK_P12_UPSTREAM_PIN"
elif payload.get("urdf_importer_enabled") is not True:
    classification = "BLOCK_P12_URDF_IMPORTER"
elif payload.get("urdf_imported") is not True:
    classification = "BLOCK_P12_URDF_IMPORT"
elif payload.get("joint_contract_ok") is not True or set(payload.get("joint_prim_names") or []) != EXPECTED_DOFS:
    classification = "BLOCK_P12_JOINT_CONTRACT"
elif payload.get("link_contract_ok") is not True:
    classification = "BLOCK_P12_LINK_CONTRACT"
elif payload.get("provider_ready") is not True:
    classification = "BLOCK_P12_CPU_PROVIDER"
elif payload.get("simulation_context_ready") is not True:
    classification = "BLOCK_P12_SIMULATION_CONTEXT"
else:
    created = payload.get("sensor_created") or {}
    failed_create = [name for name in ("joint_state", "effort", "imu", "contact") if created.get(name) is not True]
    if failed_create:
        classification = "BLOCK_P12_SENSOR_CREATE_" + "_".join(name.upper() for name in failed_create)
    elif payload.get("simulation_context_stepped") is not True:
        classification = "BLOCK_P12_SIMULATION_STEP"
    elif payload.get("command_effective") is not True or not command_target_ok:
        classification = "BLOCK_P12_COMMAND"
    elif binding_fallback_used and not (cpp_jointstate_distinct and python_jointstate_collapsed):
        classification = "BLOCK_P12_BINDING_FALLBACK_EVIDENCE"
    elif not multi_dof_distinct:
        classification = "BLOCK_P12_COLLAPSED_MULTI_DOF_STATE"
    else:
        sensors = payload.get("sensors") or {}
        failed = [name for name in ("joint_state", "effort", "imu", "contact") if sensors.get(name) is not True]
        if failed:
            classification = "BLOCK_P12_SENSOR_" + "_".join(name.upper() for name in failed)
        elif payload.get("p12_ready") is not True:
            classification = "BLOCK_P12_INTEGRATION"
        elif runner_rc != 0:
            classification = "BLOCK_P12_RUNNER_EXIT"
        else:
            classification = "PASS_P12_DUAL_SCORPION_LEFT_CPU_PHYSICS"

print(json.dumps({
    "classification": classification,
    "runner_exit_code": runner_rc,
    "rx7800xt_pinned": rx_pinned,
    "upstream_sha_pinned": sha_pinned,
    "joint3_position": joint3_position,
    "command_target_rad": TARGET_JOINT3_RAD,
    "command_target_error_rad": None if joint3_position is None else abs(joint3_position - TARGET_JOINT3_RAD),
    "command_target_ok": command_target_ok,
    "multi_dof_position_spread": multi_dof_spread,
    "multi_dof_distinct": multi_dof_distinct,
    "binding_fallback_used": binding_fallback_used,
    "cpp_jointstate_distinct": cpp_jointstate_distinct,
    "python_jointstate_spread": python_jointstate_spread,
    "python_jointstate_collapsed": python_jointstate_collapsed,
    "probe": payload,
}, indent=2, ensure_ascii=False))
