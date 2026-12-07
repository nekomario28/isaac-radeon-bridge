#!/usr/bin/env python3
from pathlib import Path

root = Path(__file__).resolve().parents[1]
path = root / "scripts/probe-p12-dual-scorpion.py"
text = path.read_text(encoding="utf-8")
text.encode("ascii")

marker = "P12_VALUE_SNAPSHOT_COPY"
if marker in text:
    print("P12_VALUE_SNAPSHOT_COPY_PATCH=ALREADY_PRESENT")
    raise SystemExit(0)

old_capture = '''                reading = joint_if.get_sensor_reading(articulation_root_path)\n                if reading.is_valid:\n                    joint_snapshots.append(reading)\n'''
new_capture = '''                reading = joint_if.get_sensor_reading(articulation_root_path)\n                if reading.is_valid:\n                    # P12_VALUE_SNAPSHOT_COPY\n                    # The C++ reading exposes pointers into sensor-owned storage.\n                    # Copy at the API boundary so later physics steps cannot change\n                    # evidence that is meant to represent this specific sample.\n                    joint_snapshots.append({\n                        "dof_count": int(reading.dof_count),\n                        "dof_names": list(reading.dof_names),\n                        "positions": [float(v) for v in reading.positions],\n                        "velocities": [float(v) for v in reading.velocities],\n                        "efforts": [float(v) for v in reading.efforts],\n                        "stage_meters_per_unit": float(reading.stage_meters_per_unit),\n                    })\n'''

old_extract = '''        if joint_snapshots:\n            snap = joint_snapshots[-1]\n            names = list(snap.dof_names)\n            positions = [float(v) for v in snap.positions]\n            velocities = [float(v) for v in snap.velocities]\n            efforts = [float(v) for v in snap.efforts]\n            out["joint_state"] = {\n                "valid_snapshots": len(joint_snapshots),\n                "dof_count": int(snap.dof_count),\n                "dof_names": names,\n                "positions": positions,\n                "velocities": velocities,\n                "efforts": efforts,\n                "stage_meters_per_unit": float(snap.stage_meters_per_unit),\n            }\n'''
new_extract = '''        if joint_snapshots:\n            snap = joint_snapshots[-1]\n            names = list(snap["dof_names"])\n            positions = list(snap["positions"])\n            velocities = list(snap["velocities"])\n            efforts = list(snap["efforts"])\n            out["joint_state"] = {\n                "valid_snapshots": len(joint_snapshots),\n                "dof_count": int(snap["dof_count"]),\n                "dof_names": names,\n                "positions": positions,\n                "velocities": velocities,\n                "efforts": efforts,\n                "stage_meters_per_unit": float(snap["stage_meters_per_unit"]),\n            }\n'''

for old, new, label in (
    (old_capture, new_capture, "snapshot capture"),
    (old_extract, new_extract, "snapshot extraction"),
):
    count = text.count(old)
    if count != 1:
        raise SystemExit(f"unexpected P12 {label} block count: {count}")
    text = text.replace(old, new, 1)

# The validity gate below still references snap.dof_count in the original probe.
old_gate = '''                int(snap.dof_count) == 8\n'''
new_gate = '''                int(snap["dof_count"]) == 8\n'''
if text.count(old_gate) != 1:
    raise SystemExit("unexpected P12 snapshot gate block")
text = text.replace(old_gate, new_gate, 1)

text.encode("ascii")
path.write_text(text, encoding="utf-8")
print("P12_VALUE_SNAPSHOT_COPY_PATCH=APPLIED")
