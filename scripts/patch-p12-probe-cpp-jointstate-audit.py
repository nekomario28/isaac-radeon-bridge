#!/usr/bin/env python3
from pathlib import Path

root = Path(__file__).resolve().parents[1]
path = root / "scripts/probe-p12-dual-scorpion.py"
text = path.read_text(encoding="utf-8")
text.encode("ascii")

marker = "P12_CPP_JOINTSTATE_AUDIT"
if marker in text:
    print("P12_CPP_JOINTSTATE_AUDIT_PATCH=ALREADY_PRESENT")
    raise SystemExit(0)
if "P12_VALUE_SNAPSHOT_COPY" not in text:
    raise SystemExit("P12 C++ audit requires value-snapshot patch first")

sensor_anchor = '''        if not all(out["sensor_created"].values()):\n            raise RuntimeError(f"sensor create failure: {out['sensor_created']}")\n\n        # Command the real imported joint after all sensor interfaces are live.\n'''
sensor_new = '''        if not all(out["sensor_created"].values()):\n            raise RuntimeError(f"sensor create failure: {out['sensor_created']}")\n\n        # P12_CPP_JOINTSTATE_AUDIT\n        # Keep the official C++ IJointStateSensor authoritative. The compat\n        # helper first copies the normal Python binding result and only replaces\n        # it when that result is collapsed while the same C++ sensor is distinct.\n        import importlib.util\n        compat_path = Path(__file__).resolve().parent / "jointstate_binding_compat.py"\n        compat_spec = importlib.util.spec_from_file_location("p12_jointstate_binding_compat", compat_path)\n        if compat_spec is None or compat_spec.loader is None:\n            raise RuntimeError("failed to load JointState binding compatibility helper")\n        compat_module = importlib.util.module_from_spec(compat_spec)\n        compat_spec.loader.exec_module(compat_module)\n        audit_plugin = (\n            Path(__file__).resolve().parents[1]\n            / "extensions/isaac.radeon.primdata.cpu/bin/libisaac.radeon.primdata.cpu.plugin.so"\n        )\n        binding_compat = compat_module.JointStateBindingCompat(audit_plugin)\n        out["cpp_jointstate_audit_available"] = True\n\n        # Command the real imported joint after all sensor interfaces are live.\n'''
if text.count(sensor_anchor) != 1:
    raise SystemExit("unexpected sensor-create anchor")
text = text.replace(sensor_anchor, sensor_new, 1)

list_anchor = '''        joint_snapshots = []\n        effort_values = []\n'''
list_new = '''        joint_snapshots = []\n        python_joint_snapshots = []\n        cpp_audit_snapshots = []\n        joint_binding_modes = []\n        effort_values = []\n'''
if text.count(list_anchor) != 1:
    raise SystemExit("unexpected snapshot-list anchor")
text = text.replace(list_anchor, list_new, 1)

capture_anchor = '''                    joint_snapshots.append({\n                        "dof_count": int(reading.dof_count),\n                        "dof_names": list(reading.dof_names),\n                        "positions": [float(v) for v in reading.positions],\n                        "velocities": [float(v) for v in reading.velocities],\n                        "efforts": [float(v) for v in reading.efforts],\n                        "stage_meters_per_unit": float(reading.stage_meters_per_unit),\n                    })\n'''
capture_new = '''                    python_snapshot = {\n                        "dof_count": int(reading.dof_count),\n                        "dof_names": list(reading.dof_names),\n                        "positions": [float(v) for v in reading.positions],\n                        "velocities": [float(v) for v in reading.velocities],\n                        "efforts": [float(v) for v in reading.efforts],\n                        "dof_types": [int(v) for v in reading.dof_types],\n                        "stage_meters_per_unit": float(reading.stage_meters_per_unit),\n                    }\n                    python_joint_snapshots.append(python_snapshot)\n                    compat_snapshot, binding_mode, cpp_snapshot = binding_compat.snapshot(\n                        reading, articulation_root_path\n                    )\n                    joint_snapshots.append(compat_snapshot)\n                    joint_binding_modes.append(binding_mode)\n                    if cpp_snapshot is not None:\n                        cpp_audit_snapshots.append(cpp_snapshot)\n'''
if text.count(capture_anchor) != 1:
    raise SystemExit("unexpected value-snapshot capture anchor")
text = text.replace(capture_anchor, capture_new, 1)

extract_anchor = '''        if joint_snapshots:\n            snap = joint_snapshots[-1]\n'''
extract_new = '''        out["joint_state_binding_modes"] = sorted(set(joint_binding_modes))\n        out["joint_state_binding_fallback_used"] = "cpp_carbonite_jointstate_fallback" in joint_binding_modes\n\n        if python_joint_snapshots:\n            py_snap = python_joint_snapshots[-1]\n            py_positions = list(py_snap["positions"])\n            out["python_joint_state"] = {\n                **py_snap,\n                "valid_snapshots": len(python_joint_snapshots),\n                "position_spread": max(py_positions) - min(py_positions) if py_positions else 0.0,\n            }\n\n        if cpp_audit_snapshots:\n            cpp_snap = cpp_audit_snapshots[-1]\n            cpp_positions = list(cpp_snap["positions"])\n            out["cpp_joint_state"] = {\n                **cpp_snap,\n                "valid_snapshots": len(cpp_audit_snapshots),\n                "position_spread": max(cpp_positions) - min(cpp_positions) if cpp_positions else 0.0,\n            }\n            out["cpp_jointstate_multi_dof_distinct"] = bool(\n                int(cpp_snap["dof_count"]) == 8\n                and len(cpp_positions) == 8\n                and finite(cpp_positions)\n                and (max(cpp_positions) - min(cpp_positions)) > 1.0e-4\n            )\n\n        if joint_snapshots:\n            snap = joint_snapshots[-1]\n'''
if text.count(extract_anchor) != 1:
    raise SystemExit("unexpected joint extraction anchor")
text = text.replace(extract_anchor, extract_new, 1)

text.encode("ascii")
path.write_text(text, encoding="utf-8")
print("P12_CPP_JOINTSTATE_AUDIT_PATCH=APPLIED")
print("P12_JOINTSTATE_BINDING_COMPAT=COLLAPSE_ONLY")
