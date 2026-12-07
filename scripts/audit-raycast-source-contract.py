#!/usr/bin/env python3
import json
import re
import subprocess
import sys
from pathlib import Path

if len(sys.argv) != 2:
    raise SystemExit("usage: audit-raycast-source-contract.py /path/to/isaacsim-source-6.0.1")

root = Path(sys.argv[1]).expanduser().resolve()
expected = "987015050efebfd0cd5d3736ae47fffe5adee308"

ray = root / "source/extensions/isaacsim.sensors.experimental.physics/plugins/isaacsim.sensors.experimental.physics/RaycastSensorImpl.cpp"
premake = root / "source/extensions/isaacsim.sensors.experimental.physics/premake5.lua"
prims_ext = root / "source/extensions/isaacsim.core.experimental.prims/python/impl/extension.py"

out = {
    "expected_commit": expected,
    "actual_commit": None,
    "commit_match": False,
    "stock_plugin_adds_cuda_dependencies": False,
    "raycast_uses_scene_query": False,
    "raycast_initializes_cpu_device": False,
    "velocity_reads_guarded_by_time_offsets": False,
    "configurable_primdata_provider_hook": False,
    "contract_ok": False,
}

if (root / ".git").exists():
    cp = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
    )
    if cp.returncode == 0:
        out["actual_commit"] = cp.stdout.strip()
        out["commit_match"] = out["actual_commit"] == expected

if ray.exists():
    s = ray.read_text(errors="replace")
    out["raycast_uses_scene_query"] = (
        "IPhysicsSceneQuery" in s and "raycastClosest" in s
    )
    out["raycast_initializes_cpu_device"] = "ensureInitialized(stageId, -1)" in s
    out["velocity_reads_guarded_by_time_offsets"] = bool(
        re.search(
            r"rigidBodyView\s*&&\s*!sensor\.rayTimeOffsets\.empty\(\)",
            s,
        )
    )

if premake.exists():
    out["stock_plugin_adds_cuda_dependencies"] = (
        "add_cuda_dependencies()" in premake.read_text(errors="replace")
    )

if prims_ext.exists():
    s = prims_ext.read_text(errors="replace")
    out["configurable_primdata_provider_hook"] = (
        "prim_data_reader_provider_extension" in s
        and "_ensure_provider_enabled" in s
    )

out["contract_ok"] = all([
    out["commit_match"],
    out["stock_plugin_adds_cuda_dependencies"],
    out["raycast_uses_scene_query"],
    out["raycast_initializes_cpu_device"],
    out["velocity_reads_guarded_by_time_offsets"],
    out["configurable_primdata_provider_hook"],
])

print("RAYCAST_SOURCE_CONTRACT=" + json.dumps(out, ensure_ascii=False))
raise SystemExit(0 if out["contract_ok"] else 4)
