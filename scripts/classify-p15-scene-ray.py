#!/usr/bin/env python3
import json
import math
import re
import sys
from pathlib import Path

EXPECTED_VENDOR = 0x1002
EXPECTED_DEVICE = 0x747E

if len(sys.argv) != 2:
    raise SystemExit("usage: classify-p15-scene-ray.py LOG")
text = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")


def marker_json(marker):
    value = None
    for line in text.splitlines():
        if marker in line:
            raw = line.split(marker, 1)[1].strip()
            try:
                value = json.loads(raw)
            except Exception:
                pass
    return value


def marker_int(name):
    m = re.search(rf"^{re.escape(name)}=(\d+)$", text, re.MULTILINE)
    return int(m.group(1)) if m else None


def positive(value):
    try:
        v = float(value)
        return math.isfinite(v) and v > 0.0
    except (TypeError, ValueError):
        return False

scene = marker_json("P15_SCENE_RAY=")
isaac = marker_json("P15_ISAAC_RAY_BACKEND=")
runner_rc = marker_int("RUNNER_EXIT_CODE")
scene_rc = marker_int("P15_SCENE_RC")
isaac_rc = marker_int("P15_ISAAC_RC")
shaders_ok = bool(re.search(r"^P15_SHADERS=PASS$", text, re.MULTILINE))
scene_build_ok = bool(re.search(r"^P15_SCENE_BUILD=PASS$", text, re.MULTILINE))
backend_build_ok = bool(re.search(r"^P15_BACKEND_BUILD=PASS$", text, re.MULTILINE))
rx_pin = bool(re.search(r"^MESA_VK_DEVICE_SELECT_EFFECTIVE=1002:747e!$", text, re.MULTILINE))

identity_ok = bool(
    isinstance(scene, dict)
    and scene.get("vendor_id") == EXPECTED_VENDOR
    and scene.get("device_id") == EXPECTED_DEVICE
    and "RX 7800 XT" in str(scene.get("device_name", ""))
)
scale_ok = bool(
    isinstance(scene, dict)
    and int(scene.get("mesh_count", 0)) >= 4
    and int(scene.get("instance_count", 0)) >= 64
    and int(scene.get("base_triangle_count", 0)) >= 10000
    and int(scene.get("logical_triangle_count", 0)) >= 100000
)
update_ok = bool(
    isinstance(scene, dict)
    and scene.get("tlas_update_mode") == "VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR"
    and int(scene.get("updated_instance_count", 0)) >= 1
    and positive(scene.get("tlas_update_ms"))
    and positive(scene.get("blas_build_ms"))
    and positive(scene.get("tlas_build_ms"))
)
features_ok = bool(
    isinstance(scene, dict)
    and scene.get("buffer_device_address") is True
    and scene.get("acceleration_structure") is True
    and scene.get("ray_query") is True
    and scene.get("ray_tracing_pipeline") is True
)

benchmarks = scene.get("benchmarks", []) if isinstance(scene, dict) else []
expected_pairs = {(p, n) for p in ("divergent", "lidar64") for n in (100000, 1000000)}
seen_pairs = set()
benchmarks_ok = len(benchmarks) == 4
correctness_ok = isinstance(scene, dict) and scene.get("total_mismatch_count") == 0
for entry in benchmarks:
    try:
        pair = (str(entry["pattern"]), int(entry["ray_count"]))
        seen_pairs.add(pair)
        benchmarks_ok = benchmarks_ok and positive(entry["cpu_oracle_ms"])
        benchmarks_ok = benchmarks_ok and positive(entry["query_ms"]) and positive(entry["rt_ms"])
        benchmarks_ok = benchmarks_ok and positive(entry["query_rays_per_second"]) and positive(entry["rt_rays_per_second"])
        correctness_ok = correctness_ok and entry.get("query_mismatch_count") == 0 and entry.get("rt_mismatch_count") == 0
        correctness_ok = correctness_ok and entry.get("query_hits") == entry.get("expected_hits")
        correctness_ok = correctness_ok and entry.get("rt_hits") == entry.get("expected_hits")
    except Exception:
        benchmarks_ok = False
        correctness_ok = False
benchmarks_ok = benchmarks_ok and seen_pairs == expected_pairs

isaac_ok = bool(
    isinstance(isaac, dict)
    and isaac.get("p15_isaac_backend_ready") is True
    and isaac.get("backend_configured") is True
    and isaac.get("single_raycast_ok") is True
    and isaac.get("batch_raycast_ok") is True
    and isaac.get("lidar_ok") is True
    and isaac.get("stage_resync_ok") is True
    and isinstance(isaac.get("scene_metadata"), dict)
    and int(isaac["scene_metadata"].get("triangle_count", 0)) >= 48
)

if not shaders_ok:
    classification = "BLOCK_P15_SHADER_BUILD"
elif not scene_build_ok:
    classification = "BLOCK_P15_SCENE_BUILD"
elif not backend_build_ok:
    classification = "BLOCK_P15_BACKEND_BUILD"
elif not isinstance(scene, dict):
    classification = "BLOCK_P15_NO_SCENE_EVIDENCE"
elif not rx_pin or not identity_ok:
    classification = "BLOCK_P15_DEVICE_IDENTITY"
elif not features_ok:
    classification = "BLOCK_P15_RAY_FEATURES"
elif not scale_ok:
    classification = "BLOCK_P15_SCENE_SCALE"
elif not update_ok:
    classification = "BLOCK_P15_AS_UPDATE"
elif not correctness_ok:
    classification = "BLOCK_P15_RAY_CORRECTNESS"
elif not benchmarks_ok:
    classification = "BLOCK_P15_BENCHMARK_INVALID"
elif not isinstance(isaac, dict):
    classification = "BLOCK_P15_NO_ISAAC_EVIDENCE"
elif not isaac_ok:
    classification = "BLOCK_P15_ISAAC_BACKEND"
elif scene_rc != 0 or isaac_rc != 0 or runner_rc != 0:
    classification = "BLOCK_P15_RUNNER_EXIT"
else:
    classification = "PASS_P15_SCENE_SCALE_VULKAN_RAY_ISAAC"

print(json.dumps({
    "classification": classification,
    "runner_exit_code": runner_rc,
    "scene_exit_code": scene_rc,
    "isaac_exit_code": isaac_rc,
    "shaders_ok": shaders_ok,
    "scene_build_ok": scene_build_ok,
    "backend_build_ok": backend_build_ok,
    "rx7800xt_pinned": rx_pin,
    "identity_ok": identity_ok,
    "features_ok": features_ok,
    "scene_scale_ok": scale_ok,
    "as_update_ok": update_ok,
    "correctness_ok": correctness_ok,
    "benchmarks_ok": benchmarks_ok,
    "isaac_backend_ok": isaac_ok,
    "scene": scene,
    "isaac": isaac,
}, indent=2, ensure_ascii=False))
