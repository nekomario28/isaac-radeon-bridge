#!/usr/bin/env python3
import json
import re
import sys
from pathlib import Path

if len(sys.argv) != 2:
    raise SystemExit('usage: classify-p17-scene-hardening.py LOG')

text = Path(sys.argv[1]).read_text(encoding='utf-8', errors='replace')
marker = 'P17_SCENE_HARDENING='
payload = None
point_marker = 'P17_POINT_INSTANCER='
point_payload = None
for line in text.splitlines():
    if marker in line:
        raw = line.split(marker, 1)[1].strip()
        try:
            payload = json.loads(raw)
        except Exception:
            pass
    if point_marker in line:
        raw = line.split(point_marker, 1)[1].strip()
        try:
            point_payload = json.loads(raw)
        except Exception:
            pass

runner_rc = None
for m in re.finditer(r'^RUNNER_EXIT_CODE=(\d+)$', text, re.MULTILINE):
    runner_rc = int(m.group(1))

build_ok = bool(re.search(r'^P17_BACKEND_BUILD=PASS$', text, re.MULTILINE))
shader_ok = bool(re.search(r'^P17_SHADER=PASS$', text, re.MULTILINE))
unit_ok = bool(re.search(r'^P17_UNIT=PASS$', text, re.MULTILINE))
rx_pin = bool(re.search(r'^MESA_VK_DEVICE_SELECT_EFFECTIVE=1002:747e!$', text, re.MULTILINE))
point_ok = bool(
    isinstance(point_payload, dict)
    and point_payload.get('point_instancer_ready') is True
    and point_payload.get('initial_hits_ok') is True
    and point_payload.get('authored_id_stability_ok') is True
    and point_payload.get('shared_blas_ok') is True
)

required = (
    'app_ready', 'stage_created', 'instancing_ok', 'prototype_shared_blas_ok',
    'collision_enabled_ok', 'ignore_filter_ok', 'filtered_pairs_ok',
    'collision_group_ok', 'moving_stress_ok', 'lifetime_ok', 'gpu_lidar_ok',
    'p17_scene_hardening_ready',
)
flags_ok = bool(isinstance(payload, dict) and all(payload.get(k) is True for k in required))

stats_ok = False
if isinstance(payload, dict):
    stats = payload.get('final_stats') or {}
    lidar = payload.get('gpu_lidar') or {}
    try:
        stats_ok = (
            int(stats.get('instance_count', 0)) >= 8
            and int(stats.get('unique_geometry_count', 0)) < int(stats.get('instance_count', 0))
            and int(stats.get('tlas_updates', 0)) >= 1024
            and int(stats.get('allocated_bytes', 0)) > 0
            and int(lidar.get('host_upload_delta', 1))
                < int(lidar.get('legacy_equivalent_input_bytes', 0)) // 100
        )
    except Exception:
        stats_ok = False

if (runner_rc == 0 and build_ok and shader_ok and unit_ok and rx_pin
        and flags_ok and stats_ok and point_ok):
    classification = 'PASS_P17_SCENE_HARDENING'
elif not build_ok:
    classification = 'BLOCK_P17_BUILD'
elif not shader_ok:
    classification = 'BLOCK_P17_SHADER'
elif not unit_ok:
    classification = 'BLOCK_P17_UNIT'
elif not rx_pin:
    classification = 'BLOCK_P17_DEVICE_PIN'
elif not isinstance(payload, dict):
    classification = 'BLOCK_P17_NO_PAYLOAD'
elif not flags_ok:
    classification = 'BLOCK_P17_INTEGRATION'
elif not stats_ok:
    classification = 'BLOCK_P17_STATS'
elif not point_ok:
    classification = 'BLOCK_P17_POINT_INSTANCER'
else:
    classification = 'BLOCK_P17_RUNNER'

print(json.dumps({
    'classification': classification,
    'runner_exit_code': runner_rc,
    'build_ok': build_ok,
    'shader_ok': shader_ok,
    'unit_ok': unit_ok,
    'rx7800xt_pinned': rx_pin,
    'integration_flags_ok': flags_ok,
    'stats_ok': stats_ok,
    'point_instancer_ok': point_ok,
    'payload': payload,
    'point_payload': point_payload,
}, ensure_ascii=False, indent=2))
