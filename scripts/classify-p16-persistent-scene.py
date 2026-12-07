#!/usr/bin/env python3
import json
import re
import sys
from pathlib import Path

if len(sys.argv) != 2:
    raise SystemExit('usage: classify-p16-persistent-scene.py LOG')

text = Path(sys.argv[1]).read_text(encoding='utf-8', errors='replace')
marker = 'P16_PERSISTENT_SCENE='
payload = None
for line in text.splitlines():
    if marker in line:
        raw = line.split(marker, 1)[1].strip()
        try:
            payload = json.loads(raw)
        except Exception:
            pass

runner_rc = None
for m in re.finditer(r'^RUNNER_EXIT_CODE=(\d+)$', text, re.MULTILINE):
    runner_rc = int(m.group(1))

build_ok = bool(re.search(r'^P16_BACKEND_BUILD=PASS$', text, re.MULTILINE))
shader_ok = bool(re.search(r'^P16_SHADER=PASS$', text, re.MULTILINE))
unit_ok = bool(re.search(r'^P16_UNIT=PASS$', text, re.MULTILINE))
rx_pin = bool(re.search(r'^MESA_VK_DEVICE_SELECT_EFFECTIVE=1002:747e!$', text, re.MULTILINE))

required = (
    'app_ready', 'stage_created', 'initial_cache_ok', 'identity_ok',
    'physx_reference_ok', 'transform_only_ok', 'geometry_refit_ok',
    'topology_rebuild_ok', 'structural_add_remove_ok', 'automatic_sync_ok',
    'lidar_adapter_ok', 'p16_persistent_scene_ready',
)
flags_ok = bool(isinstance(payload, dict) and all(payload.get(k) is True for k in required))

stats_ok = False
if isinstance(payload, dict):
    stats = payload.get('final_stats') or {}
    try:
        stats_ok = (
            int(stats.get('mesh_count')) == 4
            and int(stats.get('blas_builds')) >= 6
            and int(stats.get('blas_refits')) >= 1
            and int(stats.get('tlas_builds')) >= 4
            and int(stats.get('tlas_updates')) >= 3
            and int(stats.get('removals')) >= 1
        )
    except Exception:
        stats_ok = False

if runner_rc == 0 and build_ok and shader_ok and unit_ok and rx_pin and flags_ok and stats_ok:
    classification = 'PASS_P16_PERSISTENT_VULKAN_SCENE_SENSOR_ADAPTER'
elif not build_ok:
    classification = 'BLOCK_P16_BUILD'
elif not shader_ok:
    classification = 'BLOCK_P16_SHADER'
elif not unit_ok:
    classification = 'BLOCK_P16_UNIT'
elif not rx_pin:
    classification = 'BLOCK_P16_DEVICE_PIN'
elif not isinstance(payload, dict):
    classification = 'BLOCK_P16_NO_PAYLOAD'
elif not flags_ok:
    classification = 'BLOCK_P16_INTEGRATION'
elif not stats_ok:
    classification = 'BLOCK_P16_INCREMENTAL_STATS'
else:
    classification = 'BLOCK_P16_RUNNER'

print(json.dumps({
    'classification': classification,
    'runner_exit_code': runner_rc,
    'build_ok': build_ok,
    'shader_ok': shader_ok,
    'unit_ok': unit_ok,
    'rx7800xt_pinned': rx_pin,
    'integration_flags_ok': flags_ok,
    'incremental_stats_ok': stats_ok,
    'payload': payload,
}, ensure_ascii=False, indent=2))
