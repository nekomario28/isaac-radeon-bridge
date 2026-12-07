#!/usr/bin/env python3
import json
import re
import sys
from pathlib import Path

if len(sys.argv) != 2:
    raise SystemExit('usage: classify-p19-gpu-pointcloud.py LOG')

text = Path(sys.argv[1]).read_text(encoding='utf-8', errors='replace')
marker = 'P19_GPU_POINTCLOUD='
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

build_ok = bool(re.search(r'^P19_BACKEND_BUILD=PASS$', text, re.MULTILINE))
shader_ok = bool(re.search(r'^P19_SHADER=PASS$', text, re.MULTILINE))
unit_ok = bool(re.search(r'^P19_UNIT=PASS$', text, re.MULTILINE))
runner_preflight_ok = bool(re.search(r'^P19_RUNNER_PREFLIGHT=PASS$', text, re.MULTILINE))
warp_ok = bool(re.search(r'^P19_WARP_PREFLIGHT=PASS$', text, re.MULTILINE))
rx_pin = bool(re.search(r'^MESA_VK_DEVICE_SELECT_EFFECTIVE=1002:747e!$', text, re.MULTILINE))

required = (
    'app_ready', 'stage_created', 'point_pool_ok', 'nonblocking_chain_ok',
    'pool_backpressure_ok', 'gpu_compaction_ok', 'frame_metadata_ok',
    'explicit_compact_readback_ok', 'stale_handle_ok', 'steady_state_ok',
    'p18_raw_readback_zero', 'p19_gpu_pointcloud_ready',
)
flags_ok = bool(isinstance(payload, dict) and all(payload.get(k) is True for k in required))

stats_ok = False
if isinstance(payload, dict):
    s18 = payload.get('final_stats18') or {}
    s19 = payload.get('final_stats19') or {}
    steady = payload.get('steady_state') or {}
    try:
        stats_ok = (
            int(s18.get('slot_count', 0)) == 3
            and int(s18.get('max_rays', 0)) == 4096
            and int(s18.get('active_loans', -1)) == 0
            and int(s18.get('full_readback_frames', -1)) == 0
            and int(s18.get('full_readback_bytes', -1)) == 0
            and int(s19.get('slot_count', 0)) == 3
            and int(s19.get('max_rays', 0)) == 4096
            and int(s19.get('active_loans', -1)) == 0
            and int(s19.get('peak_loans', 0)) == 3
            and int(s19.get('submissions', 0)) >= 64
            and int(s19.get('nonblocking_submissions', -1)) == int(s19.get('submissions', 0))
            and int(s19.get('gpu_dispatches', -1)) == int(s19.get('submissions', 0))
            and int(s19.get('point_readback_frames', 0)) == 1
            and int(s19.get('point_readback_bytes', 0)) > 0
            and int(s19.get('release_before_ready', -1)) == 0
            and int(s19.get('point_pool_allocated_bytes', 0)) > 0
            and int(steady.get('p18_full_raw_readback_delta', -1)) == 0
            and int(steady.get('p18_allocation_delta', -1)) == 0
            and int(steady.get('p19_point_readback_delta', -1)) == 0
            and int(steady.get('p19_allocation_delta', -1)) == 0
        )
    except Exception:
        stats_ok = False

if (runner_rc == 0 and build_ok and shader_ok and unit_ok and runner_preflight_ok
        and warp_ok and rx_pin and flags_ok and stats_ok):
    classification = 'PASS_P19_GPU_POINTCLOUD'
elif not runner_preflight_ok:
    classification = 'BLOCK_P19_RUNNER_RESOURCE'
elif not warp_ok:
    classification = 'BLOCK_P19_WARP'
elif not build_ok:
    classification = 'BLOCK_P19_BUILD'
elif not shader_ok:
    classification = 'BLOCK_P19_SHADER'
elif not unit_ok:
    classification = 'BLOCK_P19_UNIT'
elif not rx_pin:
    classification = 'BLOCK_P19_DEVICE_PIN'
elif not isinstance(payload, dict):
    classification = 'BLOCK_P19_NO_PAYLOAD'
elif not flags_ok:
    classification = 'BLOCK_P19_INTEGRATION'
elif not stats_ok:
    classification = 'BLOCK_P19_STATS'
else:
    classification = 'BLOCK_P19_RUNNER'

print(json.dumps({
    'classification': classification,
    'runner_exit_code': runner_rc,
    'runner_preflight_ok': runner_preflight_ok,
    'warp_ok': warp_ok,
    'build_ok': build_ok,
    'shader_ok': shader_ok,
    'unit_ok': unit_ok,
    'rx7800xt_pinned': rx_pin,
    'integration_flags_ok': flags_ok,
    'stats_ok': stats_ok,
    'payload': payload,
}, ensure_ascii=False, indent=2))
