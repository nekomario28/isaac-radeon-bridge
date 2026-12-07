#!/usr/bin/env python3
import json
import re
import sys
from pathlib import Path

if len(sys.argv) != 2:
    raise SystemExit('usage: classify-p18-async-gpu-lidar.py LOG')

text = Path(sys.argv[1]).read_text(encoding='utf-8', errors='replace')
marker = 'P18_ASYNC_GPU_LIDAR='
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

build_ok = bool(re.search(r'^P18_BACKEND_BUILD=PASS$', text, re.MULTILINE))
shader_ok = bool(re.search(r'^P18_SHADER=PASS$', text, re.MULTILINE))
unit_ok = bool(re.search(r'^P18_UNIT=PASS$', text, re.MULTILINE))
rx_pin = bool(re.search(r'^MESA_VK_DEVICE_SELECT_EFFECTIVE=1002:747e!$', text, re.MULTILINE))

required = (
    'app_ready', 'stage_created', 'timeline_pool_ok', 'nonblocking_submit_ok',
    'pool_backpressure_ok', 'gpu_output_ok', 'gpu_consumer_ok',
    'explicit_readback_ok', 'stale_handle_ok', 'steady_state_ok',
    'p18_async_gpu_lidar_ready',
)
flags_ok = bool(isinstance(payload, dict) and all(payload.get(k) is True for k in required))

stats_ok = False
if isinstance(payload, dict):
    stats = payload.get('final_stats18') or {}
    steady = payload.get('steady_state') or {}
    try:
        stats_ok = (
            int(stats.get('slot_count', 0)) == 3
            and int(stats.get('max_rays', 0)) == 4096
            and int(stats.get('active_loans', -1)) == 0
            and int(stats.get('peak_loans', 0)) == 3
            and int(stats.get('submissions', 0)) >= 64
            and int(stats.get('nonblocking_submissions', -1)) == int(stats.get('submissions', 0))
            and int(stats.get('pool_full_events', 0)) >= 1
            and int(stats.get('gpu_consumer_dispatches', -1)) == int(stats.get('submissions', 0))
            and int(stats.get('full_readback_frames', 0)) == 1
            and int(stats.get('full_readback_bytes', 0)) == 4096 * 16
            and int(stats.get('frame_pool_allocated_bytes', 0)) > 0
            and int(steady.get('full_readback_delta', -1)) == 0
            and int(steady.get('allocation_delta', -1)) == 0
        )
    except Exception:
        stats_ok = False

if runner_rc == 0 and build_ok and shader_ok and unit_ok and rx_pin and flags_ok and stats_ok:
    classification = 'PASS_P18_ASYNC_GPU_LIDAR'
elif not build_ok:
    classification = 'BLOCK_P18_BUILD'
elif not shader_ok:
    classification = 'BLOCK_P18_SHADER'
elif not unit_ok:
    classification = 'BLOCK_P18_UNIT'
elif not rx_pin:
    classification = 'BLOCK_P18_DEVICE_PIN'
elif not isinstance(payload, dict):
    classification = 'BLOCK_P18_NO_PAYLOAD'
elif not flags_ok:
    classification = 'BLOCK_P18_INTEGRATION'
elif not stats_ok:
    classification = 'BLOCK_P18_STATS'
else:
    classification = 'BLOCK_P18_RUNNER'

print(json.dumps({
    'classification': classification,
    'runner_exit_code': runner_rc,
    'build_ok': build_ok,
    'shader_ok': shader_ok,
    'unit_ok': unit_ok,
    'rx7800xt_pinned': rx_pin,
    'integration_flags_ok': flags_ok,
    'stats_ok': stats_ok,
    'payload': payload,
}, ensure_ascii=False, indent=2))
