#!/usr/bin/env python3
import json
import re
import sys
from pathlib import Path

if len(sys.argv) != 2:
    raise SystemExit('usage: classify-p20-zero-copy-interop.py LOG')

text = Path(sys.argv[1]).read_text(encoding='utf-8', errors='replace')
marker = 'P20_ZERO_COPY_INTEROP='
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

runner_preflight = bool(re.search(r'^P20_RUNNER_PREFLIGHT=PASS$', text, re.MULTILINE))
warp_ok = bool(re.search(r'^P20_WARP_PREFLIGHT=PASS$', text, re.MULTILINE))
build_ok = bool(re.search(r'^P20_BACKEND_BUILD=PASS$', text, re.MULTILINE))
shader_ok = bool(re.search(r'^P20_SHADER=PASS$', text, re.MULTILINE))
unit_ok = bool(re.search(r'^P20_UNIT=PASS$', text, re.MULTILINE))
rx_pin = bool(re.search(r'^MESA_VK_DEVICE_SELECT_EFFECTIVE=1002:747e!$', text, re.MULTILINE))

required = (
    'app_ready', 'stage_created', 'external_caps_ok', 'export_descriptor_ok',
    'gpu_timeline_chain_ok', 'imported_summary_ok', 'ros_descriptor_ok',
    'closed_descriptor_rejected', 'released_frame_rejected', 'repeat_import_ok',
    'p18_raw_readback_zero', 'p19_point_readback_zero', 'allocation_stable',
    'p20_zero_copy_ready',
)
flags_ok = bool(isinstance(payload, dict) and all(payload.get(k) is True for k in required))

stats_ok = False
if isinstance(payload, dict):
    caps = payload.get('caps') or {}
    s18 = payload.get('final_stats18') or {}
    s19 = payload.get('final_stats19') or {}
    repeat = payload.get('repeat_stats') or {}
    imported = payload.get('imported_summary') or {}
    try:
        stats_ok = (
            bool(caps.get('opaque_memory_exportable'))
            and bool(caps.get('opaque_memory_importable'))
            and bool(caps.get('opaque_semaphore_exportable'))
            and bool(caps.get('opaque_semaphore_importable'))
            and int(imported.get('count', 0)) > 0
            and imported.get('payload_host_copy') is False
            and imported.get('consumer_device') == 'distinct-vulkan-logical-device'
            and int(s18.get('full_readback_frames', -1)) == 0
            and int(s18.get('full_readback_bytes', -1)) == 0
            and int(s19.get('point_readback_frames', -1)) == 0
            and int(s19.get('point_readback_bytes', -1)) == 0
            and int(s18.get('active_loans', -1)) == 0
            and int(s19.get('active_loans', -1)) == 0
            and int((repeat.get('count') or 0)) >= 4
        )
    except Exception:
        stats_ok = False

if (runner_rc == 0 and runner_preflight and warp_ok and build_ok and shader_ok
        and unit_ok and rx_pin and flags_ok and stats_ok):
    classification = 'PASS_P20_ZERO_COPY_INTEROP'
elif not runner_preflight:
    classification = 'BLOCK_P20_RUNNER_RESOURCE'
elif not warp_ok:
    classification = 'BLOCK_P20_WARP'
elif not shader_ok:
    classification = 'BLOCK_P20_SHADER'
elif not build_ok:
    classification = 'BLOCK_P20_BUILD'
elif not unit_ok:
    classification = 'BLOCK_P20_UNIT'
elif not rx_pin:
    classification = 'BLOCK_P20_DEVICE_PIN'
elif not isinstance(payload, dict):
    classification = 'BLOCK_P20_NO_PAYLOAD'
elif not flags_ok:
    classification = 'BLOCK_P20_INTEGRATION'
elif not stats_ok:
    classification = 'BLOCK_P20_STATS'
else:
    classification = 'BLOCK_P20_RUNNER'

print(json.dumps({
    'classification': classification,
    'runner_exit_code': runner_rc,
    'runner_preflight_ok': runner_preflight,
    'warp_ok': warp_ok,
    'build_ok': build_ok,
    'shader_ok': shader_ok,
    'unit_ok': unit_ok,
    'rx7800xt_pinned': rx_pin,
    'integration_flags_ok': flags_ok,
    'stats_ok': stats_ok,
    'payload': payload,
}, ensure_ascii=False, indent=2))
