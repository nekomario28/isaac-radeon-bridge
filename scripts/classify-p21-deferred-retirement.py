#!/usr/bin/env python3
import json
import re
import sys
from pathlib import Path

if len(sys.argv) != 2:
    raise SystemExit('usage: classify-p21-deferred-retirement.py LOG')

text = Path(sys.argv[1]).read_text(encoding='utf-8', errors='replace')
marker = 'P21_DEFERRED_RETIREMENT='
payload = None
for line in text.splitlines():
    if marker in line:
        raw = line.split(marker, 1)[1].strip()
        try:
            payload = json.loads(raw)
        except Exception:
            pass

runner_rc = None
for match in re.finditer(r'^RUNNER_EXIT_CODE=(\d+)$', text, re.MULTILINE):
    runner_rc = int(match.group(1))

runner_preflight = bool(re.search(r'^P21_RUNNER_PREFLIGHT=PASS$', text, re.MULTILINE))
warp_ok = bool(re.search(r'^P21_WARP_PREFLIGHT=PASS$', text, re.MULTILINE))
build_ok = bool(re.search(r'^P21_BACKEND_BUILD=PASS$', text, re.MULTILINE))
shader_ok = bool(re.search(r'^P21_SHADER=PASS$', text, re.MULTILINE))
unit_ok = bool(re.search(r'^P21_UNIT=PASS$', text, re.MULTILINE))
rx_pin = bool(re.search(r'^MESA_VK_DEVICE_SELECT_EFFECTIVE=1002:747e!$', text, re.MULTILINE))

required = (
    'app_ready', 'stage_created', 'external_caps_ok',
    'three_external_loans_ok', 'pool_backpressure_ok',
    'out_of_order_completion_ok', 'cancellation_retirement_ok',
    'stale_generation_ok', 'as_retirement_ok', 'scene_drain_zero',
    'device_wait_idle_zero', 'bounded_retire_ok', 'p18_raw_readback_zero',
    'p19_point_readback_zero', 'allocation_stable', 'final_retirement_empty',
    'p21_retirement_ready',
)
flags_ok = bool(isinstance(payload, dict) and all(payload.get(key) is True for key in required))

stats_ok = False
if isinstance(payload, dict):
    s18 = payload.get('final_stats18') or {}
    s19 = payload.get('final_stats19') or {}
    s21 = payload.get('final_stats21') or {}
    held = payload.get('held_stats21') or {}
    mutation = payload.get('mutation_stats') or {}
    before21 = mutation.get('before21') or {}
    after21 = mutation.get('after21') or {}
    before18 = mutation.get('before18') or {}
    after18 = mutation.get('after18') or {}
    try:
        stats_ok = (
            int(held.get('active_external_loans', -1)) >= 3
            and int(held.get('slot_count', -1)) >= 3
            and int(s21.get('active_external_loans', -1)) == 0
            and int(s21.get('pending_retire_count', -1)) == 0
            and int(s21.get('pending_retire_bytes', -1)) == 0
            and int(s21.get('peak_retire_count', -1)) <= int(s21.get('max_retire_records', -2))
            and int(s21.get('peak_retire_bytes', -1)) <= int(s21.get('max_retire_bytes', -2))
            and int(s21.get('backpressure_events', -1)) == 0
            and int(s21.get('forced_drain_count', -1)) == 0
            and int(s21.get('device_wait_idle_calls', -1)) == 0
            and int(s21.get('blas_replacement_retires', 0)) >= 6
            and int(s21.get('tlas_replacement_retires', 0)) >= 6
            and int(after21.get('device_wait_idle_calls', -1)) == int(before21.get('device_wait_idle_calls', -2))
            and int(after18.get('scene_drain_wait_calls', -1)) == int(before18.get('scene_drain_wait_calls', -2))
            and int(s18.get('full_readback_frames', -1)) == 0
            and int(s18.get('full_readback_bytes', -1)) == 0
            and int(s19.get('point_readback_frames', -1)) == 0
            and int(s19.get('point_readback_bytes', -1)) == 0
            and int(s18.get('active_loans', -1)) == 0
            and int(s19.get('active_loans', -1)) == 0
        )
    except Exception:
        stats_ok = False

if (runner_rc == 0 and runner_preflight and warp_ok and build_ok and shader_ok
        and unit_ok and rx_pin and flags_ok and stats_ok):
    classification = 'PASS_P21_DEFERRED_RETIREMENT'
elif not runner_preflight:
    classification = 'BLOCK_P21_RUNNER_RESOURCE'
elif not warp_ok:
    classification = 'BLOCK_P21_WARP'
elif not shader_ok:
    classification = 'BLOCK_P21_SHADER'
elif not build_ok:
    classification = 'BLOCK_P21_BUILD'
elif not unit_ok:
    classification = 'BLOCK_P21_UNIT'
elif not rx_pin:
    classification = 'BLOCK_P21_DEVICE_PIN'
elif not isinstance(payload, dict):
    classification = 'BLOCK_P21_NO_PAYLOAD'
elif not flags_ok:
    classification = 'BLOCK_P21_INTEGRATION'
elif not stats_ok:
    classification = 'BLOCK_P21_STATS'
else:
    classification = 'BLOCK_P21_RUNNER'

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
