#!/usr/bin/env python3
import json
import re
import sys
from pathlib import Path

if len(sys.argv) != 2:
    raise SystemExit('usage: classify-p22-vulkan-drm-timeline-bridge.py LOG')

text = Path(sys.argv[1]).read_text(encoding='utf-8', errors='replace')
marker = 'P22_VULKAN_DRM_TIMELINE_BRIDGE='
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

runner_preflight = bool(re.search(r'^P22_DRM_BRIDGE_RUNNER_PREFLIGHT=PASS$', text, re.MULTILINE))
build_ok = bool(re.search(r'^P22_DRM_BRIDGE_BUILD=PASS$', text, re.MULTILINE))
rx_pin = bool(re.search(r'^MESA_VK_DEVICE_SELECT_EFFECTIVE=1002:747e!$', text, re.MULTILINE))
identity_ok = bool(isinstance(payload, dict) and payload.get('exact_gpu') is True)
shared = bool(isinstance(payload, dict) and payload.get('shared_timeline_bidirectional') is True)
fatal_stage = str(payload.get('fatal_stage') or '') if isinstance(payload, dict) else ''

if shared:
    decision = 'GO_SHARED_VULKAN_DRM_SYNCOBJ_TIMELINE'
else:
    decision = 'KEEP_DMA_BUF_SYNC_FILE_FOR_CROSS_API_SYNC'

# Like the base P22 Phase-0 classifier, this is an evidence gate. A cleanly
# measured incompatibility is PASS evidence with a NO-GO decision. Only an
# untrustworthy measurement (build/device/setup/probe failure) blocks the phase.
if runner_rc == 0 and runner_preflight and build_ok and rx_pin and identity_ok and isinstance(payload, dict) and not fatal_stage:
    classification = 'PASS_P22_DRM_TIMELINE_BRIDGE_EVIDENCE'
elif not runner_preflight:
    classification = 'BLOCK_P22_DRM_BRIDGE_RUNNER_RESOURCE'
elif not build_ok:
    classification = 'BLOCK_P22_DRM_BRIDGE_BUILD'
elif not rx_pin or not identity_ok:
    classification = 'BLOCK_P22_DRM_BRIDGE_DEVICE_IDENTITY'
elif not isinstance(payload, dict):
    classification = 'BLOCK_P22_DRM_BRIDGE_NO_PAYLOAD'
elif fatal_stage:
    classification = 'BLOCK_P22_DRM_BRIDGE_FATAL_SETUP'
else:
    classification = 'BLOCK_P22_DRM_BRIDGE_PROBE'

print(json.dumps({
    'classification': classification,
    'decision': decision,
    'runner_exit_code': runner_rc,
    'runner_preflight_ok': runner_preflight,
    'build_ok': build_ok,
    'rx7800xt_pinned': rx_pin,
    'identity_ok': identity_ok,
    'shared_timeline_bidirectional': shared,
    'fatal_stage': fatal_stage,
    'payload': payload,
}, ensure_ascii=False, indent=2))
