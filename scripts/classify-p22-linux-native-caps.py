#!/usr/bin/env python3
import json
import re
import sys
from pathlib import Path

if len(sys.argv) != 2:
    raise SystemExit('usage: classify-p22-linux-native-caps.py LOG')

text = Path(sys.argv[1]).read_text(encoding='utf-8', errors='replace')
marker = 'P22_LINUX_NATIVE_CAPS='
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

runner_preflight = bool(re.search(r'^P22_RUNNER_PREFLIGHT=PASS$', text, re.MULTILINE))
build_ok = bool(re.search(r'^P22_BUILD=PASS$', text, re.MULTILINE))
rx_pin = bool(re.search(r'^MESA_VK_DEVICE_SELECT_EFFECTIVE=1002:747e!$', text, re.MULTILINE))

identity_ok = bool(
    isinstance(payload, dict)
    and payload.get('exact_gpu') is True
    and int(payload.get('vendor_id', -1)) == 0x1002
    and int(payload.get('device_id', -1)) == 0x747E
)

fatal = ''
if isinstance(payload, dict):
    fatal = str(payload.get('fatal_stage') or '')
capability_absence_only = fatal == 'capability_absent_before_allocation'
probe_fatal = bool(fatal and not capability_absence_only)

dma_buf_memory = bool(
    isinstance(payload, dict)
    and payload.get('buffer_device_address') is True
    and payload.get('ext_external_memory_fd') is True
    and payload.get('ext_external_memory_dma_buf') is True
    and payload.get('dma_buf_feature_exportable') is True
    and payload.get('dma_buf_feature_importable') is True
    and payload.get('dma_buf_compatible_handle') is True
    and payload.get('actual_dma_buf_export') is True
    and payload.get('actual_dma_buf_import') is True
)

sync_file = bool(
    dma_buf_memory
    and payload.get('dma_buf_uapi_header') is True
    and payload.get('sync_file_macros') is True
    and payload.get('sync_file_export') is True
    and payload.get('sync_file_import') is True
)

drm_timeline = bool(
    isinstance(payload, dict)
    and payload.get('libdrm_loaded') is True
    and payload.get('drm_timeline_symbols') is True
    and payload.get('drm_syncobj_created') is True
    and payload.get('drm_timeline_signal') is True
    and payload.get('drm_timeline_wait') is True
)

viable = []
if sync_file:
    viable.append('DMA_BUF_SYNC_FILE')
if dma_buf_memory and drm_timeline:
    viable.append('DRM_SYNCOBJ_TIMELINE')
if viable:
    decision = 'GO_' + '_AND_'.join(viable)
else:
    decision = 'KEEP_VULKAN_OPAQUE_FD_TIMELINE_ONLY'

# Phase 0 is an evidence gate, not a backend-support gate. Capability absence is
# useful evidence and must not be hidden by a shim. Fail only when the probe
# itself could not establish trustworthy exact-hardware evidence.
if runner_rc == 0 and runner_preflight and build_ok and rx_pin and identity_ok and not probe_fatal:
    classification = 'PASS_P22_CAPABILITY_EVIDENCE'
elif not runner_preflight:
    classification = 'BLOCK_P22_RUNNER_RESOURCE'
elif not build_ok:
    classification = 'BLOCK_P22_BUILD'
elif not rx_pin or not identity_ok:
    classification = 'BLOCK_P22_DEVICE_IDENTITY'
elif not isinstance(payload, dict):
    classification = 'BLOCK_P22_NO_PAYLOAD'
elif probe_fatal:
    classification = 'BLOCK_P22_PROBE_FATAL'
else:
    classification = 'BLOCK_P22_RUNNER'

print(json.dumps({
    'classification': classification,
    'decision': decision,
    'runner_exit_code': runner_rc,
    'runner_preflight_ok': runner_preflight,
    'build_ok': build_ok,
    'rx7800xt_pinned': rx_pin,
    'identity_ok': identity_ok,
    'probe_fatal': probe_fatal,
    'capability_absence_only': capability_absence_only,
    'dma_buf_memory_viable': dma_buf_memory,
    'dma_buf_sync_file_viable': sync_file,
    'drm_syncobj_timeline_viable': dma_buf_memory and drm_timeline,
    'viable_backends': viable,
    'payload': payload,
}, ensure_ascii=False, indent=2))
