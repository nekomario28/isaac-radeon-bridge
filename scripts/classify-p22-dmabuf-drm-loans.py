#!/usr/bin/env python3
import json
import re
import sys
from pathlib import Path

if len(sys.argv) != 2:
    raise SystemExit('usage: classify-p22-dmabuf-drm-loans.py LOG')

text = Path(sys.argv[1]).read_text(encoding='utf-8', errors='replace')
marker = 'P22_DMABUF_DRM_LOANS='
payload = None
for line in text.splitlines():
    if marker in line:
        try:
            payload = json.loads(line.split(marker, 1)[1].strip())
        except Exception:
            pass

runner_rc = None
for match in re.finditer(r'^RUNNER_EXIT_CODE=(\d+)$', text, re.MULTILINE):
    runner_rc = int(match.group(1))

preflight = bool(re.search(r'^P22_PHASE1_RUNNER_PREFLIGHT=PASS$', text, re.MULTILINE))
build_ok = bool(re.search(r'^P22_PHASE1_BUILD=PASS$', text, re.MULTILINE))
rx_pin = bool(re.search(r'^MESA_VK_DEVICE_SELECT_EFFECTIVE=1002:747e!$', text, re.MULTILINE))

required_true = (
    'exact_gpu',
    'dma_buf_memory',
    'drm_shared_timeline',
    'bda_producer_nonzero',
    'bda_consumer_nonzero',
    'three_loans',
    'fourth_blocked',
    'out_of_order_2_0_1',
    'checksum_exact',
    'reuse_before_collect_blocked',
    'explicit_collect_released',
    'stale_rejected',
    'cancellation_safe',
    'allocation_stable',
    'no_global_idle',
)
contract_ok = isinstance(payload, dict) and all(payload.get(k) is True for k in required_true)
final_zero = bool(
    isinstance(payload, dict)
    and int(payload.get('final_active_loans', -1)) == 0
    and int(payload.get('final_pending_retire', -1)) == 0
    and int(payload.get('producer_payload_readback_bytes', -1)) == 0
)
metrics_ok = bool(
    isinstance(payload, dict)
    and int(payload.get('peak_active_loans', 0)) >= 3
    and int(payload.get('backpressure_events', 0)) >= 2
    and int(payload.get('consumed_frames', 0)) >= 4
    and int(payload.get('cancelled_frames', 0)) >= 1
    and int(payload.get('drm_ready_waits', 0)) >= 5
    and int(payload.get('drm_completion_signals', 0)) >= 5
    and int(payload.get('consumer_evidence_readback_bytes', 0)) > 0
)
fatal = str(payload.get('fatal_stage') or '') if isinstance(payload, dict) else ''

if runner_rc == 0 and preflight and build_ok and rx_pin and contract_ok and final_zero and metrics_ok and not fatal:
    classification = 'PASS_P22_DMABUF_DRM_LOAN_CONTRACT'
elif not preflight:
    classification = 'BLOCK_P22_PHASE1_RUNNER_RESOURCE'
elif not build_ok:
    classification = 'BLOCK_P22_PHASE1_BUILD'
elif not rx_pin or not isinstance(payload, dict) or payload.get('exact_gpu') is not True:
    classification = 'BLOCK_P22_PHASE1_DEVICE_OR_PAYLOAD'
elif fatal:
    classification = 'BLOCK_P22_PHASE1_RUNTIME'
elif not contract_ok:
    classification = 'BLOCK_P22_PHASE1_CONTRACT'
elif not final_zero:
    classification = 'BLOCK_P22_PHASE1_FINAL_RETIREMENT'
elif not metrics_ok:
    classification = 'BLOCK_P22_PHASE1_METRICS'
else:
    classification = 'BLOCK_P22_PHASE1_RUNNER'

print(json.dumps({
    'classification': classification,
    'decision': 'GO_P19_P21_DMABUF_ALLOCATION_OVERLAY' if classification.startswith('PASS_') else 'HOLD_PHASE1',
    'runner_exit_code': runner_rc,
    'runner_preflight_ok': preflight,
    'build_ok': build_ok,
    'rx7800xt_pinned': rx_pin,
    'contract_ok': contract_ok,
    'final_zero': final_zero,
    'metrics_ok': metrics_ok,
    'payload': payload,
}, ensure_ascii=False, indent=2))
