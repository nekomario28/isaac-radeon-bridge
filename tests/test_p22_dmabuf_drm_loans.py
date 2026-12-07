#!/usr/bin/env python3
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'tools' / 'p22-dmabuf-drm-loans.cpp'
RUNNER = ROOT / 'scripts' / 'run-p22-dmabuf-drm-loans.sh'
CLASSIFIER = ROOT / 'scripts' / 'classify-p22-dmabuf-drm-loans.py'


def good_payload():
    return {
        'exact_gpu': True,
        'device_name': 'AMD Radeon RX 7800 XT',
        'drm_render_node': '/dev/dri/renderD128',
        'dma_buf_memory': True,
        'drm_shared_timeline': True,
        'bda_producer_nonzero': True,
        'bda_consumer_nonzero': True,
        'three_loans': True,
        'fourth_blocked': True,
        'out_of_order_2_0_1': True,
        'checksum_exact': True,
        'reuse_before_collect_blocked': True,
        'explicit_collect_released': True,
        'stale_rejected': True,
        'cancellation_safe': True,
        'allocation_stable': True,
        'no_global_idle': True,
        'consumed_frames': 4,
        'cancelled_frames': 1,
        'peak_active_loans': 3,
        'backpressure_events': 2,
        'collect_calls': 3,
        'drm_ready_waits': 5,
        'drm_completion_signals': 5,
        'producer_payload_readback_bytes': 0,
        'consumer_evidence_readback_bytes': 4 * 1024 * 1024,
        'external_allocation_events': 6,
        'final_active_loans': 0,
        'final_pending_retire': 0,
        'final_retire_value': 5,
        'fatal_stage': '',
    }


def classify(payload, rc=0):
    lines = [
        'MESA_VK_DEVICE_SELECT_EFFECTIVE=1002:747e!',
        'P22_PHASE1_RUNNER_PREFLIGHT=PASS',
        'P22_PHASE1_BUILD=PASS',
        'P22_DMABUF_DRM_LOANS=' + json.dumps(payload, separators=(',', ':')),
        f'RUNNER_EXIT_CODE={rc}',
    ]
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', delete=False) as f:
        f.write('\n'.join(lines) + '\n')
        path = Path(f.name)
    try:
        return json.loads(subprocess.check_output([sys.executable, str(CLASSIFIER), str(path)], text=True))
    finally:
        path.unlink(missing_ok=True)


class P22DmabufDrmLoansTests(unittest.TestCase):
    def test_source_uses_real_dmabuf_external_ownership_and_drm_timeline(self):
        text = SOURCE.read_text(encoding='utf-8')
        for token in (
            'VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT',
            'VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT',
            'VK_QUEUE_FAMILY_EXTERNAL',
            'drmSyncobjFDToHandle',
            'drmSyncobjTimelineWait',
            'drmSyncobjTimelineSignal',
            'CLOCK_MONOTONIC',
            'vkCmdFillBuffer',
            'vkCmdCopyBuffer',
            'words[i] != s.pattern',
            'lastPayloadExact',
            'vkWaitForFences',
            'vkWaitSemaphores',
            'stale token generation',
            'POOL_FULL',
        ):
            self.assertIn(token, text)
        self.assertIn('if (!s.lastPayloadExact || s.lastChecksum != expected)', text)
        self.assertNotIn('vkDeviceWaitIdle', text)
        self.assertNotIn('vkQueueWaitIdle', text)

    def test_runner_preserves_resource_guard_and_exact_radeon_pin(self):
        text = RUNNER.read_text(encoding='utf-8')
        self.assertIn('runner-preflight.sh', text)
        self.assertIn('ISAAC_RADEON_MIN_FREE_GIB', text)
        self.assertIn('bootstrap-vulkan-headers.sh', text)
        self.assertIn('isaac_radeon_select_vulkan_device', text)
        subprocess.run(['bash', '-n', str(RUNNER)], check=True)

    def test_complete_contract_passes(self):
        result = classify(good_payload())
        self.assertEqual(result['classification'], 'PASS_P22_DMABUF_DRM_LOAN_CONTRACT')
        self.assertEqual(result['decision'], 'GO_P19_P21_DMABUF_ALLOCATION_OVERLAY')

    def test_reuse_before_collect_is_hard_failure(self):
        payload = good_payload()
        payload['reuse_before_collect_blocked'] = False
        result = classify(payload)
        self.assertEqual(result['classification'], 'BLOCK_P22_PHASE1_CONTRACT')

    def test_nonzero_final_retirement_is_hard_failure(self):
        payload = good_payload()
        payload['final_pending_retire'] = 1
        result = classify(payload)
        self.assertEqual(result['classification'], 'BLOCK_P22_PHASE1_FINAL_RETIREMENT')

    def test_runtime_fatal_is_not_reinterpreted_as_capability_absence(self):
        payload = good_payload()
        payload['fatal_stage'] = 'drmSyncobjTimelineWait ready failed errno=110'
        result = classify(payload, rc=2)
        self.assertEqual(result['classification'], 'BLOCK_P22_PHASE1_RUNTIME')


if __name__ == '__main__':
    unittest.main()
