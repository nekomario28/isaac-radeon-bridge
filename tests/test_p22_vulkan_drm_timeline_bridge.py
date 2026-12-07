#!/usr/bin/env python3
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASSIFIER = ROOT / 'scripts' / 'classify-p22-vulkan-drm-timeline-bridge.py'
SOURCE = ROOT / 'tools' / 'p22-vulkan-drm-timeline-bridge.cpp'
RUNNER = ROOT / 'scripts' / 'run-p22-vulkan-drm-timeline-bridge.sh'


def classify(payload, *, rc=0, preflight=True, build=True, pin=True):
    lines = []
    if pin:
        lines.append('MESA_VK_DEVICE_SELECT_EFFECTIVE=1002:747e!')
    if preflight:
        lines.append('P22_DRM_BRIDGE_RUNNER_PREFLIGHT=PASS')
    if build:
        lines.append('P22_DRM_BRIDGE_BUILD=PASS')
    if payload is not None:
        lines.append('P22_VULKAN_DRM_TIMELINE_BRIDGE=' + json.dumps(payload, separators=(',', ':')))
    lines.append(f'RUNNER_EXIT_CODE={rc}')
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', delete=False) as f:
        f.write('\n'.join(lines) + '\n')
        path = Path(f.name)
    try:
        return json.loads(subprocess.check_output(
            [sys.executable, str(CLASSIFIER), str(path)], text=True))
    finally:
        path.unlink(missing_ok=True)


def payload(shared=True):
    return {
        'exact_gpu': True,
        'device_name': 'AMD Radeon RX 7800 XT (RADV NAVI32)',
        'timeline_feature': True,
        'external_semaphore_fd': True,
        'opaque_fd_exportable': True,
        'opaque_fd_importable': True,
        'semaphore_created': True,
        'semaphore_fd_exported': True,
        'drm_render_node': '/dev/dri/renderD128',
        'libdrm_loaded': True,
        'fd_to_handle_symbol': True,
        'timeline_symbols': True,
        'whole_syncobj_imported': shared,
        'whole_syncobj_import_errno': 0 if shared else 22,
        'vulkan_queue_signal_7': shared,
        'drm_wait_7': shared,
        'drm_wait_7_errno': 0,
        'drm_signal_9': shared,
        'drm_signal_9_errno': 0,
        'vulkan_wait_9': shared,
        'vulkan_counter_after_drm_signal': 9 if shared else 0,
        'shared_timeline_bidirectional': shared,
        'fatal_stage': '',
        'fatal_code': 0,
    }


class P22VulkanDrmTimelineBridgeTests(unittest.TestCase):
    def test_source_probes_whole_syncobj_and_bidirectional_points(self):
        text = SOURCE.read_text(encoding='utf-8')
        for token in (
            'VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT',
            'VK_SEMAPHORE_TYPE_TIMELINE',
            'vkGetSemaphoreFdKHR',
            'drmSyncobjFDToHandle',
            'drmSyncobjTimelineSignal',
            'drmSyncobjTimelineWait',
            'vkQueueSubmit(queue, 1, &submit',
            'vkWaitSemaphores',
            'sharedTimelineBidirectional',
            'clock_gettime(CLOCK_MONOTONIC',
            'drmWaitDeadlineNs',
        ):
            self.assertIn(token, text)
        self.assertNotIn('vkDeviceWaitIdle', text)
        self.assertNotIn('vkQueueWaitIdle', text)

    def test_runner_keeps_resource_guard_and_exact_device_pin(self):
        text = RUNNER.read_text(encoding='utf-8')
        self.assertIn('runner-preflight.sh', text)
        self.assertIn('ISAAC_RADEON_MIN_FREE_GIB', text)
        self.assertIn('isaac_radeon_select_vulkan_device', text)
        self.assertIn('bootstrap-vulkan-headers.sh', text)
        self.assertNotIn('preflight-isaac-warp.sh', text)

    def test_shared_timeline_is_go(self):
        result = classify(payload(True))
        self.assertEqual(result['classification'], 'PASS_P22_DRM_TIMELINE_BRIDGE_EVIDENCE')
        self.assertEqual(result['decision'], 'GO_SHARED_VULKAN_DRM_SYNCOBJ_TIMELINE')
        self.assertTrue(result['shared_timeline_bidirectional'])

    def test_clean_incompatibility_is_valid_evidence_no_go(self):
        result = classify(payload(False))
        self.assertEqual(result['classification'], 'PASS_P22_DRM_TIMELINE_BRIDGE_EVIDENCE')
        self.assertEqual(result['decision'], 'KEEP_DMA_BUF_SYNC_FILE_FOR_CROSS_API_SYNC')
        self.assertFalse(result['shared_timeline_bidirectional'])

    def test_fatal_setup_failure_blocks_evidence(self):
        bad = payload(False)
        bad['fatal_stage'] = 'libdrm_load_failed'
        bad['fatal_code'] = 2
        result = classify(bad)
        self.assertEqual(result['classification'], 'BLOCK_P22_DRM_BRIDGE_FATAL_SETUP')
        self.assertEqual(result['fatal_stage'], 'libdrm_load_failed')

    def test_probe_failure_blocks_evidence(self):
        result = classify(payload(True), rc=2)
        self.assertEqual(result['classification'], 'BLOCK_P22_DRM_BRIDGE_PROBE')


if __name__ == '__main__':
    unittest.main()
