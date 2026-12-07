#!/usr/bin/env python3
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASSIFIER = ROOT / 'scripts' / 'classify-p22-linux-native-caps.py'
SOURCE = ROOT / 'tools' / 'p22-linux-native-caps.cpp'
RUNNER = ROOT / 'scripts' / 'run-p22-linux-native-caps.sh'


def classify(payload, *, rc=0, preflight=True, build=True, pin=True):
    lines = []
    if pin:
        lines.append('MESA_VK_DEVICE_SELECT_EFFECTIVE=1002:747e!')
    if preflight:
        lines.append('P22_RUNNER_PREFLIGHT=PASS')
    if build:
        lines.append('P22_BUILD=PASS')
    if payload is not None:
        lines.append('P22_LINUX_NATIVE_CAPS=' + json.dumps(payload, separators=(',', ':')))
    lines.append(f'RUNNER_EXIT_CODE={rc}')
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', delete=False) as f:
        f.write('\n'.join(lines) + '\n')
        path = Path(f.name)
    try:
        out = subprocess.check_output([sys.executable, str(CLASSIFIER), str(path)], text=True)
        return json.loads(out)
    finally:
        path.unlink(missing_ok=True)


def base_payload():
    return {
        'exact_gpu': True,
        'buffer_device_address': True,
        'vendor_id': 0x1002,
        'device_id': 0x747E,
        'device_name': 'AMD Radeon RX 7800 XT',
        'ext_external_memory_fd': True,
        'ext_external_memory_dma_buf': True,
        'dma_buf_feature_exportable': True,
        'dma_buf_feature_importable': True,
        'dma_buf_compatible_handle': True,
        'actual_dma_buf_export': True,
        'actual_dma_buf_import': True,
        'allocation_bytes': 4194304,
        'source_memory_type': 0,
        'import_memory_type': 0,
        'import_memory_type_bits': 1,
        'fd_fstat_size': 4194304,
        'fd_seek_end_size': 4194304,
        'dma_buf_uapi_header': True,
        'sync_file_macros': True,
        'sync_file_export': True,
        'sync_file_import': True,
        'sync_file_export_errno': 0,
        'sync_file_import_errno': 0,
        'drm_render_node': '/dev/dri/renderD128',
        'libdrm_loaded': True,
        'drm_timeline_symbols': True,
        'drm_syncobj_created': True,
        'drm_timeline_signal': True,
        'drm_timeline_wait': True,
        'drm_create_errno': 0,
        'drm_signal_errno': 0,
        'drm_wait_errno': 0,
        'fatal_stage': '',
        'fatal_code': 0,
    }


class P22LinuxNativeCapsTests(unittest.TestCase):
    def test_source_probes_real_linux_native_interfaces(self):
        text = SOURCE.read_text(encoding='utf-8')
        for token in (
            'kRx7800XtDevice = 0x747e',
            'VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME',
            'VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT',
            'bufferDeviceAddress = VK_TRUE',
            'VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT',
            'vkGetPhysicalDeviceExternalBufferProperties',
            'vkGetMemoryFdKHR',
            'vkGetMemoryFdPropertiesKHR',
            'VkImportMemoryFdInfoKHR',
            'DMA_BUF_IOCTL_EXPORT_SYNC_FILE',
            'DMA_BUF_IOCTL_IMPORT_SYNC_FILE',
            'drmSyncobjTimelineSignal',
            'drmSyncobjTimelineWait',
        ):
            self.assertIn(token, text)
        self.assertNotIn('#include "p21-', text)

    def test_runner_keeps_resource_guard_and_exact_device_pin(self):
        text = RUNNER.read_text(encoding='utf-8')
        self.assertIn('runner-preflight.sh', text)
        self.assertIn('ISAAC_RADEON_MIN_FREE_GIB', text)
        self.assertIn('bootstrap-vulkan-headers.sh', text)
        self.assertIn('isaac_radeon_select_vulkan_device', text)
        self.assertNotIn('preflight-isaac-warp.sh', text)

    def test_full_capability_is_evidence_pass_and_two_backend_go(self):
        result = classify(base_payload())
        self.assertEqual(result['classification'], 'PASS_P22_CAPABILITY_EVIDENCE')
        self.assertTrue(result['dma_buf_sync_file_viable'])
        self.assertTrue(result['drm_syncobj_timeline_viable'])
        self.assertEqual(
            result['viable_backends'],
            ['DMA_BUF_SYNC_FILE', 'DRM_SYNCOBJ_TIMELINE'],
        )

    def test_capability_absence_is_valid_evidence_not_fake_support(self):
        payload = base_payload()
        for key in (
            'ext_external_memory_dma_buf',
            'dma_buf_feature_exportable',
            'dma_buf_feature_importable',
            'dma_buf_compatible_handle',
            'actual_dma_buf_export',
            'actual_dma_buf_import',
            'sync_file_export',
            'sync_file_import',
        ):
            payload[key] = False
        payload['fatal_stage'] = 'capability_absent_before_allocation'
        result = classify(payload)
        self.assertEqual(result['classification'], 'PASS_P22_CAPABILITY_EVIDENCE')
        self.assertEqual(result['decision'], 'KEEP_VULKAN_OPAQUE_FD_TIMELINE_ONLY')
        self.assertFalse(result['dma_buf_memory_viable'])
        self.assertFalse(result['dma_buf_sync_file_viable'])

    def test_probe_failure_is_blocked(self):
        payload = base_payload()
        payload['fatal_stage'] = 'vkCreateDevice rc=-7'
        result = classify(payload, rc=2)
        self.assertEqual(result['classification'], 'BLOCK_P22_PROBE_FATAL')
        self.assertTrue(result['probe_fatal'])


if __name__ == '__main__':
    unittest.main()
