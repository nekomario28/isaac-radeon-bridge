#!/usr/bin/env python3
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class P20ZeroCopyInteropContractTests(unittest.TestCase):
    def test_native_build_reuses_p19_and_enables_fd_export_only_in_p20(self):
        src = (ROOT / "tools/p20-vulkan-zero-copy-interop.cpp").read_text(encoding="utf-8")
        for token in (
            '#include "p19-vulkan-pointcloud-consumer.cpp"',
            'VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME',
            'VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME',
            'VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT',
            'VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT',
            'VkExportMemoryAllocateInfo', 'VkExternalMemoryBufferCreateInfo',
            'VkExportSemaphoreCreateInfo', 'vkGetMemoryFdKHR', 'vkGetSemaphoreFdKHR',
            'vkImportSemaphoreFdKHR', 'VkImportMemoryFdInfoKHR',
            'VkTimelineSemaphoreSubmitInfo',
            'irv20_export_frame', 'irv20_consume_exported', 'irv20_close_export',
        ):
            self.assertIn(token, src)
        self.assertNotIn('irv19_readback_points(', src)
        self.assertNotIn('irv18_readback(', src)
        for forbidden in ('cuInit(', 'cudaMalloc(', 'hipMalloc('):
            self.assertNotIn(forbidden, src)

    def test_external_queue_ownership_is_explicit_and_conservative(self):
        owned = (ROOT / "tools/p20-vulkan-zero-copy-owned.cpp").read_text(encoding="utf-8")
        wrapper = (ROOT / "tools/p20-vk-create-device-wrap.cpp").read_text(encoding="utf-8")
        python = (ROOT / "experiments/sensory_lite/vulkan_scene_cache_p20.py").read_text(
            encoding="utf-8")
        runner = (ROOT / 'scripts/run-p20-zero-copy-interop.sh').read_text(encoding='utf-8')
        for token in (
            'VK_QUEUE_FAMILY_EXTERNAL',
            'vkQueueSubmit(P20 external release)',
            'vkQueueSubmit(P20 external acquire/consume/release)',
            'vkQueueSubmit(P20 producer acquire)',
            'VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT',
            'exportTimeline',
        ):
            self.assertIn(token, owned)
        self.assertIn('one live external point-cloud export at a time', python)
        self.assertIn('if not self._consumed:', python)
        self.assertIn('backend._consume_export(self)', python)
        self.assertIn('p20-vulkan-zero-copy-owned.cpp', runner)
        self.assertNotIn('p20-vulkan-zero-copy-final.cpp', runner)
        self.assertIn('VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES', wrapper)
        self.assertIn('--wrap=vkCreateDevice', runner)
        self.assertIn('--wrap=vkGetPhysicalDeviceExternalSemaphoreProperties', runner)

    def test_importer_shader_reads_exported_meta_and_point_payload(self):
        shader = (ROOT / "shaders/p20-imported-point-summary.comp").read_text(encoding="utf-8")
        for token in (
            'readonly buffer ImportedPoints', 'readonly buffer ImportedMeta',
            'sourceMeta.hitCount', 'sourceMeta.rayCount',
            'atomicMin(summary.minRangeBits', 'atomicXor(summary.checksum',
        ):
            self.assertIn(token, shader)

    def test_python_descriptor_keeps_fd_out_of_ros_serializable_body(self):
        src = (ROOT / "experiments/sensory_lite/vulkan_scene_cache_p20.py").read_text(
            encoding="utf-8")
        for token in (
            'class VulkanPointCloudExport', 'class VulkanSceneBackendP20',
            'def export_pointcloud_frame', 'def rosidl_descriptor',
            'SCM_RIGHTS-side-channel', 'unix-scm-rights',
            '"consumer_device": "distinct-vulkan-logical-device"',
        ):
            self.assertIn(token, src)
        body = src.split('def rosidl_descriptor', 1)[1].split('def close', 1)[0]
        self.assertNotIn('point_fd', body)
        self.assertNotIn('meta_fd', body)
        self.assertNotIn('semaphore_fd', body)

    def test_research_records_rosidl_buffer_and_sync_fd_decision(self):
        research = (ROOT / "docs/research/P20_ZERO_COPY_INTEROP_REUSE.md").read_text(
            encoding="utf-8")
        for token in (
            'rosidl::BufferBackend', 'SCM_RIGHTS', 'OPAQUE_FD', 'SYNC_FD',
            'VK_EXT_external_memory_dma_buf', 'NITROS', '4096 bytes',
        ):
            self.assertIn(token, research)


if __name__ == "__main__":
    unittest.main()
