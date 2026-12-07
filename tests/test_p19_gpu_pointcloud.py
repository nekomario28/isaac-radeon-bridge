#!/usr/bin/env python3
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class P19GpuPointCloudContractTests(unittest.TestCase):
    def test_native_consumer_reuses_p18_device_and_timeline(self):
        cpp = (ROOT / "tools/p19-vulkan-pointcloud-consumer.cpp").read_text(encoding="utf-8")
        for token in (
            '#include "p18-vulkan-ray-backend.cpp"',
            "backend->timeline",
            "VkTimelineSemaphoreSubmitInfo",
            "vkQueueSubmit(P19 point consumer)",
            "point_device_address",
            "valid_mask_device_address",
            "stale P19 point frame sequence",
            "P19 point frame must be ready before release",
            "point_pool_allocated_bytes",
        ):
            self.assertIn(token, cpp)
        for forbidden in ("cuInit(", "cudaMalloc(", "hipMalloc(", "irv18_readback("):
            self.assertNotIn(forbidden, cpp)

    def test_point_buffers_are_device_local_and_compacted_on_gpu(self):
        cpp = (ROOT / "tools/p19-vulkan-pointcloud-consumer.cpp").read_text(encoding="utf-8")
        self.assertIn("VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT", cpp)
        self.assertIn("VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT", cpp)
        self.assertIn("vkCmdDispatch", cpp)
        shader = (ROOT / "shaders/p19-lidar-pointcloud.comp").read_text(encoding="utf-8")
        for token in (
            "atomicAdd(meta.hitCount, 1u)",
            "atomicOr(validMask.words",
            "origin + direction * distance",
            "floatBitsToUint(1.0)",
        ):
            self.assertIn(token, shader)

    def test_python_binding_holds_source_loan_until_point_release(self):
        src = (ROOT / "experiments/sensory_lite/vulkan_scene_cache_p19.py").read_text(
            encoding="utf-8")
        for token in (
            "class GpuPointCloudFrame",
            "def ready(self)",
            "def wait(self",
            "def meta(self)",
            "def readback(self)",
            "self._source_frame.release()",
            "frame_index",
            "simulation_time",
            "sensor_pose",
            "irv19_submit_pointcloud",
            "irv19_cleanup",
        ):
            self.assertIn(token, src)

    def test_production_adapter_exposes_pointcloud_submit(self):
        adapter = (ROOT / "experiments/sensory_lite/ray_sensor_adapter.py").read_text(
            encoding="utf-8")
        self.assertIn("def submit_pointcloud_frame(self", adapter)
        self.assertIn('stats["gpu_pointcloud"] = backend.stats19()', adapter)
        selector = (ROOT / "experiments/sensory_lite/p19_pointcloud_backend.py").read_text(
            encoding="utf-8")
        self.assertIn("configure_pointcloud_stage_backend", selector)
        self.assertIn("VulkanSceneBackendP19", selector)

    def test_research_records_reuse_and_deferred_boundaries(self):
        research = (ROOT / "docs/research/P19_GPU_POINTCLOUD_REUSE.md").read_text(
            encoding="utf-8")
        for token in (
            "Vulkan timeline semaphores", "ROS 2 loaned-message", "NITROS/GXF",
            "Arrow C Device Interface", "GStreamer/iceoryx", "Cross-process export",
            "P18 raw full-result readback remains exactly zero",
        ):
            self.assertIn(token, research)


if __name__ == "__main__":
    unittest.main()
