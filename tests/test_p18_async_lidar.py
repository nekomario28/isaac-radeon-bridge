#!/usr/bin/env python3
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class P18AsyncLidarContractTests(unittest.TestCase):
    def test_native_contract_contains_timeline_and_loan_semantics(self):
        cpp = (ROOT / "tools/p18-vulkan-ray-backend.cpp").read_text(encoding="utf-8")
        for token in (
            "VK_SEMAPHORE_TYPE_TIMELINE",
            "VkTimelineSemaphoreSubmitInfo",
            "vkGetSemaphoreCounterValue",
            "vkWaitSemaphores",
            "VK_NULL_HANDLE), \"vkQueueSubmit(P18 async)",
            "device_address",
            "slot->loaned = true",
            "slot.loaned = false",
            "stale P18 frame sequence",
            "P18 frame pool full",
            "fullReadbackBytes",
            "summaryReadbackBytes",
        ):
            self.assertIn(token, cpp)
        self.assertNotIn("cuInit(", cpp)
        self.assertNotIn("cudaMalloc(", cpp)
        self.assertNotIn("hipMalloc(", cpp)

    def test_full_results_are_device_local_and_summary_is_gpu_consumed(self):
        cpp = (ROOT / "tools/p18-vulkan-ray-backend.cpp").read_text(encoding="utf-8")
        self.assertIn("VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT", cpp)
        self.assertIn("VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT", cpp)
        self.assertIn("summaryPipeline", cpp)
        self.assertIn("gpuConsumerDispatches", cpp)
        shader = (ROOT / "shaders/p18-lidar-summary.comp").read_text(encoding="utf-8")
        self.assertIn("atomicAdd(summary.hitCount", shader)
        self.assertIn("atomicMin(summary.minTBits", shader)
        self.assertIn("atomicXor(summary.checksum", shader)

    def test_python_api_is_explicit_about_wait_readback_and_release(self):
        src = (ROOT / "experiments/sensory_lite/vulkan_scene_cache_p18.py").read_text(
            encoding="utf-8")
        for token in (
            "class GpuLidarFrame",
            "def ready(self)",
            "def wait(self",
            "def summary(self)",
            "def readback(self)",
            "def release(self)",
            "class FramePoolFull",
            "device_scope\": \"same-vulkan-device",
            "irv18_wait_latest",
        ):
            self.assertIn(token, src)

    def test_adapter_exposes_async_submit_without_replacing_sync_api(self):
        src = (ROOT / "experiments/sensory_lite/ray_sensor_adapter.py").read_text(
            encoding="utf-8")
        self.assertIn("def lidar_scan(self", src)
        self.assertIn("def submit_lidar_frame(self", src)
        selector = (ROOT / "experiments/sensory_lite/vulkan_ray_backend.py").read_text(
            encoding="utf-8")
        self.assertIn("configure_hardened_stage_backend", selector)
        self.assertIn("configure_async_stage_backend", selector)

    def test_research_first_policy_is_repository_wide(self):
        policy = (ROOT / "docs/RESEARCH_FIRST_INTEGRATION_POLICY.md").read_text(
            encoding="utf-8")
        self.assertIn("applies to the whole", policy)
        self.assertIn("Search broadly before designing locally", policy)
        self.assertIn("Classify every candidate before reuse", policy)
        research = (ROOT / "docs/research/P18_ASYNC_GPU_LIDAR_REUSE.md").read_text(
            encoding="utf-8")
        for source in ("ROS 2", "iceoryx", "DPDK", "Disruptor", "Arrow", "dma-buf"):
            self.assertIn(source, research)


if __name__ == "__main__":
    unittest.main()
