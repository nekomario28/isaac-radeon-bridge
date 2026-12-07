#!/usr/bin/env python3
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class P21DeferredRetirementContractTests(unittest.TestCase):
    def test_native_reuses_p20_and_has_per_slot_external_clocks(self):
        src = (ROOT / "tools/p21-vulkan-retirement.cpp").read_text(encoding="utf-8")
        for token in (
            '#include "p20-vulkan-zero-copy-interop.cpp"',
            'struct SlotClock21',
            'externalTimeline',
            'retireTimeline',
            'nextExternalValue',
            'completion_timeline_value',
            'VK_QUEUE_FAMILY_EXTERNAL',
            'vkQueueSubmit(P21 external release)',
            'vkQueueSubmit(P21 producer reacquire)',
            'per-slot external timeline',
        ):
            self.assertIn(token, src)
        # Independent external consumers must not share one externally-signaled
        # completion counter. The only global timeline is producer-signaled.
        self.assertIn('std::vector<SlotClock21> slots', src)
        self.assertIn('VkSemaphore retireTimeline', src)

    def test_retirement_is_bounded_and_not_wall_clock_driven(self):
        src = (ROOT / "tools/p21-vulkan-retirement.cpp").read_text(encoding="utf-8")
        for token in (
            'P21_MAX_RETIRE_RECORDS', 'P21_MAX_RETIRE_BYTES',
            'bounded retirement queue full', 'backpressureEvents',
            'pendingRetireBytes', 'peakRetireBytes', 'oldestRetireLag',
            'vkGetSemaphoreCounterValue',
        ):
            self.assertIn(token, src)
        self.assertNotIn('std::chrono', src)
        self.assertNotIn('sleep_for', src)

    def test_as_replacement_is_publish_then_retire(self):
        src = (ROOT / "tools/p21-vulkan-retirement.cpp").read_text(encoding="utf-8")
        for token in (
            'buildReplacementMesh21', 'stageOldMesh', 'commitScene21',
            'retirePublishedScene', 'signalRetireAfterP18',
            'blasReplacementRetires', 'tlasReplacementRetires',
            'backend.tlas = newTlas', 'backend.instances = newInstances',
        ):
            self.assertIn(token, src)
        # P21 must not reintroduce P18 raw or P19 compact-payload readback.
        self.assertNotIn('irv18_readback(', src)
        self.assertNotIn('irv19_readback_points(', src)

    def test_device_idle_is_final_teardown_only_and_counted(self):
        src = (ROOT / "tools/p21-vulkan-retirement.cpp").read_text(encoding="utf-8")
        wrapper = (ROOT / "tools/p21-vk-wait-idle-wrap.cpp").read_text(encoding="utf-8")
        self.assertEqual(src.count('vkDeviceWaitIdle(backend->device)'), 1)
        self.assertIn('Defensive final teardown only', src)
        self.assertIn('__wrap_vkDeviceWaitIdle', wrapper)
        self.assertIn('irv21_device_wait_idle_calls', wrapper)

    def test_python_removes_p18_mutation_wait_only_after_p21_init(self):
        src = (ROOT / "experiments/sensory_lite/vulkan_scene_cache_p21.py").read_text(
            encoding="utf-8")
        for token in (
            'class VulkanPointCloudLease21', 'class VulkanSceneBackendP21',
            'def collect_retired', 'def export_pointcloud_frame',
            'irv21_set_geometry', 'irv21_remove_geometry', 'irv21_commit',
            'if not getattr(self, "_p21_initialized", False):',
            'return VulkanSceneBackendP18.sync(self)',
            'SCM_RIGHTS-side-channel', 'unix-scm-rights',
        ):
            self.assertIn(token, src)
        p21_sync = src.split('    def sync(self):', 1)[1].split('    def close(self):', 1)[0]
        self.assertNotIn('irv18_wait_latest', p21_sync)

    def test_ros_descriptor_never_serializes_fd_numbers(self):
        src = (ROOT / "experiments/sensory_lite/vulkan_scene_cache_p21.py").read_text(
            encoding="utf-8")
        body = src.split('    def rosidl_descriptor(self):', 1)[1].split(
            '    def __enter__', 1)[0]
        self.assertNotIn('point_fd', body)
        self.assertNotIn('meta_fd', body)
        self.assertNotIn('semaphore_fd', body)
        self.assertIn('generation', body)
        self.assertIn('completion_timeline_value', body)

    def test_research_records_retirement_clock_decisions(self):
        doc = (ROOT / "docs/research/P21_DEFERRED_RETIREMENT_REUSE.md").read_text(
            encoding="utf-8")
        for token in (
            'retire_value', 'per P19 slot', 'global `retire_timeline`',
            'VK_QUEUE_FAMILY_EXTERNAL', 'Daxa', 'wall-clock timeout',
            'BLAS', 'TLAS', 'vkDeviceWaitIdle',
        ):
            self.assertIn(token, doc)


if __name__ == "__main__":
    unittest.main()
