#!/usr/bin/env python3
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class P21ReviewSafetyTests(unittest.TestCase):
    def test_cancel_performs_external_round_trip_before_reacquire(self):
        src = (ROOT / "tools/p21-vulkan-retirement-final.cpp").read_text(encoding="utf-8")
        for token in (
            '#define irv21_close_export irv21_close_export_unsafe_base21',
            'struct OwnershipBridge21',
            'VK_QUEUE_FAMILY_EXTERNAL, queueFamily',
            'queueFamily, VK_QUEUE_FAMILY_EXTERNAL',
            'vkQueueSubmit(P21 external cancel acquire/release)',
            'desc.ready_timeline_value',
            'desc.completion_timeline_value',
            'state.scheduleProducerReacquire(key, desc->completion_timeline_value)',
        ):
            self.assertIn(token, src)
        self.assertLess(
            src.index('bridge.handBack(*desc)'),
            src.index('state.scheduleProducerReacquire(key, desc->completion_timeline_value)'))
        public_tail = src.split('#undef irv21_close_export', 1)[1]
        self.assertNotIn('scheduleProducerReacquire(key, it->second.readyValue)', public_tail)

    def test_checked_removal_preflights_before_any_native_or_python_mutation(self):
        native = (ROOT / "tools/p21-vulkan-retirement-final.cpp").read_text(encoding="utf-8")
        py = (ROOT / "experiments/sensory_lite/vulkan_scene_cache_p21_final.py").read_text(
            encoding="utf-8")
        for token in (
            'preflightFinalGeometryRemoval21',
            'retirement.stagedMeshes.reserve',
            'irv21_remove_path_checked',
            'P21 checked geometry removal retirement bound reached',
            'const uint64_t sceneBytes = asBytes21(backend.tlas)',
            'bufferBytes21(backend.instances)',
            'bufferBytes21(backend.tlasScratch)',
        ):
            self.assertIn(token, native)
        helper = native.split('void preflightFinalGeometryRemoval21', 1)[1].split(
            '} // namespace', 1)[0]
        self.assertIn('retirement.stagedMeshes.reserve', helper)
        self.assertIn('sceneBytes', helper)
        tx = native.split('int irv21_remove_path_checked', 1)[1]
        self.assertLess(tx.index('preflightFinalGeometryRemoval21'),
                        tx.index('irv17_remove_instance(handle, object_id)'))

        body = py.split('    def _remove_path(self, path):', 1)[1]
        self.assertLess(body.index('irv21_remove_path_checked'),
                        body.index('self._records.pop(path, None)'))
        self.assertLess(body.index('irv21_remove_path_checked'),
                        body.index('self._geometry_refs.pop(gid, None)'))

    def test_completed_external_lease_requires_explicit_collect_before_submit(self):
        py = (ROOT / "experiments/sensory_lite/vulkan_scene_cache_p21_final.py").read_text(
            encoding="utf-8")
        body = py.split('    def submit_pointcloud_frame(self, *args, **kwargs):', 1)[1].split(
            '    def _remove_path(self, path):', 1)[0]
        self.assertIn('_descriptor_closed', body)
        self.assertIn('_retired', body)
        self.assertIn('FramePoolFull', body)
        self.assertIn('awaits explicit collect_retired', body)
        self.assertNotIn('self.collect_retired()', body)

    def test_canonical_selector_and_build_use_final_layers(self):
        selector = (ROOT / "experiments/sensory_lite/p21_retirement_backend.py").read_text(
            encoding="utf-8")
        run = (ROOT / "scripts/run-p21-deferred-retirement.sh").read_text(encoding="utf-8")
        self.assertIn('vulkan_scene_cache_p21_final import VulkanSceneBackendP21', selector)
        self.assertIn('tools/p21-vulkan-retirement-final.cpp', run)
        self.assertIn('vulkan_scene_cache_p21_final.py', run)
        self.assertIn('tests.test_p21_review_safety', run)

    def test_successful_cancel_bridge_has_no_device_idle(self):
        src = (ROOT / "tools/p21-vulkan-retirement-final.cpp").read_text(encoding="utf-8")
        handback = src.split('    void handBack(const Irv21Export & desc)', 1)[1].split(
            '    void cleanupBuffer', 1)[0]
        self.assertIn('vkWaitForFences', handback)
        self.assertIn('cleanup(false)', handback)
        self.assertNotIn('::vkDeviceWaitIdle(', handback)


if __name__ == "__main__":
    unittest.main()
