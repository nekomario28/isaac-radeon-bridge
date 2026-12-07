import unittest

from experiments.sensory_lite import raycast_lite
from experiments.sensory_lite.ray_sensor_adapter import RaySensorAdapter
from experiments.sensory_lite.vulkan_scene_cache_p17 import _path_related, _stable_id
from experiments.sensory_lite.vulkan_scene_cache_p17_filters import (
    VulkanSceneBackendP17Filtered,
    _collision_group_paths,
)
from experiments.sensory_lite.vulkan_scene_cache_p17_point_instancer import (
    PointInstancerSceneMixin,
    _path_is_at_or_below,
    _point_instance_identity_keys,
)


class FakeP17Backend:
    def __init__(self):
        self.filtered_calls = 0
        self.lidar_calls = 0

    def cast_batch_filtered(self, origins, directions, max_distance=100.0,
                            ignore_prefixes=(), source_path=None):
        self.filtered_calls += 1
        return [{
            "hit": True,
            "distance": 2.0,
            "backend": "vulkan-ray-query-p17",
            "prim_path": "/World/Back",
            "collider_path": "/World/Back",
        } for _ in origins]

    def cast(self, origin, direction, max_distance=100.0, **kwargs):
        return self.cast_batch_filtered([origin], [direction], max_distance=max_distance,
                                        ignore_prefixes=kwargs.get("ignore_prefixes", ()),
                                        source_path=kwargs.get("source_path"))[0]

    def lidar_scan_gpu(self, origin, azimuth_samples=1024,
                       vertical_angles=(-15.0, -5.0, 5.0, 15.0),
                       max_distance=100.0, yaw_offset_deg=0.0):
        self.lidar_calls += 1
        count = int(azimuth_samples) * len(tuple(vertical_angles))
        return {
            "origin": tuple(origin),
            "azimuth_samples": int(azimuth_samples),
            "vertical_angles": tuple(vertical_angles),
            "ray_count": count,
            "hits": [{"hit": False, "backend": "vulkan-ray-query-p17-gpu-lidar"}] * count,
        }

    def stats(self):
        return {"instance_count": 2}


class RecordingFilterIndex:
    def __init__(self, denied=()):
        self.denied = set(denied)
        self.calls = []

    def collision_allowed(self, source_path, target_path):
        self.calls.append((source_path, target_path))
        return target_path not in self.denied


class LegacyCollisionGroupTable:
    def GetGroups(self):
        return ("/World/GroupA", "/World/GroupB")


class NewCollisionGroupTable:
    def GetCollisionGroups(self):
        return ("/World/GroupA", "/World/GroupB")


class InvalidCollisionGroupTable:
    pass


class P17SceneHardeningTests(unittest.TestCase):
    def test_path_relation_is_symmetric_and_segment_aware(self):
        self.assertTrue(_path_related("/World/A", "/World/A/Geom"))
        self.assertTrue(_path_related("/World/A/Geom", "/World/A"))
        self.assertFalse(_path_related("/World/A", "/World/AB"))

    def test_point_path_relation_is_segment_aware(self):
        self.assertTrue(_path_is_at_or_below("/World/PI/Proto", "/World/PI"))
        self.assertTrue(_path_is_at_or_below("/World/PI", "/World/PI"))
        self.assertFalse(_path_is_at_or_below("/World/PI2", "/World/PI"))

    def test_point_instance_prefers_unique_authored_ids(self):
        segments, ids = _point_instance_identity_keys((9001, -7), 2)
        self.assertEqual(segments, ("id_9001", "id_m7"))
        self.assertEqual(ids, (9001, -7))

    def test_point_instance_falls_back_when_ids_are_missing_or_ambiguous(self):
        segments, ids = _point_instance_identity_keys((4, 4), 2)
        self.assertEqual(segments, ("index_0", "index_1"))
        self.assertEqual(ids, (None, None))
        segments, ids = _point_instance_identity_keys((), 2)
        self.assertEqual(segments, ("index_0", "index_1"))
        self.assertEqual(ids, (None, None))

    def test_filtered_backend_routes_through_point_instancer_mixin(self):
        self.assertTrue(issubclass(VulkanSceneBackendP17Filtered, PointInstancerSceneMixin))

    def test_point_instance_ignore_prefix_checks_real_prototype_path(self):
        backend = object.__new__(VulkanSceneBackendP17Filtered)
        backend._filters = RecordingFilterIndex()
        item = {
            "hit": True,
            "prim_path": "/World/Scatter/__IRBPointInstance_id_9001/Geom",
            "collider_path": "/World/Scatter",
            "source_collider_path": "/Library/Crate/Geom",
        }
        self.assertFalse(backend._accepted(
            item, ("/Library/Crate",), "/World/Sensor"))
        self.assertEqual(backend._filters.calls, [])

    def test_point_instance_collision_filter_checks_both_real_paths(self):
        backend = object.__new__(VulkanSceneBackendP17Filtered)
        backend._filters = RecordingFilterIndex(denied=("/Library/Crate/Geom",))
        synthetic = "/World/Scatter/__IRBPointInstance_id_9001/Geom"
        item = {
            "hit": True,
            "prim_path": synthetic,
            "collider_path": "/World/Scatter",
            "source_collider_path": "/Library/Crate/Geom",
        }
        self.assertFalse(backend._accepted(item, (), "/World/Sensor"))
        self.assertEqual(backend._filters.calls, [
            ("/World/Sensor", "/World/Scatter"),
            ("/World/Sensor", "/Library/Crate/Geom"),
        ])
        self.assertNotIn(
            ("/World/Sensor", synthetic), backend._filters.calls)

    def test_stable_id_collision_resolution(self):
        occupied = {}
        a = _stable_id("a", occupied)
        occupied[a] = "a"
        self.assertEqual(_stable_id("a", occupied), a)
        b = _stable_id("b", occupied)
        self.assertNotEqual(a, b)
        self.assertGreater(a, 0)
        self.assertLessEqual(a, 0x00FFFFFF)

    def test_collision_group_table_supports_isaac_openusd_25_11_api(self):
        expected = ["/World/GroupA", "/World/GroupB"]
        self.assertEqual(_collision_group_paths(LegacyCollisionGroupTable()), expected)
        self.assertEqual(_collision_group_paths(NewCollisionGroupTable()), expected)
        with self.assertRaises(AttributeError):
            _collision_group_paths(InvalidCollisionGroupTable())

    def test_adapter_keeps_filtering_on_p17(self):
        fake = FakeP17Backend()
        original = raycast_lite._vulkan_backend
        raycast_lite._vulkan_backend = lambda: fake
        try:
            hit = RaySensorAdapter().cast(
                (0, 0, 0), (1, 0, 0), ignore_prefixes=("/World/Front",),
                source_path="/World/Sensor")
            self.assertEqual(hit["backend"], "vulkan-ray-query-p17")
            self.assertEqual(fake.filtered_calls, 1)
        finally:
            raycast_lite._vulkan_backend = original

    def test_adapter_prefers_gpu_lidar_without_filters(self):
        fake = FakeP17Backend()
        original = raycast_lite._vulkan_backend
        raycast_lite._vulkan_backend = lambda: fake
        try:
            scan = RaySensorAdapter().lidar_scan(
                (0, 0, 1), azimuth_samples=8, vertical_angles=(0.0, 1.0),
                gpu_resident=True)
            self.assertTrue(scan["gpu_resident_input"])
            self.assertEqual(scan["ray_count"], 16)
            self.assertEqual(fake.lidar_calls, 1)
        finally:
            raycast_lite._vulkan_backend = original


if __name__ == "__main__":
    unittest.main()
