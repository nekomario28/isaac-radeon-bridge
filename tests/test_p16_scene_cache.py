import unittest
from unittest import mock

from experiments.sensory_lite.vulkan_scene_cache import _stable_id
from experiments.sensory_lite.ray_sensor_adapter import RaySensorAdapter


class P16SceneCacheTests(unittest.TestCase):
    def test_stable_id_is_deterministic_and_24bit(self):
        occupied = {}
        first = _stable_id('/World/A', occupied)
        occupied[first] = '/World/A'
        self.assertEqual(first, _stable_id('/World/A', occupied))
        self.assertGreater(first, 0)
        self.assertLessEqual(first, 0x00FFFFFF)

    def test_stable_id_resolves_collision_without_reassigning_existing(self):
        occupied = {}
        a = _stable_id('/World/A', occupied)
        occupied[a] = '/World/Other'
        b = _stable_id('/World/A', occupied)
        self.assertNotEqual(a, b)
        self.assertGreater(b, 0)
        self.assertLessEqual(b, 0x00FFFFFF)

    def test_batch_adapter_delegates_to_shared_raycast_surface(self):
        adapter = RaySensorAdapter()
        expected = [{'hit': True, 'distance': 1.0}]
        with mock.patch('experiments.sensory_lite.raycast_lite.cast_batch', return_value=expected) as fn:
            got = adapter.cast_batch([(0,0,0)], [(1,0,0)], max_distance=3.0)
        self.assertEqual(got, expected)
        fn.assert_called_once()

    def test_lidar_adapter_is_batch_first(self):
        adapter = RaySensorAdapter()
        with mock.patch.object(adapter, 'cast_batch', return_value=[{'hit': False}] * 8) as fn:
            scan = adapter.lidar_scan((0,0,0), azimuth_samples=4,
                                      vertical_angles=(-1.0, 1.0), max_distance=5.0)
        self.assertEqual(scan['ray_count'], 8)
        self.assertEqual(len(scan['hits']), 8)
        fn.assert_called_once()


if __name__ == '__main__':
    unittest.main()
