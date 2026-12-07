#!/usr/bin/env python3
"""Production-facing batch ray/LiDAR adapter for the compatibility layer."""
from __future__ import annotations

from experiments.sensory_lite import lidar_lite, raycast_lite


class RaySensorAdapter:
    """One batch-first surface for raycast and LiDAR consumers.

    P17 keeps arbitrary ignore-prefix and USD Physics filtering on Vulkan when
    the hardened backend is active. Unfiltered LiDAR uses the native GPU beam
    generator so steady-state input does not upload one RayInput per beam.

    P18 adds an explicitly asynchronous raw-result frame API.
    `submit_lidar_frame()` returns a loaned GPU frame without doing an implicit
    host wait or full result readback.

    P19 adds `submit_pointcloud_frame()`: a same-device GPU consumer waits on
    the P18 timeline in Vulkan, compacts hit rays to a device-local point-cloud
    buffer, and returns a second loaned frame. The P18 source slot remains
    loaned until the P19 frame is complete and explicitly released.
    """

    @staticmethod
    def _backend():
        return raycast_lite._vulkan_backend()

    def cast(self, origin, direction, max_distance=100.0, both_sides=False,
             ignore_prefixes=(), source_path=None):
        backend = self._backend()
        if backend is not None and hasattr(backend, "cast_batch_filtered"):
            return backend.cast(
                origin, direction, max_distance=max_distance,
                ignore_prefixes=ignore_prefixes, source_path=source_path)
        return raycast_lite.cast(origin, direction, max_distance=max_distance,
                                 both_sides=both_sides,
                                 ignore_prefixes=ignore_prefixes)

    def cast_batch(self, origins, directions, max_distance=100.0,
                   ignore_prefixes=(), source_path=None):
        backend = self._backend()
        if backend is not None and hasattr(backend, "cast_batch_filtered"):
            return backend.cast_batch_filtered(
                origins, directions, max_distance=max_distance,
                ignore_prefixes=ignore_prefixes, source_path=source_path)
        return raycast_lite.cast_batch(origins, directions,
                                       max_distance=max_distance,
                                       ignore_prefixes=ignore_prefixes)

    def lidar_scan(self, origin, azimuth_samples=1024,
                   vertical_angles=(-15.0, -5.0, 5.0, 15.0),
                   max_distance=100.0, yaw_offset_deg=0.0,
                   ignore_prefixes=(), source_path=None,
                   gpu_resident=True):
        backend = self._backend()
        if (gpu_resident and backend is not None
                and hasattr(backend, "lidar_scan_gpu")
                and not tuple(ignore_prefixes) and source_path is None):
            scan = backend.lidar_scan_gpu(
                origin, azimuth_samples=azimuth_samples,
                vertical_angles=vertical_angles, max_distance=max_distance,
                yaw_offset_deg=yaw_offset_deg)
            scan["gpu_resident_input"] = True
            return scan

        dirs = lidar_lite.directions(azimuth_samples, vertical_angles,
                                     yaw_offset_deg)
        origins = [tuple(origin)] * len(dirs)
        hits = self.cast_batch(origins, dirs, max_distance=max_distance,
                               ignore_prefixes=ignore_prefixes,
                               source_path=source_path)
        return {
            "origin": tuple(float(x) for x in origin),
            "azimuth_samples": int(azimuth_samples),
            "vertical_angles": tuple(float(v) for v in vertical_angles),
            "ray_count": len(dirs),
            "hits": hits,
            "gpu_resident_input": False,
        }

    def submit_lidar_frame(self, origin, azimuth_samples=512,
                           vertical_angles=(-12.0, -8.0, -4.0, 0.0,
                                            4.0, 8.0, 12.0, 16.0),
                           max_distance=30.0, yaw_offset_deg=0.0):
        backend = self._backend()
        if backend is None or not hasattr(backend, "submit_lidar_frame"):
            raise RuntimeError("active ray backend does not support asynchronous GPU LiDAR frames")
        return backend.submit_lidar_frame(
            origin, azimuth_samples=azimuth_samples,
            vertical_angles=vertical_angles, max_distance=max_distance,
            yaw_offset_deg=yaw_offset_deg)

    def submit_pointcloud_frame(self, origin, azimuth_samples=512,
                                vertical_angles=(-12.0, -8.0, -4.0, 0.0,
                                                 4.0, 8.0, 12.0, 16.0),
                                max_distance=30.0, yaw_offset_deg=0.0, *,
                                frame_index=None, simulation_time=None,
                                sensor_pose=None):
        backend = self._backend()
        if backend is None or not hasattr(backend, "submit_pointcloud_frame"):
            raise RuntimeError("active ray backend does not support GPU point-cloud frames")
        return backend.submit_pointcloud_frame(
            origin, azimuth_samples=azimuth_samples,
            vertical_angles=vertical_angles, max_distance=max_distance,
            yaw_offset_deg=yaw_offset_deg, frame_index=frame_index,
            simulation_time=simulation_time, sensor_pose=sensor_pose)

    def backend_stats(self):
        backend = self._backend()
        if backend is None or not hasattr(backend, "stats"):
            return None
        stats = backend.stats()
        if hasattr(backend, "stats18"):
            stats = dict(stats)
            stats["async_lidar"] = backend.stats18()
        if hasattr(backend, "stats19"):
            stats = dict(stats)
            stats["gpu_pointcloud"] = backend.stats19()
        return stats
