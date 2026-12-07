#!/usr/bin/env python3
"""P19 same-device GPU point-cloud consumer for P18 LiDAR frames.

P18 remains the producer and owns the raw RayResult frame loan.  P19 holds that
loan until the compact point-cloud consumer has completed and the caller
explicitly releases the point frame.  The normal P19 submit path therefore has
no raw RayResult host readback and no CPU wait between ray query and compaction.
"""
from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path

from experiments.sensory_lite.vulkan_scene_cache_p18 import VulkanSceneBackendP18


class _NativeFrame19(ctypes.Structure):
    _fields_ = [
        ("source_sequence", ctypes.c_uint64),
        ("sequence", ctypes.c_uint64),
        ("slot", ctypes.c_uint32),
        ("ray_count", ctypes.c_uint32),
        ("ready_timeline_value", ctypes.c_uint64),
        ("point_device_address", ctypes.c_uint64),
        ("point_capacity", ctypes.c_uint64),
        ("point_stride", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
        ("valid_mask_device_address", ctypes.c_uint64),
        ("valid_mask_bytes", ctypes.c_uint64),
    ]


class _NativeMeta19(ctypes.Structure):
    _fields_ = [
        ("hit_count", ctypes.c_uint32),
        ("ray_count", ctypes.c_uint32),
        ("dropped", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class _NativePoint19(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_float),
        ("y", ctypes.c_float),
        ("z", ctypes.c_float),
        ("range", ctypes.c_float),
        ("instance_id", ctypes.c_uint32),
        ("ray_index", ctypes.c_uint32),
        ("intensity", ctypes.c_float),
        ("flags", ctypes.c_uint32),
    ]


class _NativeStats19(ctypes.Structure):
    _fields_ = [
        ("slot_count", ctypes.c_uint32),
        ("max_rays", ctypes.c_uint32),
        ("active_loans", ctypes.c_uint32),
        ("peak_loans", ctypes.c_uint32),
        ("submitted_sequence", ctypes.c_uint64),
        ("completed_sequence", ctypes.c_uint64),
        ("submissions", ctypes.c_uint64),
        ("nonblocking_submissions", ctypes.c_uint64),
        ("gpu_dispatches", ctypes.c_uint64),
        ("meta_readback_bytes", ctypes.c_uint64),
        ("point_readback_frames", ctypes.c_uint64),
        ("point_readback_bytes", ctypes.c_uint64),
        ("release_before_ready", ctypes.c_uint64),
        ("point_pool_allocated_bytes", ctypes.c_uint64),
    ]


class GpuPointCloudFrame:
    """Loaned compact point-cloud frame backed by device-local Vulkan buffers."""

    def __init__(self, backend: "VulkanSceneBackendP19", source_frame,
                 native: _NativeFrame19, *, frame_index=None,
                 simulation_time=None, sensor_pose=None):
        self._backend = backend
        self._source_frame = source_frame
        self.source_sequence = int(native.source_sequence)
        self.sequence = int(native.sequence)
        self.slot = int(native.slot)
        self.ray_count = int(native.ray_count)
        self.ready_timeline_value = int(native.ready_timeline_value)
        self.point_device_address = int(native.point_device_address)
        self.point_capacity = int(native.point_capacity)
        self.point_stride = int(native.point_stride)
        self.valid_mask_device_address = int(native.valid_mask_device_address)
        self.valid_mask_bytes = int(native.valid_mask_bytes)
        self.frame_index = None if frame_index is None else int(frame_index)
        self.simulation_time = None if simulation_time is None else float(simulation_time)
        self.sensor_pose = None if sensor_pose is None else tuple(float(v) for v in sensor_pose)
        self._released = False

    def _live(self):
        if self._released or self._backend is None:
            raise RuntimeError("P19 point frame has been released")
        return self._backend

    def ready(self) -> bool:
        return self._live()._point_poll(self)

    def wait(self, timeout_ns=(1 << 64) - 1) -> bool:
        return self._live()._point_wait(self, int(timeout_ns))

    def meta(self):
        return self._live()._point_meta(self)

    def readback(self):
        """Explicit compatibility/debug readback of compact points only."""
        return self._live()._point_readback(self)

    def release(self):
        if self._released:
            raise RuntimeError("P19 point frame already released")
        backend = self._live()
        backend._point_release(self)
        # P18 raw slot stays loaned until P19 completion/release, preventing a
        # producer reuse while the GPU point consumer still reads RayResult[].
        self._source_frame.release()
        self._released = True
        backend._point_frames.pop(self.sequence, None)
        self._source_frame = None
        self._backend = None

    def metadata(self):
        return {
            "source_sequence": self.source_sequence,
            "sequence": self.sequence,
            "slot": self.slot,
            "ray_count": self.ray_count,
            "ready_timeline_value": self.ready_timeline_value,
            "point_device_address": self.point_device_address,
            "point_capacity": self.point_capacity,
            "point_stride": self.point_stride,
            "valid_mask_device_address": self.valid_mask_device_address,
            "valid_mask_bytes": self.valid_mask_bytes,
            "device_scope": "same-vulkan-device",
            "representation": "compact-xyz-range-instance-ray-intensity-flags",
            "frame_index": self.frame_index,
            "simulation_time": self.simulation_time,
            "sensor_pose": self.sensor_pose,
            "released": self._released,
        }

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if not self._released:
            if not self.ready():
                self.wait()
            self.release()
        return False

    def __del__(self):
        try:
            if not self._released and self._backend is not None:
                if not self.ready():
                    self.wait()
                self.release()
        except Exception:
            pass


class VulkanSceneBackendP19(VulkanSceneBackendP18):
    def __init__(self, stage, exclude_prefixes=(), library_path=None,
                 spirv_path=None, summary_spirv_path=None, point_spirv_path=None,
                 observe=True, slot_count=3, max_rays=4096):
        root = Path(__file__).resolve().parents[2]
        library_path = Path(library_path or os.environ.get(
            "ISAAC_RADEON_VULKAN_RAY_LIB", root / "build/p19/libisaac_radeon_vulkan_ray.so"))
        spirv_path = Path(spirv_path or os.environ.get(
            "ISAAC_RADEON_VULKAN_RAY_SPV", root / "build/p19/shaders/ray-query.comp.spv"))
        summary_spirv_path = Path(summary_spirv_path or os.environ.get(
            "ISAAC_RADEON_P18_SUMMARY_SPV", root / "build/p19/shaders/lidar-summary.comp.spv"))
        point_spirv_path = Path(point_spirv_path or os.environ.get(
            "ISAAC_RADEON_P19_POINT_SPV", root / "build/p19/shaders/lidar-pointcloud.comp.spv"))
        self.point_spirv_path = point_spirv_path
        self._point_frames = {}
        self._p19_initialized = False

        super().__init__(
            stage, exclude_prefixes=exclude_prefixes,
            library_path=library_path, spirv_path=spirv_path,
            summary_spirv_path=summary_spirv_path, observe=observe,
            slot_count=slot_count, max_rays=max_rays)
        try:
            self._bind_p19()
            self._check19(self._lib.irv19_init(
                self._handle, str(point_spirv_path).encode()), "irv19_init failed")
            self._p19_initialized = True
        except Exception:
            super().close()
            raise

    def _bind_p19(self):
        lib = self._lib
        lib.irv19_init.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.irv19_init.restype = ctypes.c_int
        lib.irv19_cleanup.argtypes = [ctypes.c_void_p]
        lib.irv19_cleanup.restype = ctypes.c_int
        lib.irv19_submit_pointcloud.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64,
            ctypes.POINTER(_NativeFrame19)]
        lib.irv19_submit_pointcloud.restype = ctypes.c_int
        lib.irv19_poll.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64,
                                   ctypes.POINTER(ctypes.c_uint32)]
        lib.irv19_poll.restype = ctypes.c_int
        lib.irv19_wait.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64,
                                   ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint32)]
        lib.irv19_wait.restype = ctypes.c_int
        lib.irv19_get_meta.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64,
                                       ctypes.POINTER(_NativeMeta19)]
        lib.irv19_get_meta.restype = ctypes.c_int
        lib.irv19_readback_points.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64,
            ctypes.POINTER(_NativePoint19), ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32)]
        lib.irv19_readback_points.restype = ctypes.c_int
        lib.irv19_release.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64]
        lib.irv19_release.restype = ctypes.c_int
        lib.irv19_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NativeStats19)]
        lib.irv19_get_stats.restype = ctypes.c_int

    def _check19(self, rc, prefix):
        if int(rc) != 0:
            raise RuntimeError(self._error(prefix))

    def submit_pointcloud_frame(self, origin, azimuth_samples=512,
                                vertical_angles=(-12.0, -8.0, -4.0, 0.0,
                                                 4.0, 8.0, 12.0, 16.0),
                                max_distance=30.0, yaw_offset_deg=0.0,
                                tmin=0.001, sync_scene=True, *, frame_index=None,
                                simulation_time=None, sensor_pose=None):
        if simulation_time is not None and not math.isfinite(float(simulation_time)):
            raise ValueError("simulation_time must be finite")
        if sensor_pose is not None:
            sensor_pose = tuple(float(v) for v in sensor_pose)
            if len(sensor_pose) not in (7, 16) or not all(math.isfinite(v) for v in sensor_pose):
                raise ValueError("sensor_pose must be a finite xyz+quaternion(7) or matrix(16)")

        source = super().submit_lidar_frame(
            origin, azimuth_samples=azimuth_samples,
            vertical_angles=vertical_angles, max_distance=max_distance,
            yaw_offset_deg=yaw_offset_deg, tmin=tmin, sync_scene=sync_scene)
        native = _NativeFrame19()
        try:
            self._check19(self._lib.irv19_submit_pointcloud(
                self._handle, source.slot, source.sequence, ctypes.byref(native)),
                "irv19_submit_pointcloud failed")
        except Exception:
            if not source.ready():
                source.wait()
            source.release()
            raise

        frame = GpuPointCloudFrame(
            self, source, native, frame_index=frame_index,
            simulation_time=simulation_time, sensor_pose=sensor_pose)
        self._point_frames[frame.sequence] = frame
        return frame

    def _point_poll(self, frame):
        ready = ctypes.c_uint32(0)
        self._check19(self._lib.irv19_poll(
            self._handle, frame.slot, frame.sequence, ctypes.byref(ready)),
            "irv19_poll failed")
        return bool(ready.value)

    def _point_wait(self, frame, timeout_ns):
        ready = ctypes.c_uint32(0)
        self._check19(self._lib.irv19_wait(
            self._handle, frame.slot, frame.sequence, ctypes.c_uint64(timeout_ns),
            ctypes.byref(ready)), "irv19_wait failed")
        return bool(ready.value)

    def _point_meta(self, frame):
        native = _NativeMeta19()
        self._check19(self._lib.irv19_get_meta(
            self._handle, frame.slot, frame.sequence, ctypes.byref(native)),
            "irv19_get_meta failed")
        return {
            "hit_count": int(native.hit_count),
            "ray_count": int(native.ray_count),
            "dropped": int(native.dropped),
            "full_raw_readback": False,
        }

    def _point_readback(self, frame):
        meta = self._point_meta(frame)
        count = meta["hit_count"]
        if count <= 0:
            return {"points": [], "meta": meta, "frame": frame.metadata(),
                    "compact_point_readback": True, "full_raw_readback": False}
        points = (_NativePoint19 * count)()
        out_count = ctypes.c_uint32(0)
        self._check19(self._lib.irv19_readback_points(
            self._handle, frame.slot, frame.sequence, points, count,
            ctypes.byref(out_count)), "irv19_readback_points failed")
        out = []
        for i in range(int(out_count.value)):
            p = points[i]
            item = {
                "x": float(p.x), "y": float(p.y), "z": float(p.z),
                "range": float(p.range), "instance_id": int(p.instance_id),
                "ray_index": int(p.ray_index), "intensity": float(p.intensity),
                "flags": int(p.flags),
            }
            if p.instance_id:
                item.update(self.identity_for_id(int(p.instance_id)))
            out.append(item)
        return {
            "points": out,
            "meta": meta,
            "frame": frame.metadata(),
            "compact_point_readback": True,
            "full_raw_readback": False,
        }

    def _point_release(self, frame):
        self._check19(self._lib.irv19_release(
            self._handle, frame.slot, frame.sequence), "irv19_release failed")

    def stats19(self):
        native = _NativeStats19()
        self._check19(self._lib.irv19_get_stats(self._handle, ctypes.byref(native)),
                      "irv19_get_stats failed")
        return {name: int(getattr(native, name)) for name, _ in _NativeStats19._fields_}

    def close(self):
        if getattr(self, "_handle", None) and getattr(self, "_p19_initialized", False):
            for frame in list(self._point_frames.values()):
                try:
                    if not frame.ready():
                        frame.wait()
                    frame.release()
                except Exception:
                    pass
            self._point_frames.clear()
            try:
                self._lib.irv19_cleanup(self._handle)
            finally:
                self._p19_initialized = False
        super().close()
