#!/usr/bin/env python3
"""P18 asynchronous GPU-resident LiDAR frame API.

The scene/collision implementation remains P17. P18 adds a finite producer-owned
frame pool, Vulkan timeline completion, a GPU consumer summary, and explicit
full readback/release operations.
"""
from __future__ import annotations

import ctypes
import math
import os
import struct
from pathlib import Path

from experiments.sensory_lite.vulkan_scene_cache_p17_filters import (
    VulkanSceneBackendP17Filtered,
)


class FramePoolFull(RuntimeError):
    pass


class _NativeFrame18(ctypes.Structure):
    _fields_ = [
        ("sequence", ctypes.c_uint64),
        ("slot", ctypes.c_uint32),
        ("ray_count", ctypes.c_uint32),
        ("ready_timeline_value", ctypes.c_uint64),
        ("result_device_address", ctypes.c_uint64),
        ("result_bytes", ctypes.c_uint64),
    ]


class _NativeSummary18(ctypes.Structure):
    _fields_ = [
        ("hit_count", ctypes.c_uint32),
        ("min_t_bits", ctypes.c_uint32),
        ("checksum", ctypes.c_uint32),
        ("ray_count", ctypes.c_uint32),
    ]


class _NativeStats18(ctypes.Structure):
    _fields_ = [
        ("slot_count", ctypes.c_uint32),
        ("max_rays", ctypes.c_uint32),
        ("active_loans", ctypes.c_uint32),
        ("peak_loans", ctypes.c_uint32),
        ("submitted_sequence", ctypes.c_uint64),
        ("completed_sequence", ctypes.c_uint64),
        ("submissions", ctypes.c_uint64),
        ("nonblocking_submissions", ctypes.c_uint64),
        ("pool_full_events", ctypes.c_uint64),
        ("timeline_wait_calls", ctypes.c_uint64),
        ("scene_drain_wait_calls", ctypes.c_uint64),
        ("summary_readback_bytes", ctypes.c_uint64),
        ("full_readback_frames", ctypes.c_uint64),
        ("full_readback_bytes", ctypes.c_uint64),
        ("readback_fence_wait_calls", ctypes.c_uint64),
        ("control_upload_bytes", ctypes.c_uint64),
        ("gpu_consumer_dispatches", ctypes.c_uint64),
        ("frame_pool_allocated_bytes", ctypes.c_uint64),
    ]


def _float_from_bits(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", int(bits) & 0xFFFFFFFF))[0]


class GpuLidarFrame:
    """Loaned P18 frame. Release returns the slot to the finite producer pool."""

    def __init__(self, backend: "VulkanSceneBackendP18", native: _NativeFrame18,
                 origin, azimuth_samples, vertical_angles):
        self._backend = backend
        self.sequence = int(native.sequence)
        self.slot = int(native.slot)
        self.ray_count = int(native.ray_count)
        self.ready_timeline_value = int(native.ready_timeline_value)
        self.result_device_address = int(native.result_device_address)
        self.result_bytes = int(native.result_bytes)
        self.origin = tuple(float(v) for v in origin)
        self.azimuth_samples = int(azimuth_samples)
        self.vertical_angles = tuple(float(v) for v in vertical_angles)
        self._released = False

    def _live(self):
        if self._released or self._backend is None:
            raise RuntimeError("P18 frame has been released")
        return self._backend

    def ready(self) -> bool:
        return self._live()._frame_poll(self)

    def wait(self, timeout_ns=(1 << 64) - 1) -> bool:
        return self._live()._frame_wait(self, int(timeout_ns))

    def summary(self):
        return self._live()._frame_summary(self)

    def readback(self):
        return self._live()._frame_readback(self)

    def release(self):
        if self._released:
            raise RuntimeError("P18 frame already released")
        backend = self._live()
        backend._frame_release(self)
        self._released = True
        backend._frames.pop(self.sequence, None)
        self._backend = None

    def metadata(self):
        return {
            "sequence": self.sequence,
            "slot": self.slot,
            "ray_count": self.ray_count,
            "ready_timeline_value": self.ready_timeline_value,
            "result_device_address": self.result_device_address,
            "result_bytes": self.result_bytes,
            "device_scope": "same-vulkan-device",
            "released": self._released,
        }

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if not self._released:
            self.release()
        return False

    def __del__(self):
        try:
            if not self._released and self._backend is not None:
                self.release()
        except Exception:
            pass


class VulkanSceneBackendP18(VulkanSceneBackendP17Filtered):
    def __init__(self, stage, exclude_prefixes=(), library_path=None,
                 spirv_path=None, summary_spirv_path=None, observe=True,
                 slot_count=3, max_rays=4096):
        root = Path(__file__).resolve().parents[2]
        library_path = Path(library_path or os.environ.get(
            "ISAAC_RADEON_VULKAN_RAY_LIB", root / "build/p18/libisaac_radeon_vulkan_ray.so"))
        spirv_path = Path(spirv_path or os.environ.get(
            "ISAAC_RADEON_VULKAN_RAY_SPV", root / "build/p18/shaders/ray-query.comp.spv"))
        summary_spirv_path = Path(summary_spirv_path or os.environ.get(
            "ISAAC_RADEON_P18_SUMMARY_SPV", root / "build/p18/shaders/lidar-summary.comp.spv"))
        self.summary_spirv_path = summary_spirv_path
        self.slot_count_requested = int(slot_count)
        self.max_rays_requested = int(max_rays)
        self._frames = {}
        self._p18_bound = False

        old = {name: os.environ.get(name) for name in (
            "ISAAC_RADEON_P18_SUMMARY_SPV", "ISAAC_RADEON_P18_SLOTS",
            "ISAAC_RADEON_P18_MAX_RAYS")}
        os.environ["ISAAC_RADEON_P18_SUMMARY_SPV"] = str(summary_spirv_path)
        os.environ["ISAAC_RADEON_P18_SLOTS"] = str(self.slot_count_requested)
        os.environ["ISAAC_RADEON_P18_MAX_RAYS"] = str(self.max_rays_requested)
        try:
            super().__init__(
                stage, exclude_prefixes=exclude_prefixes,
                library_path=library_path, spirv_path=spirv_path, observe=observe)
        finally:
            for name, value in old.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value

        self._bind_p18()
        self._p18_bound = True

    def _bind_p18(self):
        lib = self._lib
        lib.irv18_submit_lidar.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float), ctypes.c_uint32, ctypes.c_float,
            ctypes.c_float, ctypes.c_float, ctypes.POINTER(_NativeFrame18)]
        lib.irv18_submit_lidar.restype = ctypes.c_int
        lib.irv18_poll.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64,
                                   ctypes.POINTER(ctypes.c_uint32)]
        lib.irv18_poll.restype = ctypes.c_int
        lib.irv18_wait.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64,
                                   ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint32)]
        lib.irv18_wait.restype = ctypes.c_int
        lib.irv18_wait_latest.argtypes = [ctypes.c_void_p, ctypes.c_uint64,
                                          ctypes.POINTER(ctypes.c_uint32)]
        lib.irv18_wait_latest.restype = ctypes.c_int
        lib.irv18_get_summary.argtypes = [ctypes.c_void_p, ctypes.c_uint32,
                                          ctypes.c_uint64,
                                          ctypes.POINTER(_NativeSummary18)]
        lib.irv18_get_summary.restype = ctypes.c_int
        lib.irv18_readback.argtypes = [ctypes.c_void_p, ctypes.c_uint32,
                                       ctypes.c_uint64,
                                       ctypes.POINTER(ctypes.c_float),
                                       ctypes.POINTER(ctypes.c_uint32),
                                       ctypes.POINTER(ctypes.c_uint32)]
        lib.irv18_readback.restype = ctypes.c_int
        lib.irv18_release.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64]
        lib.irv18_release.restype = ctypes.c_int
        lib.irv18_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NativeStats18)]
        lib.irv18_get_stats.restype = ctypes.c_int

    def _check18(self, rc, prefix):
        if int(rc) == 0:
            return
        if int(rc) == -2:
            raise FramePoolFull(self._error(prefix))
        raise RuntimeError(self._error(prefix))

    def _unsafe_scene_dirty(self):
        return bool(
            getattr(self, "_structural_dirty", False)
            or getattr(self, "_geometry_dirty", ())
            or getattr(self, "_transform_dirty", ())
        )

    def sync(self):
        # P18 optimizes the unchanged-scene steady state. Until AS retirement is
        # timeline-ordered, conservatively complete queued frame work before a
        # scene mutation can rebuild/refit/update shared acceleration structures.
        if getattr(self, "_p18_bound", False) and self._unsafe_scene_dirty():
            ready = ctypes.c_uint32(0)
            self._check18(
                self._lib.irv18_wait_latest(
                    self._handle, ctypes.c_uint64((1 << 64) - 1), ctypes.byref(ready)),
                "irv18_wait_latest failed")
            if not ready.value:
                raise RuntimeError("P18 scene drain unexpectedly timed out")
        return super().sync()

    def submit_lidar_frame(self, origin, azimuth_samples=512,
                           vertical_angles=(-12.0, -8.0, -4.0, 0.0, 4.0, 8.0, 12.0, 16.0),
                           max_distance=30.0, yaw_offset_deg=0.0,
                           tmin=0.001, sync_scene=True):
        if sync_scene:
            self.sync()
        origin = tuple(float(v) for v in origin)
        vertical_deg = tuple(float(v) for v in vertical_angles)
        if len(origin) != 3 or not all(math.isfinite(v) for v in origin):
            raise ValueError("origin must be finite 3-vector")
        if int(azimuth_samples) <= 0 or not vertical_deg:
            raise ValueError("invalid LiDAR pattern")
        vertical_rad = tuple(math.radians(v) for v in vertical_deg)
        o = (ctypes.c_float * 3)(*origin)
        va = (ctypes.c_float * len(vertical_rad))(*vertical_rad)
        native = _NativeFrame18()
        rc = self._lib.irv18_submit_lidar(
            self._handle, o, int(azimuth_samples), va, len(vertical_rad),
            ctypes.c_float(math.radians(float(yaw_offset_deg))),
            ctypes.c_float(float(max_distance)), ctypes.c_float(float(tmin)),
            ctypes.byref(native))
        self._check18(rc, "irv18_submit_lidar failed")
        frame = GpuLidarFrame(self, native, origin, azimuth_samples, vertical_deg)
        self._frames[frame.sequence] = frame
        return frame

    def _frame_poll(self, frame):
        ready = ctypes.c_uint32(0)
        self._check18(self._lib.irv18_poll(
            self._handle, frame.slot, frame.sequence, ctypes.byref(ready)),
            "irv18_poll failed")
        return bool(ready.value)

    def _frame_wait(self, frame, timeout_ns):
        ready = ctypes.c_uint32(0)
        self._check18(self._lib.irv18_wait(
            self._handle, frame.slot, frame.sequence, ctypes.c_uint64(timeout_ns),
            ctypes.byref(ready)), "irv18_wait failed")
        return bool(ready.value)

    def _frame_summary(self, frame):
        native = _NativeSummary18()
        self._check18(self._lib.irv18_get_summary(
            self._handle, frame.slot, frame.sequence, ctypes.byref(native)),
            "irv18_get_summary failed")
        min_distance = _float_from_bits(native.min_t_bits)
        return {
            "hit_count": int(native.hit_count),
            "min_distance": float(min_distance),
            "checksum": int(native.checksum),
            "ray_count": int(native.ray_count),
            "full_result_readback": False,
        }

    def _frame_readback(self, frame):
        n = frame.ray_count
        distances = (ctypes.c_float * n)()
        hits = (ctypes.c_uint32 * n)()
        ids = (ctypes.c_uint32 * n)()
        self._check18(self._lib.irv18_readback(
            self._handle, frame.slot, frame.sequence, distances, hits, ids),
            "irv18_readback failed")
        out = []
        for i in range(n):
            item = {
                "hit": bool(hits[i]),
                "distance": float(distances[i]),
                "backend": "vulkan-ray-query-p18-async",
            }
            if hits[i]:
                item.update(self.identity_for_id(ids[i]))
            out.append(item)
        return {
            "origin": frame.origin,
            "azimuth_samples": frame.azimuth_samples,
            "vertical_angles": frame.vertical_angles,
            "ray_count": n,
            "hits": out,
            "full_result_readback": True,
            "frame": frame.metadata(),
        }

    def _frame_release(self, frame):
        self._check18(self._lib.irv18_release(
            self._handle, frame.slot, frame.sequence), "irv18_release failed")

    def stats18(self):
        native = _NativeStats18()
        self._check18(self._lib.irv18_get_stats(self._handle, ctypes.byref(native)),
                      "irv18_get_stats failed")
        return {name: int(getattr(native, name)) for name, _ in _NativeStats18._fields_}

    def close(self):
        if getattr(self, "_handle", None) and getattr(self, "_p18_bound", False):
            ready = ctypes.c_uint32(0)
            try:
                self._lib.irv18_wait_latest(
                    self._handle, ctypes.c_uint64((1 << 64) - 1), ctypes.byref(ready))
            except Exception:
                pass
        self._frames.clear()
        super().close()
