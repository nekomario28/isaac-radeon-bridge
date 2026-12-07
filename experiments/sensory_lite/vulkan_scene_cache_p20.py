#!/usr/bin/env python3
"""P20 Vulkan external-memory / external-semaphore point-cloud interop.

The producer is the merged P19 point-cloud path.  P20 makes the P19 point/meta
allocations and completion timeline exportable in the P20 native build, then
imports those handles into a distinct Vulkan logical device.  Point payload
bytes never transit host memory in the interop path.
"""
from __future__ import annotations

import ctypes
import os
import struct
import uuid
from pathlib import Path

from experiments.sensory_lite.vulkan_scene_cache_p18 import VulkanSceneBackendP18
from experiments.sensory_lite.vulkan_scene_cache_p19 import VulkanSceneBackendP19


class _NativeCaps20(ctypes.Structure):
    _fields_ = [
        ("opaque_memory_exportable", ctypes.c_uint32),
        ("opaque_memory_importable", ctypes.c_uint32),
        ("opaque_semaphore_exportable", ctypes.c_uint32),
        ("opaque_semaphore_importable", ctypes.c_uint32),
        ("dma_buf_extension", ctypes.c_uint32),
        ("dma_buf_exportable", ctypes.c_uint32),
        ("dma_buf_importable", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class _NativeExport20(ctypes.Structure):
    _fields_ = [
        ("point_fd", ctypes.c_int32),
        ("meta_fd", ctypes.c_int32),
        ("semaphore_fd", ctypes.c_int32),
        ("slot", ctypes.c_uint32),
        ("sequence", ctypes.c_uint64),
        ("ready_timeline_value", ctypes.c_uint64),
        ("point_buffer_bytes", ctypes.c_uint64),
        ("point_allocation_bytes", ctypes.c_uint64),
        ("point_memory_type_index", ctypes.c_uint32),
        ("point_stride", ctypes.c_uint32),
        ("meta_buffer_bytes", ctypes.c_uint64),
        ("meta_allocation_bytes", ctypes.c_uint64),
        ("meta_memory_type_index", ctypes.c_uint32),
        ("ray_count", ctypes.c_uint32),
    ]


class _NativeSummary20(ctypes.Structure):
    _fields_ = [
        ("count", ctypes.c_uint32),
        ("min_range_bits", ctypes.c_uint32),
        ("checksum", ctypes.c_uint32),
        ("source_ray_count", ctypes.c_uint32),
    ]


def _float_from_bits(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", int(bits) & 0xFFFFFFFF))[0]


class VulkanPointCloudExport:
    """Owned POSIX-FD descriptor for one still-loaned P19 point frame.

    P20 intentionally permits only one live external export per backend.  An
    export keeps a strong reference to the P19 source frame.  Closing an export
    that has not been explicitly consumed performs the same conservative local
    imported-GPU consume first so queue-family ownership is returned before the
    FDs are closed.  P21 replaces this conservative drain with asynchronous
    multi-loan timeline retirement.
    """

    def __init__(self, backend: "VulkanSceneBackendP20", frame, native):
        self._backend = backend
        self._frame = frame
        self._native = native
        self.token = uuid.uuid4().hex
        self._closed = False
        self._consumed = False

    def _live(self):
        if self._closed or self._backend is None:
            raise RuntimeError("P20 export descriptor is closed")
        return self._backend

    @property
    def point_fd(self):
        self._live()
        return int(self._native.point_fd)

    @property
    def meta_fd(self):
        self._live()
        return int(self._native.meta_fd)

    @property
    def semaphore_fd(self):
        self._live()
        return int(self._native.semaphore_fd)

    def consume(self):
        if self._consumed:
            raise RuntimeError("P20 export descriptor already consumed")
        result = self._live()._consume_export(self)
        self._consumed = True
        return result

    def metadata(self, include_fd_numbers=False):
        self._live()
        out = {
            "backend": "vulkan-radeon",
            "token": self.token,
            "handle_type": "OPAQUE_FD",
            "slot": int(self._native.slot),
            "sequence": int(self._native.sequence),
            "ready_timeline_value": int(self._native.ready_timeline_value),
            "point_buffer_bytes": int(self._native.point_buffer_bytes),
            "point_allocation_bytes": int(self._native.point_allocation_bytes),
            "point_memory_type_index": int(self._native.point_memory_type_index),
            "point_stride": int(self._native.point_stride),
            "meta_buffer_bytes": int(self._native.meta_buffer_bytes),
            "meta_allocation_bytes": int(self._native.meta_allocation_bytes),
            "meta_memory_type_index": int(self._native.meta_memory_type_index),
            "ray_count": int(self._native.ray_count),
            "fd_transport": "SCM_RIGHTS-side-channel",
            "payload_host_copy": False,
            "consumed": self._consumed,
        }
        if include_fd_numbers:
            out.update(point_fd=self.point_fd, meta_fd=self.meta_fd,
                       semaphore_fd=self.semaphore_fd)
        return out

    def rosidl_descriptor(self):
        """Serializable descriptor body; raw FD integers are deliberately absent."""
        meta = self.metadata(include_fd_numbers=False)
        return {
            "backend": meta["backend"],
            "token": meta["token"],
            "bytes": meta["point_buffer_bytes"],
            "point_stride": meta["point_stride"],
            "ray_count": meta["ray_count"],
            "slot": meta["slot"],
            "generation": meta["sequence"],
            "timeline_value": meta["ready_timeline_value"],
            "handle_transport": "unix-scm-rights",
        }

    def close(self):
        if self._closed:
            return
        backend = self._live()
        if not self._consumed:
            # P20 is intentionally conservative: do not close an externally
            # owned allocation until the imported consumer has released queue
            # family ownership back to the producer. P21 makes this deferred.
            backend._consume_export(self)
            self._consumed = True
        backend._check20(backend._lib.irv20_close_export(ctypes.byref(self._native)),
                         "irv20_close_export failed")
        self._closed = True
        backend._exports.pop(self.token, None)
        self._backend = None
        self._frame = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def __del__(self):
        try:
            if not self._closed and self._backend is not None:
                self.close()
        except Exception:
            pass


class VulkanSceneBackendP20(VulkanSceneBackendP19):
    def __init__(self, stage, exclude_prefixes=(), library_path=None,
                 spirv_path=None, summary_spirv_path=None, point_spirv_path=None,
                 importer_spirv_path=None, observe=True, slot_count=3, max_rays=4096):
        root = Path(__file__).resolve().parents[2]
        library_path = Path(library_path or os.environ.get(
            "ISAAC_RADEON_VULKAN_RAY_LIB", root / "build/p20/libisaac_radeon_vulkan_ray.so"))
        spirv_path = Path(spirv_path or os.environ.get(
            "ISAAC_RADEON_VULKAN_RAY_SPV", root / "build/p20/shaders/ray-query.comp.spv"))
        summary_spirv_path = Path(summary_spirv_path or os.environ.get(
            "ISAAC_RADEON_P18_SUMMARY_SPV", root / "build/p20/shaders/lidar-summary.comp.spv"))
        point_spirv_path = Path(point_spirv_path or os.environ.get(
            "ISAAC_RADEON_P19_POINT_SPV", root / "build/p20/shaders/lidar-pointcloud.comp.spv"))
        importer_spirv_path = Path(importer_spirv_path or os.environ.get(
            "ISAAC_RADEON_P20_IMPORTER_SPV",
            root / "build/p20/shaders/imported-point-summary.comp.spv"))

        self.point_spirv_path = point_spirv_path
        self.importer_spirv_path = importer_spirv_path
        self._point_frames = {}
        self._exports = {}
        self._p19_initialized = False
        self._p20_initialized = False

        # Bypass P19.__init__: its ordinary irv19_init creates non-exportable
        # buffers. P20 calls the same P19 initializer through irv20_init while
        # the native export-allocation scope is active.
        VulkanSceneBackendP18.__init__(
            self, stage, exclude_prefixes=exclude_prefixes,
            library_path=library_path, spirv_path=spirv_path,
            summary_spirv_path=summary_spirv_path, observe=observe,
            slot_count=slot_count, max_rays=max_rays)
        try:
            self._bind_p19()
            self._bind_p20()
            self._check20(self._lib.irv20_init(
                self._handle, str(point_spirv_path).encode()), "irv20_init failed")
            self._p19_initialized = True
            self._p20_initialized = True
        except Exception:
            VulkanSceneBackendP18.close(self)
            raise

    def _bind_p20(self):
        lib = self._lib
        lib.irv20_init.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.irv20_init.restype = ctypes.c_int
        lib.irv20_cleanup.argtypes = [ctypes.c_void_p]
        lib.irv20_cleanup.restype = ctypes.c_int
        lib.irv20_get_caps.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NativeCaps20)]
        lib.irv20_get_caps.restype = ctypes.c_int
        lib.irv20_export_frame.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64,
            ctypes.POINTER(_NativeExport20)]
        lib.irv20_export_frame.restype = ctypes.c_int
        lib.irv20_consume_exported.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(_NativeExport20), ctypes.c_char_p,
            ctypes.POINTER(_NativeSummary20)]
        lib.irv20_consume_exported.restype = ctypes.c_int
        lib.irv20_close_export.argtypes = [ctypes.POINTER(_NativeExport20)]
        lib.irv20_close_export.restype = ctypes.c_int

    def _check20(self, rc, prefix):
        if int(rc) != 0:
            raise RuntimeError(self._error(prefix))

    def interop_caps(self):
        native = _NativeCaps20()
        self._check20(self._lib.irv20_get_caps(self._handle, ctypes.byref(native)),
                      "irv20_get_caps failed")
        return {name: bool(getattr(native, name))
                for name, _ in _NativeCaps20._fields_ if name != "reserved"}

    def export_pointcloud_frame(self, frame):
        if self._exports:
            raise RuntimeError(
                "P20 allows one live external point-cloud export at a time; "
                "consume/close it before exporting another")
        # A released GpuPointCloudFrame deliberately clears its backend pointer,
        # so check release state before backend identity to preserve the public
        # stale/lifetime error contract.
        if getattr(frame, "_released", True):
            raise RuntimeError("cannot export released P19 point frame")
        if getattr(frame, "_backend", None) is not self:
            raise ValueError("P20 can only export a live point frame from this backend")
        native = _NativeExport20()
        native.point_fd = native.meta_fd = native.semaphore_fd = -1
        self._check20(self._lib.irv20_export_frame(
            self._handle, frame.slot, frame.sequence, ctypes.byref(native)),
            "irv20_export_frame failed")
        exported = VulkanPointCloudExport(self, frame, native)
        self._exports[exported.token] = exported
        return exported

    def _consume_export(self, exported):
        if exported._frame is None or getattr(exported._frame, "_released", True):
            raise RuntimeError("P20 source frame was released before interop consume")
        native = _NativeSummary20()
        self._check20(self._lib.irv20_consume_exported(
            self._handle, ctypes.byref(exported._native),
            str(self.importer_spirv_path).encode(), ctypes.byref(native)),
            "irv20_consume_exported failed")
        return {
            "count": int(native.count),
            "min_range": _float_from_bits(native.min_range_bits),
            "min_range_bits": int(native.min_range_bits),
            "checksum": int(native.checksum),
            "source_ray_count": int(native.source_ray_count),
            "payload_host_copy": False,
            "consumer_device": "distinct-vulkan-logical-device",
            "sync": "imported-opaque-fd-timeline-semaphore",
        }

    def close(self):
        if getattr(self, "_handle", None) and getattr(self, "_p20_initialized", False):
            for exported in list(self._exports.values()):
                try:
                    exported.close()
                except Exception:
                    pass
            self._exports.clear()
            for frame in list(self._point_frames.values()):
                try:
                    if not frame.ready():
                        frame.wait()
                    frame.release()
                except Exception:
                    pass
            self._point_frames.clear()
            try:
                self._lib.irv20_cleanup(self._handle)
            finally:
                self._p20_initialized = False
                self._p19_initialized = False
        VulkanSceneBackendP18.close(self)
