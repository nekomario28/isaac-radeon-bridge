#!/usr/bin/env python3
"""P21 timeline-driven external-loan and acceleration-structure retirement.

P21 keeps the P18/P19 producer and P20 OPAQUE_FD transport, but replaces the
single-live-export / mutation-drain lifetime policy with a bounded retirement
ledger keyed by Vulkan timeline values.
"""
from __future__ import annotations

import ctypes
import math
import os
import struct
import uuid
from pathlib import Path

from experiments.sensory_lite.vulkan_scene_cache_p17 import (
    _geometry_source,
    _supported_geometry,
)
from experiments.sensory_lite.vulkan_scene_cache_p18 import VulkanSceneBackendP18
from experiments.sensory_lite.vulkan_scene_cache_p19 import VulkanSceneBackendP19
from experiments.sensory_lite.vulkan_scene_cache_p20 import (
    VulkanSceneBackendP20,
    _NativeCaps20,
)


class _NativeExport21(ctypes.Structure):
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
        ("generation", ctypes.c_uint64),
        ("completion_timeline_value", ctypes.c_uint64),
    ]


class _NativeSummary21(ctypes.Structure):
    _fields_ = [
        ("count", ctypes.c_uint32),
        ("min_range_bits", ctypes.c_uint32),
        ("checksum", ctypes.c_uint32),
        ("source_ray_count", ctypes.c_uint32),
        ("retire_value", ctypes.c_uint64),
    ]


class _NativeStats21(ctypes.Structure):
    _fields_ = [
        ("slot_count", ctypes.c_uint32),
        ("active_external_loans", ctypes.c_uint32),
        ("pending_retire_count", ctypes.c_uint32),
        ("max_retire_records", ctypes.c_uint32),
        ("pending_retire_bytes", ctypes.c_uint64),
        ("max_retire_bytes", ctypes.c_uint64),
        ("peak_retire_count", ctypes.c_uint64),
        ("peak_retire_bytes", ctypes.c_uint64),
        ("next_retire_value", ctypes.c_uint64),
        ("completed_retire_value", ctypes.c_uint64),
        ("oldest_retire_lag", ctypes.c_uint64),
        ("exports", ctypes.c_uint64),
        ("consumes", ctypes.c_uint64),
        ("cancellations", ctypes.c_uint64),
        ("reacquire_submissions", ctypes.c_uint64),
        ("reclaimed_records", ctypes.c_uint64),
        ("reclaimed_bytes", ctypes.c_uint64),
        ("backpressure_events", ctypes.c_uint64),
        ("forced_drain_count", ctypes.c_uint64),
        ("blas_replacement_retires", ctypes.c_uint64),
        ("tlas_replacement_retires", ctypes.c_uint64),
        ("device_wait_idle_calls", ctypes.c_uint64),
    ]


def _float_from_bits(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", int(bits) & 0xFFFFFFFF))[0]


class VulkanPointCloudLease21:
    """One external P19 slot generation retained until producer reacquire retires."""

    def __init__(self, backend: "VulkanSceneBackendP21", frame, native):
        self._backend = backend
        self._frame = frame
        self._native = native
        self.token = uuid.uuid4().hex
        self._consumed = False
        self._descriptor_closed = False
        self._retired = False
        self.retire_value = 0

    def _live(self):
        if self._retired or self._backend is None:
            raise RuntimeError("P21 lease has retired")
        return self._backend

    @property
    def slot(self):
        return int(self._native.slot)

    @property
    def sequence(self):
        return int(self._native.sequence)

    @property
    def generation(self):
        return int(self._native.generation)

    @property
    def point_fd(self):
        if self._descriptor_closed:
            raise RuntimeError("P21 descriptor is closed")
        self._live()
        return int(self._native.point_fd)

    @property
    def meta_fd(self):
        if self._descriptor_closed:
            raise RuntimeError("P21 descriptor is closed")
        self._live()
        return int(self._native.meta_fd)

    @property
    def semaphore_fd(self):
        if self._descriptor_closed:
            raise RuntimeError("P21 descriptor is closed")
        self._live()
        return int(self._native.semaphore_fd)

    def consume(self):
        if self._consumed:
            raise RuntimeError("P21 lease already consumed")
        if self._descriptor_closed:
            raise RuntimeError("P21 descriptor is closed")
        result = self._live()._consume_lease(self)
        self._consumed = True
        self.retire_value = int(result["retire_value"])
        # The local importer has already duplicated/imported the handles. Keep
        # lifetime proof in the timeline ledger, not in sender-side FD numbers.
        self.close()
        return result

    def close(self):
        if self._descriptor_closed:
            return self.retire_value
        retire = self._live()._close_lease(self)
        self.retire_value = int(retire)
        self._descriptor_closed = True
        return self.retire_value

    cancel = close

    def retired(self):
        if self._retired:
            return True
        self._live().collect_retired()
        return self._retired

    def metadata(self, include_fd_numbers=False):
        self._live()
        out = {
            "backend": "vulkan-radeon-p21",
            "token": self.token,
            "handle_type": "OPAQUE_FD",
            "slot": self.slot,
            "sequence": self.sequence,
            "generation": self.generation,
            "ready_timeline_value": int(self._native.ready_timeline_value),
            "completion_timeline_value": int(self._native.completion_timeline_value),
            "retire_value": int(self.retire_value),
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
            "descriptor_closed": self._descriptor_closed,
            "retired": self._retired,
        }
        if include_fd_numbers and not self._descriptor_closed:
            out.update(point_fd=self.point_fd, meta_fd=self.meta_fd,
                       semaphore_fd=self.semaphore_fd)
        return out

    def rosidl_descriptor(self):
        meta = self.metadata(include_fd_numbers=False)
        return {
            "backend": meta["backend"],
            "token": meta["token"],
            "bytes": meta["point_buffer_bytes"],
            "point_stride": meta["point_stride"],
            "ray_count": meta["ray_count"],
            "slot": meta["slot"],
            "generation": meta["generation"],
            "ready_timeline_value": meta["ready_timeline_value"],
            "completion_timeline_value": meta["completion_timeline_value"],
            "handle_transport": "unix-scm-rights",
        }

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def __del__(self):
        try:
            if not self._retired and self._backend is not None and not self._descriptor_closed:
                self.close()
        except Exception:
            pass


class VulkanSceneBackendP21(VulkanSceneBackendP20):
    def __init__(self, stage, exclude_prefixes=(), library_path=None,
                 spirv_path=None, summary_spirv_path=None, point_spirv_path=None,
                 importer_spirv_path=None, observe=True, slot_count=3, max_rays=4096):
        root = Path(__file__).resolve().parents[2]
        library_path = Path(library_path or os.environ.get(
            "ISAAC_RADEON_VULKAN_RAY_LIB", root / "build/p21/libisaac_radeon_vulkan_ray.so"))
        spirv_path = Path(spirv_path or os.environ.get(
            "ISAAC_RADEON_VULKAN_RAY_SPV", root / "build/p21/shaders/ray-query.comp.spv"))
        summary_spirv_path = Path(summary_spirv_path or os.environ.get(
            "ISAAC_RADEON_P18_SUMMARY_SPV", root / "build/p21/shaders/lidar-summary.comp.spv"))
        point_spirv_path = Path(point_spirv_path or os.environ.get(
            "ISAAC_RADEON_P19_POINT_SPV", root / "build/p21/shaders/lidar-pointcloud.comp.spv"))
        importer_spirv_path = Path(importer_spirv_path or os.environ.get(
            "ISAAC_RADEON_P20_IMPORTER_SPV",
            root / "build/p21/shaders/imported-point-summary.comp.spv"))

        self.point_spirv_path = point_spirv_path
        self.importer_spirv_path = importer_spirv_path
        self._point_frames = {}
        self._leases = {}
        self._p19_initialized = False
        self._p20_initialized = False
        self._p21_initialized = False

        # As in P20, initialize P18 directly so P19 point/meta allocations are
        # created only after the P21 native export-allocation scope is active.
        VulkanSceneBackendP18.__init__(
            self, stage, exclude_prefixes=exclude_prefixes,
            library_path=library_path, spirv_path=spirv_path,
            summary_spirv_path=summary_spirv_path, observe=observe,
            slot_count=slot_count, max_rays=max_rays)
        try:
            self._bind_p19()
            self._bind_p21()
            self._check21(self._lib.irv21_init(
                self._handle, str(point_spirv_path).encode()), "irv21_init failed")
            self._p19_initialized = True
            self._p21_initialized = True
        except Exception:
            VulkanSceneBackendP18.close(self)
            raise

    def _bind_p21(self):
        lib = self._lib
        lib.irv21_init.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.irv21_init.restype = ctypes.c_int
        lib.irv21_cleanup.argtypes = [ctypes.c_void_p]
        lib.irv21_cleanup.restype = ctypes.c_int
        lib.irv21_get_caps.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NativeCaps20)]
        lib.irv21_get_caps.restype = ctypes.c_int
        lib.irv21_export_frame.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64,
            ctypes.POINTER(_NativeExport21)]
        lib.irv21_export_frame.restype = ctypes.c_int
        lib.irv21_consume_exported.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(_NativeExport21), ctypes.c_char_p,
            ctypes.POINTER(_NativeSummary21)]
        lib.irv21_consume_exported.restype = ctypes.c_int
        lib.irv21_close_export.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(_NativeExport21), ctypes.POINTER(ctypes.c_uint64)]
        lib.irv21_close_export.restype = ctypes.c_int
        lib.irv21_collect.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        lib.irv21_collect.restype = ctypes.c_int
        lib.irv21_poll_lease.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint32)]
        lib.irv21_poll_lease.restype = ctypes.c_int
        lib.irv21_forget_lease.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64]
        lib.irv21_forget_lease.restype = ctypes.c_int
        lib.irv21_wait_all.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint32)]
        lib.irv21_wait_all.restype = ctypes.c_int
        lib.irv21_set_geometry.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float), ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32]
        lib.irv21_set_geometry.restype = ctypes.c_int
        lib.irv21_remove_geometry.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.irv21_remove_geometry.restype = ctypes.c_int
        lib.irv21_commit.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        lib.irv21_commit.restype = ctypes.c_int
        lib.irv21_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NativeStats21)]
        lib.irv21_get_stats.restype = ctypes.c_int

    def _check21(self, rc, prefix):
        if int(rc) != 0:
            raise RuntimeError(self._error(prefix))

    def interop_caps(self):
        native = _NativeCaps20()
        self._check21(self._lib.irv21_get_caps(self._handle, ctypes.byref(native)),
                      "irv21_get_caps failed")
        return {name: bool(getattr(native, name))
                for name, _ in _NativeCaps20._fields_ if name != "reserved"}

    def stats21(self):
        native = _NativeStats21()
        self._check21(self._lib.irv21_get_stats(self._handle, ctypes.byref(native)),
                      "irv21_get_stats failed")
        return {name: int(getattr(native, name)) for name, _ in _NativeStats21._fields_}

    def collect_retired(self):
        if not getattr(self, "_p21_initialized", False):
            return 0
        reclaimed = ctypes.c_uint32(0)
        self._check21(self._lib.irv21_collect(
            self._handle, ctypes.byref(reclaimed)), "irv21_collect failed")
        released = 0
        for token, lease in list(self._leases.items()):
            flag = ctypes.c_uint32(0)
            self._check21(self._lib.irv21_poll_lease(
                self._handle, lease.slot, lease.sequence, lease.generation,
                ctypes.byref(flag)), "irv21_poll_lease failed")
            if not flag.value:
                continue
            frame = lease._frame
            if frame is not None and not getattr(frame, "_released", True):
                frame.release()
            self._check21(self._lib.irv21_forget_lease(
                self._handle, lease.slot, lease.sequence, lease.generation),
                "irv21_forget_lease failed")
            lease._retired = True
            lease._frame = None
            lease._backend = None
            self._leases.pop(token, None)
            released += 1
        return int(reclaimed.value) + released

    def submit_pointcloud_frame(self, *args, **kwargs):
        return VulkanSceneBackendP19.submit_pointcloud_frame(self, *args, **kwargs)

    def export_pointcloud_frame(self, frame):
        self.collect_retired()
        if getattr(frame, "_released", True):
            raise RuntimeError("cannot export released P19 point frame")
        if getattr(frame, "_backend", None) is not self:
            raise ValueError("P21 can only export a live point frame from this backend")
        native = _NativeExport21()
        native.point_fd = native.meta_fd = native.semaphore_fd = -1
        self._check21(self._lib.irv21_export_frame(
            self._handle, frame.slot, frame.sequence, ctypes.byref(native)),
            "irv21_export_frame failed")
        lease = VulkanPointCloudLease21(self, frame, native)
        self._leases[lease.token] = lease
        return lease

    def _consume_lease(self, lease):
        if lease._frame is None or getattr(lease._frame, "_released", True):
            raise RuntimeError("P21 source frame was released before interop consume")
        native = _NativeSummary21()
        self._check21(self._lib.irv21_consume_exported(
            self._handle, ctypes.byref(lease._native),
            str(self.importer_spirv_path).encode(), ctypes.byref(native)),
            "irv21_consume_exported failed")
        return {
            "count": int(native.count),
            "min_range": _float_from_bits(native.min_range_bits),
            "min_range_bits": int(native.min_range_bits),
            "checksum": int(native.checksum),
            "source_ray_count": int(native.source_ray_count),
            "retire_value": int(native.retire_value),
            "payload_host_copy": False,
            "consumer_device": "distinct-vulkan-logical-device",
            "sync": "per-slot-opaque-fd-timeline-to-global-retire-timeline",
        }

    def _close_lease(self, lease):
        retire = ctypes.c_uint64(0)
        self._check21(self._lib.irv21_close_export(
            self._handle, ctypes.byref(lease._native), ctypes.byref(retire)),
            "irv21_close_export failed")
        return int(retire.value)

    def _upload_geometry(self, geometry_id, source_prim):
        if not getattr(self, "_p21_initialized", False):
            return super()._upload_geometry(geometry_id, source_prim)
        geometry = _supported_geometry(source_prim)
        if geometry is None:
            raise RuntimeError("P21 geometry source became unsupported")
        vertices, indices = geometry
        vf = (ctypes.c_float * len(vertices))(*vertices)
        ii = (ctypes.c_uint32 * len(indices))(*indices)
        self._check21(self._lib.irv21_set_geometry(
            self._handle, geometry_id, vf, len(vertices) // 3, ii, len(indices)),
            "irv21_set_geometry failed")

    def _remove_path(self, path):
        if not getattr(self, "_p21_initialized", False):
            return super()._remove_path(path)
        record = self._records.pop(path, None)
        if record is None:
            return False
        self._id_to_path.pop(record.object_id, None)
        self._object_tokens.pop(record.object_id, None)
        self._check(self._lib.irv17_remove_instance(self._handle, record.object_id),
                    "irv17_remove_instance failed")
        gid = record.geometry_id
        self._geometry_refs[gid] -= 1
        if self._geometry_refs[gid] == 0:
            self._check21(self._lib.irv21_remove_geometry(self._handle, gid),
                          "irv21_remove_geometry failed")
            token = self._geometry_id_to_token.pop(gid, None)
            if token is not None:
                self._geometry_token_to_id.pop(token, None)
            self._geometry_refs.pop(gid, None)
            self._geometry_dirty.discard(gid)
        return True

    def sync(self):
        # During P18 construction the P21 ABI does not exist yet; preserve the
        # proven initialization path. Once initialized, intentionally bypass
        # VulkanSceneBackendP18.sync() so scene mutation no longer waits latest.
        if not getattr(self, "_p21_initialized", False):
            return VulkanSceneBackendP18.sync(self)

        self.collect_retired()
        before = self.stats()
        added = removed = geometry_updates = transform_updates = metadata_updates = 0

        if self._structural_dirty:
            current = {path: (prim, collider) for path, prim, collider in self._occurrences()}
            known = set(self._records)
            for path in sorted(known - set(current)):
                removed += int(self._remove_path(path))
            for path in sorted(known & set(current)):
                prim, collider = current[path]
                source, token = _geometry_source(prim)
                if self._records[path].geometry_token != token:
                    removed += int(self._remove_path(path))
                    self._add_occurrence(path, prim, collider)
                    added += 1
            for path in sorted(set(current) - set(self._records)):
                prim, collider = current[path]
                self._add_occurrence(path, prim, collider)
                added += 1
            self._structural_dirty = False

        for gid in sorted(self._geometry_dirty):
            source = self._source_prim_for_geometry(gid)
            if source is not None and gid in self._geometry_refs:
                self._upload_geometry(gid, source)
                geometry_updates += 1
        for path in sorted(self._transform_dirty):
            record = self._records.get(path)
            prim = self.stage.GetPrimAtPath(path)
            if record is not None and prim and prim.IsActive():
                transform_updates += int(self._upload_instance(prim, record))
        for path in sorted(self._metadata_dirty):
            record = self._records.get(path)
            prim = self.stage.GetPrimAtPath(path)
            if record is not None and prim and prim.IsActive():
                self._record_metadata(prim, record)
                metadata_updates += 1

        self._geometry_dirty.clear()
        self._transform_dirty.clear()
        self._metadata_dirty.clear()
        if self._filter_dirty:
            self._filters.rebuild()
            self._filter_dirty = False

        mode = ctypes.c_uint32(0)
        dirty_native = added or removed or geometry_updates or transform_updates
        if dirty_native or not self._records or before["instance_count"] == 0:
            self._check21(self._lib.irv21_commit(self._handle, ctypes.byref(mode)),
                          "irv21_commit failed")
        after = self.stats()
        self._sync_epoch += 1
        self._last_sync = {
            "epoch": self._sync_epoch,
            "added": added,
            "removed": removed,
            "geometry_updates": geometry_updates,
            "transform_updates": transform_updates,
            "metadata_updates": metadata_updates,
            "commit_mode": {0: "NOOP", 1: "BUILD", 2: "UPDATE"}.get(
                int(mode.value), "UNKNOWN"),
            "blas_build_delta": after["blas_builds"] - before["blas_builds"],
            "blas_refit_delta": after["blas_refits"] - before["blas_refits"],
            "tlas_build_delta": after["tlas_builds"] - before["tlas_builds"],
            "tlas_update_delta": after["tlas_updates"] - before["tlas_updates"],
            "unique_geometry_count": after["unique_geometry_count"],
            "instance_count": after["instance_count"],
            "allocated_bytes": after["allocated_bytes"],
        }
        self.collect_retired()
        return dict(self._last_sync)

    def close(self):
        if getattr(self, "_handle", None) and getattr(self, "_p21_initialized", False):
            for lease in list(self._leases.values()):
                try:
                    if not lease._descriptor_closed:
                        lease.close()
                except Exception:
                    pass
            ready = ctypes.c_uint32(0)
            try:
                self._check21(self._lib.irv21_wait_all(
                    self._handle, ctypes.c_uint64((1 << 64) - 1), ctypes.byref(ready)),
                    "irv21_wait_all failed")
                if ready.value:
                    self.collect_retired()
            except Exception:
                pass
            for frame in list(self._point_frames.values()):
                try:
                    if not frame.ready():
                        frame.wait()
                    frame.release()
                except Exception:
                    pass
            self._point_frames.clear()
            try:
                self._lib.irv21_cleanup(self._handle)
            finally:
                self._p21_initialized = False
                self._p19_initialized = False
        self._leases.clear()
        VulkanSceneBackendP18.close(self)
