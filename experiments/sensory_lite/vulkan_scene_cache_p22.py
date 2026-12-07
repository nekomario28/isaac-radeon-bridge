#!/usr/bin/env python3
"""P22 Phase 2 transport overlay on the canonical P21 lifetime authority."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

from experiments.sensory_lite.vulkan_scene_cache_p21_final import VulkanSceneBackendP21
from experiments.sensory_lite.vulkan_scene_cache_p21 import _NativeExport21, _float_from_bits


class _NativeParity22(ctypes.Structure):
    _fields_ = [
        ("count", ctypes.c_uint32),
        ("min_range_bits", ctypes.c_uint32),
        ("checksum", ctypes.c_uint32),
        ("source_ray_count", ctypes.c_uint32),
        ("retire_value", ctypes.c_uint64),
        ("point_bytes_compared", ctypes.c_uint64),
        ("meta_bytes_compared", ctypes.c_uint64),
        ("consumer_evidence_readback_bytes", ctypes.c_uint64),
        ("point_exact", ctypes.c_uint32),
        ("meta_exact", ctypes.c_uint32),
        ("same_allocation_dual_export", ctypes.c_uint32),
        ("dma_summary_ok", ctypes.c_uint32),
    ]


class VulkanSceneBackendP22(VulkanSceneBackendP21):
    """P21 backend with same-allocation OPAQUE_FD/DMA_BUF parity consumption."""

    def __init__(self, stage, exclude_prefixes=(), library_path=None,
                 spirv_path=None, summary_spirv_path=None, point_spirv_path=None,
                 importer_spirv_path=None, observe=True, slot_count=3, max_rays=4096):
        root = Path(__file__).resolve().parents[2]
        library_path = Path(library_path or os.environ.get(
            "ISAAC_RADEON_VULKAN_RAY_LIB",
            root / "build/p22-phase2/libisaac_radeon_vulkan_ray.so"))
        super().__init__(
            stage, exclude_prefixes=exclude_prefixes, library_path=library_path,
            spirv_path=spirv_path, summary_spirv_path=summary_spirv_path,
            point_spirv_path=point_spirv_path, importer_spirv_path=importer_spirv_path,
            observe=observe, slot_count=slot_count, max_rays=max_rays)

    def _bind_p21(self):
        super()._bind_p21()
        self._lib.irv22_consume_compare_same_allocation.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_NativeExport21),
            ctypes.c_char_p,
            ctypes.POINTER(_NativeParity22),
        ]
        self._lib.irv22_consume_compare_same_allocation.restype = ctypes.c_int

    def _consume_lease(self, lease):
        if lease._frame is None or getattr(lease._frame, "_released", True):
            raise RuntimeError("P22 source frame was released before transport comparison")
        native = _NativeParity22()
        self._check21(self._lib.irv22_consume_compare_same_allocation(
            self._handle, ctypes.byref(lease._native),
            str(self.importer_spirv_path).encode(), ctypes.byref(native)),
            "irv22_consume_compare_same_allocation failed")
        if not (native.point_exact and native.meta_exact and
                native.same_allocation_dual_export and native.dma_summary_ok):
            raise RuntimeError("P22 Phase 2 returned incomplete transport parity evidence")
        return {
            "count": int(native.count),
            "min_range": _float_from_bits(native.min_range_bits),
            "min_range_bits": int(native.min_range_bits),
            "checksum": int(native.checksum),
            "source_ray_count": int(native.source_ray_count),
            "retire_value": int(native.retire_value),
            "payload_host_copy": False,
            "producer_payload_readback_bytes": 0,
            "consumer_evidence_readback_bytes": int(native.consumer_evidence_readback_bytes),
            "point_bytes_compared": int(native.point_bytes_compared),
            "meta_bytes_compared": int(native.meta_bytes_compared),
            "point_exact": bool(native.point_exact),
            "meta_exact": bool(native.meta_exact),
            "same_allocation_dual_export": bool(native.same_allocation_dual_export),
            "dma_summary_ok": bool(native.dma_summary_ok),
            "consumer_device": "distinct-vulkan-logical-device",
            "transport_control": "OPAQUE_FD",
            "transport_candidate": "DMA_BUF",
            "sync": "P21 per-slot timeline with P22 transport-only intermediate points",
            "lifetime_authority": "P21",
        }
