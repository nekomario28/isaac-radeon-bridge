#!/usr/bin/env python3
"""Kit-process bridges to the Radeon Vulkan ray-query backends.

P15's flattened snapshot backend and P16's persistent per-prim backend remain
available for regression. P17 adds an instancing-aware production-hardening
route with shared prototype BLAS, USD Physics filtering, lifetime accounting,
and GPU-generated LiDAR beams. P18 layers loaned GPU-resident output frames and
Vulkan timeline completion on the same P17 scene/collision implementation.
"""
from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path

_ACTIVE = None


def _norm3(v):
    vals = tuple(float(x) for x in v)
    if len(vals) != 3 or not all(math.isfinite(x) for x in vals):
        raise ValueError("expected finite 3-vector")
    n = math.sqrt(sum(x * x for x in vals))
    if n <= 1e-12:
        raise ValueError("direction must be non-zero")
    return tuple(x / n for x in vals)


def _excluded(path: str, prefixes) -> bool:
    for prefix in prefixes:
        p = str(prefix).rstrip("/")
        if p and (path == p or path.startswith(p + "/")):
            return True
    return False


def _transform_point(matrix, point):
    from pxr import Gf
    p = matrix.Transform(Gf.Vec3d(float(point[0]), float(point[1]), float(point[2])))
    return float(p[0]), float(p[1]), float(p[2])


def triangles_from_stage(stage, exclude_prefixes=()):
    """P15 compatibility path: flatten supported USD geometry world-space."""
    from pxr import Usd, UsdGeom

    vertices = []
    indices = []
    supported_prims = 0
    unsupported_prims = 0
    triangle_count = 0

    for prim in stage.Traverse():
        if not prim.IsActive():
            continue
        path = str(prim.GetPath())
        if _excluded(path, exclude_prefixes):
            continue
        if not prim.IsA(UsdGeom.Gprim):
            continue

        matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            points = mesh.GetPointsAttr().Get(Usd.TimeCode.Default()) or []
            counts = mesh.GetFaceVertexCountsAttr().Get(Usd.TimeCode.Default()) or []
            face_indices = mesh.GetFaceVertexIndicesAttr().Get(Usd.TimeCode.Default()) or []
            if not points or not counts or not face_indices:
                unsupported_prims += 1
                continue
            base = len(vertices) // 3
            for point in points:
                vertices.extend(_transform_point(matrix, point))
            cursor = 0
            for count in counts:
                count = int(count)
                if count >= 3:
                    root = int(face_indices[cursor])
                    for k in range(1, count - 1):
                        indices.extend((base + root,
                                        base + int(face_indices[cursor + k]),
                                        base + int(face_indices[cursor + k + 1])))
                        triangle_count += 1
                cursor += count
            supported_prims += 1
        elif prim.IsA(UsdGeom.Cube):
            cube = UsdGeom.Cube(prim)
            half = 0.5 * float(cube.GetSizeAttr().Get(Usd.TimeCode.Default()) or 2.0)
            local = [
                (-half,-half,-half),( half,-half,-half),( half, half,-half),(-half, half,-half),
                (-half,-half, half),( half,-half, half),( half, half, half),(-half, half, half),
            ]
            faces = [
                (0,1,2),(0,2,3),(4,6,5),(4,7,6),
                (0,4,5),(0,5,1),(1,5,6),(1,6,2),
                (2,6,7),(2,7,3),(3,7,4),(3,4,0),
            ]
            base = len(vertices) // 3
            for point in local:
                vertices.extend(_transform_point(matrix, point))
            for tri in faces:
                indices.extend(base + i for i in tri)
                triangle_count += 1
            supported_prims += 1
        else:
            unsupported_prims += 1

    if triangle_count == 0:
        raise RuntimeError("no supported USD triangles found for Vulkan ray backend")
    return vertices, indices, {
        "supported_prims": supported_prims,
        "unsupported_prims": unsupported_prims,
        "vertex_count": len(vertices) // 3,
        "triangle_count": triangle_count,
    }


class VulkanRayBackend:
    """P15 flattened single-BLAS compatibility backend."""

    def __init__(self, library_path=None, spirv_path=None):
        root = Path(__file__).resolve().parents[2]
        library_path = Path(library_path or os.environ.get(
            "ISAAC_RADEON_VULKAN_RAY_LIB", root / "build/p15/libisaac_radeon_vulkan_ray.so"))
        spirv_path = Path(spirv_path or os.environ.get(
            "ISAAC_RADEON_VULKAN_RAY_SPV", root / "build/p15/shaders/ray-query.comp.spv"))
        self.library_path = library_path
        self.spirv_path = spirv_path
        self._lib = ctypes.CDLL(str(library_path))
        self._lib.irv_create.argtypes = [ctypes.c_char_p]
        self._lib.irv_create.restype = ctypes.c_void_p
        self._lib.irv_set_triangles.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_uint32,
                                                 ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32]
        self._lib.irv_set_triangles.restype = ctypes.c_int
        self._lib.irv_cast.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_uint32,
                                      ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint32)]
        self._lib.irv_cast.restype = ctypes.c_int
        self._lib.irv_last_error.restype = ctypes.c_char_p
        self._lib.irv_destroy.argtypes = [ctypes.c_void_p]
        self._handle = self._lib.irv_create(str(spirv_path).encode())
        if not self._handle:
            raise RuntimeError(self._error("irv_create failed"))
        self.scene_metadata = None

    def _error(self, prefix):
        raw = self._lib.irv_last_error()
        detail = raw.decode("utf-8", "replace") if raw else "unknown"
        return f"{prefix}: {detail}"

    def close(self):
        if self._handle:
            self._lib.irv_destroy(self._handle)
            self._handle = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def set_triangles(self, vertices, indices, metadata=None):
        vertices = [float(x) for x in vertices]
        indices = [int(x) for x in indices]
        if len(vertices) % 3 or len(indices) % 3:
            raise ValueError("triangle arrays are malformed")
        vf = (ctypes.c_float * len(vertices))(*vertices)
        ii = (ctypes.c_uint32 * len(indices))(*indices)
        rc = self._lib.irv_set_triangles(self._handle, vf, len(vertices) // 3, ii, len(indices))
        if rc != 0:
            raise RuntimeError(self._error("irv_set_triangles failed"))
        self.scene_metadata = dict(metadata or {}, vertex_count=len(vertices) // 3,
                                   triangle_count=len(indices) // 3)
        return self.scene_metadata

    def set_stage(self, stage, exclude_prefixes=()):
        vertices, indices, metadata = triangles_from_stage(stage, exclude_prefixes)
        return self.set_triangles(vertices, indices, metadata)

    def cast_batch(self, origins, directions, max_distance=100.0, tmin=0.001):
        origins = list(origins)
        directions = list(directions)
        if len(origins) != len(directions) or not origins:
            raise ValueError("origins and directions must have the same non-zero length")
        packed = []
        for origin, direction in zip(origins, directions):
            o = tuple(float(x) for x in origin)
            if len(o) != 3 or not all(math.isfinite(x) for x in o):
                raise ValueError("origin must be finite 3-vector")
            d = _norm3(direction)
            packed.extend((o[0], o[1], o[2], float(tmin), d[0], d[1], d[2], float(max_distance)))
        arr = (ctypes.c_float * len(packed))(*packed)
        distances = (ctypes.c_float * len(origins))()
        hits = (ctypes.c_uint32 * len(origins))()
        rc = self._lib.irv_cast(self._handle, arr, len(origins), distances, hits)
        if rc != 0:
            raise RuntimeError(self._error("irv_cast failed"))
        return [
            {"hit": bool(hits[i]), "distance": float(distances[i]), "backend": "vulkan-ray-query"}
            for i in range(len(origins))
        ]

    def cast(self, origin, direction, max_distance=100.0, tmin=0.001):
        return self.cast_batch([origin], [direction], max_distance=max_distance, tmin=tmin)[0]


def _replace_active(backend):
    global _ACTIVE
    if _ACTIVE is not None:
        _ACTIVE.close()
    _ACTIVE = backend
    return _ACTIVE


def configure_stage_backend(stage, exclude_prefixes=(), library_path=None, spirv_path=None):
    """Configure the P15 flattened snapshot backend (kept for regression gates)."""
    backend = VulkanRayBackend(library_path=library_path, spirv_path=spirv_path)
    _replace_active(backend)
    metadata = backend.set_stage(stage, exclude_prefixes=exclude_prefixes)
    return backend, metadata


def configure_persistent_stage_backend(stage, exclude_prefixes=(), library_path=None,
                                       spirv_path=None, observe=True):
    """Configure P16 persistent per-prim BLAS/TLAS scene synchronization."""
    from experiments.sensory_lite.vulkan_scene_cache import VulkanPersistentSceneBackend
    backend = VulkanPersistentSceneBackend(
        stage, exclude_prefixes=exclude_prefixes, library_path=library_path,
        spirv_path=spirv_path, observe=observe)
    _replace_active(backend)
    return backend, {
        "mode": "persistent-per-prim",
        "stats": backend.stats(),
        "last_sync": backend.last_sync,
    }


def configure_hardened_stage_backend(stage, exclude_prefixes=(), library_path=None,
                                     spirv_path=None, observe=True):
    """Configure P17 shared-prototype persistent scene + production sensor path."""
    from experiments.sensory_lite.vulkan_scene_cache_p17_filters import VulkanSceneBackendP17Filtered
    backend = VulkanSceneBackendP17Filtered(
        stage, exclude_prefixes=exclude_prefixes, library_path=library_path,
        spirv_path=spirv_path, observe=observe)
    _replace_active(backend)
    return backend, {
        "mode": "persistent-shared-prototype",
        "stats": backend.stats(),
        "last_sync": backend.last_sync,
    }


def configure_async_stage_backend(stage, exclude_prefixes=(), library_path=None,
                                  spirv_path=None, summary_spirv_path=None,
                                  observe=True, slot_count=3, max_rays=4096):
    """Configure P18 P17-compatible scene + loaned asynchronous GPU LiDAR frames."""
    from experiments.sensory_lite.vulkan_scene_cache_p18 import VulkanSceneBackendP18
    backend = VulkanSceneBackendP18(
        stage, exclude_prefixes=exclude_prefixes, library_path=library_path,
        spirv_path=spirv_path, summary_spirv_path=summary_spirv_path,
        observe=observe, slot_count=slot_count, max_rays=max_rays)
    _replace_active(backend)
    return backend, {
        "mode": "async-gpu-lidar-frame-pool",
        "stats": backend.stats(),
        "async_stats": backend.stats18(),
        "last_sync": backend.last_sync,
    }


def get_active_backend():
    return _ACTIVE


def clear_active_backend():
    global _ACTIVE
    if _ACTIVE is not None:
        _ACTIVE.close()
    _ACTIVE = None
