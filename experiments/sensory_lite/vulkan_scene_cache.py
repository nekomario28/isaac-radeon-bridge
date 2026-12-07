#!/usr/bin/env python3
"""Persistent USD -> Vulkan ray scene cache for P16.

The cache keeps local-space geometry per supported USD prim, assigns each prim a
stable 24-bit Vulkan instance custom index, observes USD change notices, and
coalesces dirty work before ray queries. Transform-only changes update only the
TLAS. Same-topology point/size changes use a BLAS UPDATE/refit in the native
backend; topology changes rebuild that prim BLAS. Structural add/remove changes
fall back to a bounded TLAS rebuild.
"""
from __future__ import annotations

import ctypes
import math
import os
import zlib
from dataclasses import dataclass, field
from pathlib import Path


_GEOMETRY_PROPERTIES = {
    "points", "faceVertexCounts", "faceVertexIndices", "size", "extent",
}
_METADATA_HINTS = ("semantic", "label", "class", "collision", "physics")


def _norm3(v):
    values = tuple(float(x) for x in v)
    if len(values) != 3 or not all(math.isfinite(x) for x in values):
        raise ValueError("expected finite 3-vector")
    n = math.sqrt(sum(x * x for x in values))
    if n <= 1e-12:
        raise ValueError("direction must be non-zero")
    return tuple(x / n for x in values)


def _excluded(path: str, prefixes) -> bool:
    for prefix in prefixes:
        p = str(prefix).rstrip("/")
        if p and (path == p or path.startswith(p + "/")):
            return True
    return False


def _stable_id(path: str, occupied: dict[int, str]) -> int:
    candidate = zlib.crc32(path.encode("utf-8")) & 0x00FFFFFF
    if candidate == 0:
        candidate = 1
    while candidate in occupied and occupied[candidate] != path:
        candidate = 1 if candidate == 0x00FFFFFF else candidate + 1
    return candidate


def _matrix_3x4(matrix):
    """Convert a USD Gf transform to Vulkan's row-major 3x4 affine matrix."""
    from pxr import Gf
    o = matrix.Transform(Gf.Vec3d(0.0, 0.0, 0.0))
    ex = matrix.Transform(Gf.Vec3d(1.0, 0.0, 0.0)) - o
    ey = matrix.Transform(Gf.Vec3d(0.0, 1.0, 0.0)) - o
    ez = matrix.Transform(Gf.Vec3d(0.0, 0.0, 1.0)) - o
    return (
        float(ex[0]), float(ey[0]), float(ez[0]), float(o[0]),
        float(ex[1]), float(ey[1]), float(ez[1]), float(o[1]),
        float(ex[2]), float(ey[2]), float(ez[2]), float(o[2]),
    )


def _prim_transform(prim):
    from pxr import Usd, UsdGeom
    matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    return _matrix_3x4(matrix)


def _mesh_geometry(prim):
    from pxr import Usd, UsdGeom
    mesh = UsdGeom.Mesh(prim)
    points = mesh.GetPointsAttr().Get(Usd.TimeCode.Default()) or []
    counts = mesh.GetFaceVertexCountsAttr().Get(Usd.TimeCode.Default()) or []
    face_indices = mesh.GetFaceVertexIndicesAttr().Get(Usd.TimeCode.Default()) or []
    if not points or not counts or not face_indices:
        raise ValueError("mesh has no triangleable geometry")
    vertices = []
    for p in points:
        vertices.extend((float(p[0]), float(p[1]), float(p[2])))
    indices = []
    cursor = 0
    for raw_count in counts:
        count = int(raw_count)
        if count >= 3:
            root = int(face_indices[cursor])
            for k in range(1, count - 1):
                indices.extend((root, int(face_indices[cursor + k]),
                                int(face_indices[cursor + k + 1])))
        cursor += count
    if not indices:
        raise ValueError("mesh triangulation produced no triangles")
    return vertices, indices


def _cube_geometry(prim):
    from pxr import Usd, UsdGeom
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
    vertices = [float(v) for p in local for v in p]
    indices = [int(v) for tri in faces for v in tri]
    return vertices, indices


def _supported_geometry(prim):
    from pxr import UsdGeom
    if prim.IsA(UsdGeom.Mesh):
        return _mesh_geometry(prim)
    if prim.IsA(UsdGeom.Cube):
        return _cube_geometry(prim)
    return None


def _collider_path(prim):
    try:
        from pxr import UsdPhysics
        cursor = prim
        while cursor and not cursor.IsPseudoRoot():
            try:
                if cursor.HasAPI(UsdPhysics.CollisionAPI):
                    return str(cursor.GetPath())
            except Exception:
                pass
            cursor = cursor.GetParent()
    except Exception:
        pass
    return str(prim.GetPath())


def _semantic_metadata(prim):
    attrs = {}
    semantic_id = None
    semantic_label = None
    for attr in prim.GetAttributes():
        name = str(attr.GetName())
        lower = name.lower()
        if "semantic" not in lower and "label" not in lower:
            continue
        try:
            value = attr.Get()
        except Exception:
            continue
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            attrs[name] = value
        else:
            attrs[name] = str(value)
        if semantic_id is None and "id" in lower:
            try:
                semantic_id = int(value)
            except (TypeError, ValueError):
                pass
        if semantic_label is None and isinstance(value, str) and value:
            semantic_label = value
    return semantic_id, semantic_label, attrs


@dataclass
class PrimRecord:
    object_id: int
    prim_path: str
    collider_path: str
    semantic_id: int | None = None
    semantic_label: str | None = None
    semantic_attributes: dict = field(default_factory=dict)
    transform: tuple = field(default_factory=tuple)
    vertex_count: int = 0
    triangle_count: int = 0


class _NativeStats(ctypes.Structure):
    _fields_ = [
        ("mesh_count", ctypes.c_uint32),
        ("blas_builds", ctypes.c_uint32),
        ("blas_refits", ctypes.c_uint32),
        ("tlas_builds", ctypes.c_uint32),
        ("tlas_updates", ctypes.c_uint32),
        ("removals", ctypes.c_uint32),
        ("transform_updates", ctypes.c_uint32),
        ("last_commit_mode", ctypes.c_uint32),
    ]


class VulkanPersistentSceneBackend:
    """Persistent per-prim Vulkan acceleration-structure cache."""

    def __init__(self, stage, exclude_prefixes=(), library_path=None, spirv_path=None,
                 observe=True):
        root = Path(__file__).resolve().parents[2]
        library_path = Path(library_path or os.environ.get(
            "ISAAC_RADEON_VULKAN_RAY_LIB",
            root / "build/p16/libisaac_radeon_vulkan_ray.so"))
        spirv_path = Path(spirv_path or os.environ.get(
            "ISAAC_RADEON_VULKAN_RAY_SPV",
            root / "build/p16/shaders/ray-query.comp.spv"))
        self.stage = stage
        self.exclude_prefixes = tuple(str(p) for p in exclude_prefixes)
        self.library_path = library_path
        self.spirv_path = spirv_path
        self._lib = ctypes.CDLL(str(library_path))
        self._bind_native()
        self._handle = self._lib.irv16_create(str(spirv_path).encode())
        if not self._handle:
            raise RuntimeError(self._error("irv16_create failed"))
        self._records: dict[str, PrimRecord] = {}
        self._id_to_path: dict[int, str] = {}
        self._geometry_dirty: set[str] = set()
        self._transform_dirty: set[str] = set()
        self._metadata_dirty: set[str] = set()
        self._structural_dirty = True
        self._notice_key = None
        self._sync_epoch = 0
        self._last_sync = {}
        self.sync()
        if observe:
            self._register_notice()

    def _bind_native(self):
        lib = self._lib
        lib.irv16_create.argtypes = [ctypes.c_char_p]
        lib.irv16_create.restype = ctypes.c_void_p
        lib.irv16_set_geometry.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float), ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
        ]
        lib.irv16_set_geometry.restype = ctypes.c_int
        lib.irv16_set_transform.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float),
        ]
        lib.irv16_set_transform.restype = ctypes.c_int
        lib.irv16_remove.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.irv16_remove.restype = ctypes.c_int
        lib.irv16_commit.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        lib.irv16_commit.restype = ctypes.c_int
        lib.irv16_cast.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.irv16_cast.restype = ctypes.c_int
        lib.irv16_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NativeStats)]
        lib.irv16_get_stats.restype = ctypes.c_int
        lib.irv16_last_error.restype = ctypes.c_char_p
        lib.irv16_destroy.argtypes = [ctypes.c_void_p]

    def _error(self, prefix):
        raw = self._lib.irv16_last_error()
        detail = raw.decode("utf-8", "replace") if raw else "unknown"
        return f"{prefix}: {detail}"

    def _check(self, rc, what):
        if rc != 0:
            raise RuntimeError(self._error(what))

    def _register_notice(self):
        try:
            from pxr import Tf, Usd
            self._notice_key = Tf.Notice.Register(Usd.Notice.ObjectsChanged,
                                                   self._on_objects_changed, self.stage)
        except Exception:
            self._notice_key = None

    def close(self):
        if self._notice_key is not None:
            try:
                self._notice_key.Revoke()
            except Exception:
                pass
            self._notice_key = None
        if getattr(self, "_handle", None):
            self._lib.irv16_destroy(self._handle)
            self._handle = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _supported_paths(self):
        from pxr import UsdGeom
        out = []
        for prim in self.stage.Traverse():
            if not prim.IsActive():
                continue
            path = str(prim.GetPath())
            if _excluded(path, self.exclude_prefixes):
                continue
            if prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Cube):
                out.append(path)
        return out

    def _record_metadata(self, prim, record):
        sid, label, attrs = _semantic_metadata(prim)
        record.collider_path = _collider_path(prim)
        record.semantic_id = sid
        record.semantic_label = label
        record.semantic_attributes = attrs

    def _upload_new_or_dirty_geometry(self, prim, record):
        geometry = _supported_geometry(prim)
        if geometry is None:
            return False
        vertices, indices = geometry
        vf = (ctypes.c_float * len(vertices))(*vertices)
        ii = (ctypes.c_uint32 * len(indices))(*indices)
        self._check(self._lib.irv16_set_geometry(
            self._handle, record.object_id, vf, len(vertices) // 3, ii, len(indices)),
            "irv16_set_geometry failed")
        record.vertex_count = len(vertices) // 3
        record.triangle_count = len(indices) // 3
        return True

    def _upload_transform(self, prim, record):
        transform = _prim_transform(prim)
        if transform == record.transform:
            return False
        arr = (ctypes.c_float * 12)(*transform)
        self._check(self._lib.irv16_set_transform(self._handle, record.object_id, arr),
                    "irv16_set_transform failed")
        record.transform = transform
        return True

    def _add_prim(self, path):
        prim = self.stage.GetPrimAtPath(path)
        if not prim or not prim.IsActive() or _supported_geometry(prim) is None:
            return False
        object_id = _stable_id(path, self._id_to_path)
        record = PrimRecord(object_id=object_id, prim_path=path, collider_path=path)
        self._records[path] = record
        self._id_to_path[object_id] = path
        self._record_metadata(prim, record)
        self._upload_new_or_dirty_geometry(prim, record)
        self._upload_transform(prim, record)
        return True

    def _remove_path(self, path):
        record = self._records.pop(path, None)
        if record is None:
            return False
        self._id_to_path.pop(record.object_id, None)
        self._check(self._lib.irv16_remove(self._handle, record.object_id), "irv16_remove failed")
        return True

    def _mark_transform_subtree(self, prim_path):
        prefix = prim_path.rstrip("/")
        for path in self._records:
            if path == prefix or path.startswith(prefix + "/"):
                self._transform_dirty.add(path)

    def _on_objects_changed(self, notice, sender):
        del sender
        for path in notice.GetResyncedPaths():
            prim_path = str(path.GetPrimPath() if path.IsPropertyPath() else path)
            if prim_path:
                self._structural_dirty = True
                self._geometry_dirty.add(prim_path)
                self._mark_transform_subtree(prim_path)
                self._metadata_dirty.add(prim_path)
        for path in notice.GetChangedInfoOnlyPaths():
            prim_path = str(path.GetPrimPath() if path.IsPropertyPath() else path)
            if not prim_path:
                continue
            prop = str(path.name) if path.IsPropertyPath() else ""
            if prop.startswith("xformOp:") or prop == "xformOpOrder":
                self._mark_transform_subtree(prim_path)
            elif prop in _GEOMETRY_PROPERTIES:
                self._geometry_dirty.add(prim_path)
            elif any(token in prop.lower() for token in _METADATA_HINTS):
                self._metadata_dirty.add(prim_path)
            else:
                if prim_path in self._records:
                    self._geometry_dirty.add(prim_path)
                    self._metadata_dirty.add(prim_path)

    def sync(self):
        """Coalesce USD notices and update only affected acceleration structures."""
        before = self.stats()
        touched_geometry = 0
        touched_transform = 0
        touched_metadata = 0
        added = 0
        removed = 0

        if self._structural_dirty:
            current = set(self._supported_paths())
            known = set(self._records)
            for path in sorted(known - current):
                removed += int(self._remove_path(path))
                self._geometry_dirty.discard(path)
                self._transform_dirty.discard(path)
                self._metadata_dirty.discard(path)
            for path in sorted(current - known):
                added += int(self._add_prim(path))
                self._geometry_dirty.discard(path)
                self._transform_dirty.discard(path)
                self._metadata_dirty.discard(path)
            self._structural_dirty = False

        for path in sorted(self._geometry_dirty):
            record = self._records.get(path)
            prim = self.stage.GetPrimAtPath(path)
            if record is not None and prim and prim.IsActive() and _supported_geometry(prim) is not None:
                touched_geometry += int(self._upload_new_or_dirty_geometry(prim, record))
        for path in sorted(self._transform_dirty):
            record = self._records.get(path)
            prim = self.stage.GetPrimAtPath(path)
            if record is not None and prim and prim.IsActive():
                touched_transform += int(self._upload_transform(prim, record))
        for path in sorted(self._metadata_dirty):
            record = self._records.get(path)
            prim = self.stage.GetPrimAtPath(path)
            if record is not None and prim and prim.IsActive():
                self._record_metadata(prim, record)
                touched_metadata += 1

        self._geometry_dirty.clear()
        self._transform_dirty.clear()
        self._metadata_dirty.clear()

        dirty_native = added or removed or touched_geometry or touched_transform
        mode = ctypes.c_uint32(0)
        if dirty_native or not self._records or before["mesh_count"] == 0:
            self._check(self._lib.irv16_commit(self._handle, ctypes.byref(mode)), "irv16_commit failed")
        after = self.stats()
        self._sync_epoch += 1
        self._last_sync = {
            "epoch": self._sync_epoch,
            "added": added,
            "removed": removed,
            "geometry_updates": touched_geometry,
            "transform_updates": touched_transform,
            "metadata_updates": touched_metadata,
            "commit_mode": {0: "NOOP", 1: "BUILD", 2: "UPDATE"}.get(int(mode.value), "UNKNOWN"),
            "blas_build_delta": after["blas_builds"] - before["blas_builds"],
            "blas_refit_delta": after["blas_refits"] - before["blas_refits"],
            "tlas_build_delta": after["tlas_builds"] - before["tlas_builds"],
            "tlas_update_delta": after["tlas_updates"] - before["tlas_updates"],
            "mesh_count": after["mesh_count"],
        }
        return dict(self._last_sync)

    @property
    def last_sync(self):
        return dict(self._last_sync)

    def stats(self):
        native = _NativeStats()
        self._check(self._lib.irv16_get_stats(self._handle, ctypes.byref(native)),
                    "irv16_get_stats failed")
        return {
            "mesh_count": int(native.mesh_count),
            "blas_builds": int(native.blas_builds),
            "blas_refits": int(native.blas_refits),
            "tlas_builds": int(native.tlas_builds),
            "tlas_updates": int(native.tlas_updates),
            "removals": int(native.removals),
            "transform_updates": int(native.transform_updates),
            "last_commit_mode": int(native.last_commit_mode),
            "sync_epoch": self._sync_epoch,
        }

    def identity_for_id(self, object_id):
        path = self._id_to_path.get(int(object_id))
        record = self._records.get(path) if path else None
        if record is None:
            return {}
        return {
            "object_id": record.object_id,
            "prim_path": record.prim_path,
            "collision": record.collider_path,
            "collider_path": record.collider_path,
            "semantic_id": record.semantic_id,
            "semantic_label": record.semantic_label,
            "semantic_attributes": dict(record.semantic_attributes),
        }

    def cast_batch(self, origins, directions, max_distance=100.0, tmin=0.001, sync_scene=True):
        if sync_scene:
            self.sync()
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
            packed.extend((o[0], o[1], o[2], float(tmin),
                           d[0], d[1], d[2], float(max_distance)))
        arr = (ctypes.c_float * len(packed))(*packed)
        distances = (ctypes.c_float * len(origins))()
        hits = (ctypes.c_uint32 * len(origins))()
        ids = (ctypes.c_uint32 * len(origins))()
        self._check(self._lib.irv16_cast(self._handle, arr, len(origins),
                                         distances, hits, ids), "irv16_cast failed")
        out = []
        for i in range(len(origins)):
            item = {
                "hit": bool(hits[i]),
                "distance": float(distances[i]),
                "backend": "vulkan-ray-query-persistent",
            }
            if hits[i]:
                item.update(self.identity_for_id(ids[i]))
            out.append(item)
        return out

    def cast(self, origin, direction, max_distance=100.0, tmin=0.001, sync_scene=True):
        return self.cast_batch([origin], [direction], max_distance=max_distance,
                               tmin=tmin, sync_scene=sync_scene)[0]
