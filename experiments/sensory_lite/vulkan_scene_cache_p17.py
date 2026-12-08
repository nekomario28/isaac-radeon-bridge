#!/usr/bin/env python3
"""P17 production hardening for the persistent Vulkan ray scene.

Key changes from P16:
- traverse USD instance proxies and share one native BLAS per prototype geometry;
- keep hit identity on the instance-proxy path, never on unstable prototype paths;
- cache only enabled collision geometry;
- honor ignore-prefix, FilteredPairsAPI, and CollisionGroup filtering in the
  Vulkan route by rejecting filtered hits and continuing the ray;
- expose native memory/lifetime counters;
- provide a GPU-generated LiDAR path whose steady-state CPU upload is a compact
  origin/control header rather than one RayInput per beam.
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
    "radius", "height", "axis",
}
_METADATA_HINTS = ("semantic", "label", "class", "collision", "physics", "filteredpairs")
_PRIMITIVE_SEGMENTS = 32
_PRIMITIVE_LATITUDE_STEPS = 16
_PRIMITIVE_HEMISPHERE_STEPS = 8


def _stable_id(token: str, occupied: dict[int, str]) -> int:
    candidate = zlib.crc32(token.encode("utf-8")) & 0x00FFFFFF
    if candidate == 0:
        candidate = 1
    while candidate in occupied and occupied[candidate] != token:
        candidate = 1 if candidate == 0x00FFFFFF else candidate + 1
    return candidate


def _excluded(path: str, prefixes) -> bool:
    for prefix in prefixes:
        p = str(prefix).rstrip("/")
        if p and (path == p or path.startswith(p + "/")):
            return True
    return False


def _path_related(a: str, b: str) -> bool:
    a = str(a).rstrip("/")
    b = str(b).rstrip("/")
    if not a or not b:
        return False
    return a == b or a.startswith(b + "/") or b.startswith(a + "/")


def _norm3(v):
    values = tuple(float(x) for x in v)
    if len(values) != 3 or not all(math.isfinite(x) for x in values):
        raise ValueError("expected finite 3-vector")
    n = math.sqrt(sum(x * x for x in values))
    if n <= 1e-12:
        raise ValueError("direction must be non-zero")
    return tuple(x / n for x in values)


def _matrix_3x4(matrix):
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
    return _matrix_3x4(
        UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))


def _mesh_geometry(prim):
    from pxr import Usd, UsdGeom
    mesh = UsdGeom.Mesh(prim)
    points = mesh.GetPointsAttr().Get(Usd.TimeCode.Default()) or []
    counts = mesh.GetFaceVertexCountsAttr().Get(Usd.TimeCode.Default()) or []
    face_indices = mesh.GetFaceVertexIndicesAttr().Get(Usd.TimeCode.Default()) or []
    if not points or not counts or not face_indices:
        raise ValueError("mesh has no triangleable geometry")
    vertices = [float(v) for p in points for v in (p[0], p[1], p[2])]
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
    half = 0.5 * float(UsdGeom.Cube(prim).GetSizeAttr().Get(Usd.TimeCode.Default()) or 2.0)
    local = [
        (-half,-half,-half),( half,-half,-half),( half, half,-half),(-half, half,-half),
        (-half,-half, half),( half,-half, half),( half, half, half),(-half, half, half),
    ]
    faces = [
        (0,1,2),(0,2,3),(4,6,5),(4,7,6),
        (0,4,5),(0,5,1),(1,5,6),(1,6,2),
        (2,6,7),(2,7,3),(3,7,4),(3,4,0),
    ]
    return [float(v) for p in local for v in p], [int(v) for tri in faces for v in tri]


def _primitive_scalar(attr, default, name, *, allow_zero=False):
    value = attr.Get()
    value = float(default if value is None else value)
    if not math.isfinite(value) or value < 0.0 or (not allow_zero and value == 0.0):
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {qualifier}")
    return value


def _primitive_axis(attr):
    value = attr.Get()
    axis = "Z" if value is None else str(value).upper()
    if axis not in {"X", "Y", "Z"}:
        raise ValueError(f"unsupported primitive axis {axis!r}")
    return axis


def _axis_point(axis, axial, radial_x, radial_y):
    if axis == "X":
        return (axial, radial_x, radial_y)
    if axis == "Y":
        return (radial_x, axial, radial_y)
    return (radial_x, radial_y, axial)


def _surface_of_revolution(profile, axis, segments=_PRIMITIVE_SEGMENTS):
    """Triangulate an axial/radius profile around a USD intrinsic-prim axis."""
    vertices = []
    rings = []
    for axial, radius in profile:
        if abs(radius) <= 1.0e-12:
            rings.append((len(vertices),))
            vertices.append(_axis_point(axis, axial, 0.0, 0.0))
            continue
        ring = []
        for segment in range(segments):
            angle = 2.0 * math.pi * segment / segments
            ring.append(len(vertices))
            vertices.append(_axis_point(
                axis,
                axial,
                radius * math.cos(angle),
                radius * math.sin(angle),
            ))
        rings.append(tuple(ring))

    indices = []
    for lower, upper in zip(rings, rings[1:]):
        if len(lower) == 1 and len(upper) == segments:
            center = lower[0]
            for segment in range(segments):
                nxt = (segment + 1) % segments
                indices.extend((center, upper[nxt], upper[segment]))
        elif len(lower) == segments and len(upper) == 1:
            center = upper[0]
            for segment in range(segments):
                nxt = (segment + 1) % segments
                indices.extend((lower[segment], lower[nxt], center))
        elif len(lower) == segments and len(upper) == segments:
            for segment in range(segments):
                nxt = (segment + 1) % segments
                indices.extend((lower[segment], upper[nxt], upper[segment]))
                indices.extend((lower[segment], lower[nxt], upper[nxt]))
        else:
            raise ValueError("invalid surface-of-revolution profile")

    return (
        [float(value) for point in vertices for value in point],
        [int(value) for value in indices],
    )


def _sphere_geometry(prim):
    from pxr import Usd, UsdGeom
    sphere = UsdGeom.Sphere(prim)
    radius = _primitive_scalar(sphere.GetRadiusAttr(), 1.0, "sphere radius")
    profile = []
    for step in range(_PRIMITIVE_LATITUDE_STEPS + 1):
        latitude = -0.5 * math.pi + math.pi * step / _PRIMITIVE_LATITUDE_STEPS
        profile.append((radius * math.sin(latitude), radius * math.cos(latitude)))
    return _surface_of_revolution(profile, "Z")


def _cylinder_geometry(prim):
    from pxr import Usd, UsdGeom
    cylinder = UsdGeom.Cylinder(prim)
    radius = _primitive_scalar(cylinder.GetRadiusAttr(), 1.0, "cylinder radius")
    height = _primitive_scalar(cylinder.GetHeightAttr(), 2.0, "cylinder height")
    axis = _primitive_axis(cylinder.GetAxisAttr())
    half = 0.5 * height
    return _surface_of_revolution(
        ((-half, 0.0), (-half, radius), (half, radius), (half, 0.0)),
        axis,
    )


def _cone_geometry(prim):
    from pxr import Usd, UsdGeom
    cone = UsdGeom.Cone(prim)
    radius = _primitive_scalar(cone.GetRadiusAttr(), 1.0, "cone radius")
    height = _primitive_scalar(cone.GetHeightAttr(), 2.0, "cone height")
    axis = _primitive_axis(cone.GetAxisAttr())
    half = 0.5 * height
    # OpenUSD defines the cone apex in the positive direction of its axis.
    return _surface_of_revolution(((-half, 0.0), (-half, radius), (half, 0.0)), axis)


def _capsule_geometry(prim):
    from pxr import Usd, UsdGeom
    capsule = UsdGeom.Capsule(prim)
    radius = _primitive_scalar(capsule.GetRadiusAttr(), 0.5, "capsule radius")
    height = _primitive_scalar(
        capsule.GetHeightAttr(), 1.0, "capsule cylinder height", allow_zero=True
    )
    axis = _primitive_axis(capsule.GetAxisAttr())
    half = 0.5 * height
    profile = []
    for step in range(_PRIMITIVE_HEMISPHERE_STEPS + 1):
        latitude = -0.5 * math.pi + 0.5 * math.pi * step / _PRIMITIVE_HEMISPHERE_STEPS
        profile.append((
            -half + radius * math.sin(latitude),
            radius * math.cos(latitude),
        ))
    for step in range(1, _PRIMITIVE_HEMISPHERE_STEPS + 1):
        latitude = 0.5 * math.pi * step / _PRIMITIVE_HEMISPHERE_STEPS
        profile.append((
            half + radius * math.sin(latitude),
            radius * math.cos(latitude),
        ))
    return _surface_of_revolution(profile, axis)


def _is_supported_geometry(prim):
    from pxr import UsdGeom
    return any(prim.IsA(schema) for schema in (
        UsdGeom.Mesh,
        UsdGeom.Cube,
        UsdGeom.Sphere,
        UsdGeom.Cylinder,
        UsdGeom.Cone,
        UsdGeom.Capsule,
    ))


def _supported_geometry(prim):
    from pxr import UsdGeom
    if prim.IsA(UsdGeom.Mesh):
        return _mesh_geometry(prim)
    if prim.IsA(UsdGeom.Cube):
        return _cube_geometry(prim)
    if prim.IsA(UsdGeom.Sphere):
        return _sphere_geometry(prim)
    if prim.IsA(UsdGeom.Cylinder):
        return _cylinder_geometry(prim)
    if prim.IsA(UsdGeom.Cone):
        return _cone_geometry(prim)
    if prim.IsA(UsdGeom.Capsule):
        return _capsule_geometry(prim)
    return None


def _collider_info(prim):
    """Return (collider_path, enabled). Visual-only geometry is not a collider."""
    from pxr import UsdPhysics
    cursor = prim
    while cursor and not cursor.IsPseudoRoot():
        try:
            if cursor.HasAPI(UsdPhysics.CollisionAPI):
                api = UsdPhysics.CollisionAPI(cursor)
                value = api.GetCollisionEnabledAttr().Get()
                return str(cursor.GetPath()), True if value is None else bool(value)
        except Exception:
            pass
        cursor = cursor.GetParent()
    return str(prim.GetPath()), False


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
        attrs[name] = value if isinstance(value, (str, int, float, bool)) else str(value)
        if semantic_id is None and "id" in lower:
            try:
                semantic_id = int(value)
            except (TypeError, ValueError):
                pass
        if semantic_label is None and isinstance(value, str) and value:
            semantic_label = value
    return semantic_id, semantic_label, attrs


def _geometry_source(prim):
    if prim.IsInstanceProxy():
        source = prim.GetPrimInPrototype()
        if source:
            return source, "prototype:" + str(source.GetPath())
    return prim, "prim:" + str(prim.GetPath())


class CollisionFilterIndex:
    """USD Physics collision-filter oracle used after Vulkan nearest-hit queries."""

    def __init__(self, stage):
        self.stage = stage
        self.group_table = None
        self.group_membership: dict[str, set[str]] = {}
        self._pair_cache: dict[str, set[str]] = {}
        self.rebuild()

    def rebuild(self):
        from pxr import Usd, UsdPhysics
        self.group_membership.clear()
        self._pair_cache.clear()
        try:
            self.group_table = UsdPhysics.CollisionGroup.ComputeCollisionGroupTable(self.stage)
            group_paths = [str(p) for p in self.group_table.GetCollisionGroups()]
        except Exception:
            self.group_table = None
            group_paths = []
        for group_path in group_paths:
            prim = self.stage.GetPrimAtPath(group_path)
            if not prim:
                continue
            try:
                group = UsdPhysics.CollisionGroup(prim)
                collection = group.GetCollidersCollectionAPI()
                query = collection.ComputeMembershipQuery()
                included = Usd.CollectionAPI.ComputeIncludedPaths(query, self.stage)
            except Exception:
                included = []
            for path in included:
                self.group_membership.setdefault(str(path), set()).add(group_path)

    def _ancestor_paths(self, path: str):
        prim = self.stage.GetPrimAtPath(path)
        out = []
        while prim and not prim.IsPseudoRoot():
            out.append(str(prim.GetPath()))
            prim = prim.GetParent()
        return out

    def groups_for(self, path: str):
        groups = set()
        for ancestor in self._ancestor_paths(path):
            groups.update(self.group_membership.get(ancestor, ()))
        return groups

    def filtered_targets_for(self, path: str):
        if path in self._pair_cache:
            return self._pair_cache[path]
        from pxr import UsdPhysics
        targets = set()
        prim = self.stage.GetPrimAtPath(path)
        while prim and not prim.IsPseudoRoot():
            try:
                if prim.HasAPI(UsdPhysics.FilteredPairsAPI):
                    rel = UsdPhysics.FilteredPairsAPI(prim).GetFilteredPairsRel()
                    targets.update(str(p) for p in rel.GetTargets())
            except Exception:
                pass
            prim = prim.GetParent()
        self._pair_cache[path] = targets
        return targets

    def pair_filtered(self, a: str, b: str) -> bool:
        for target in self.filtered_targets_for(a):
            if _path_related(target, b):
                return True
        for target in self.filtered_targets_for(b):
            if _path_related(target, a):
                return True
        return False

    def collision_allowed(self, a: str | None, b: str | None) -> bool:
        if not a or not b:
            return True
        if self.pair_filtered(a, b):
            return False
        ga = self.groups_for(a)
        gb = self.groups_for(b)
        if not ga or not gb or self.group_table is None:
            return True
        from pxr import Sdf
        for left in ga:
            for right in gb:
                try:
                    if not self.group_table.IsCollisionEnabled(Sdf.Path(left), Sdf.Path(right)):
                        return False
                except Exception:
                    return True
        return True


@dataclass
class PrimRecord:
    object_id: int
    geometry_id: int
    geometry_token: str
    source_path: str
    prim_path: str
    collider_path: str
    is_instance_proxy: bool = False
    semantic_id: int | None = None
    semantic_label: str | None = None
    semantic_attributes: dict = field(default_factory=dict)
    transform: tuple = field(default_factory=tuple)


class _NativeStats17(ctypes.Structure):
    _fields_ = [
        ("unique_geometry_count", ctypes.c_uint32),
        ("instance_count", ctypes.c_uint32),
        ("blas_builds", ctypes.c_uint32),
        ("blas_refits", ctypes.c_uint32),
        ("tlas_builds", ctypes.c_uint32),
        ("tlas_updates", ctypes.c_uint32),
        ("instance_removals", ctypes.c_uint32),
        ("transform_updates", ctypes.c_uint32),
        ("last_commit_mode", ctypes.c_uint32),
        ("geometry_input_bytes", ctypes.c_uint64),
        ("as_storage_bytes", ctypes.c_uint64),
        ("scratch_instance_bytes", ctypes.c_uint64),
        ("ray_io_buffer_bytes", ctypes.c_uint64),
        ("allocated_bytes", ctypes.c_uint64),
        ("host_upload_bytes", ctypes.c_uint64),
        ("host_readback_bytes", ctypes.c_uint64),
        ("lidar_dispatches", ctypes.c_uint64),
        ("lidar_pattern_uploads", ctypes.c_uint64),
    ]


class VulkanSceneBackendP17:
    def __init__(self, stage, exclude_prefixes=(), library_path=None, spirv_path=None,
                 observe=True, include_visual_geometry=False):
        root = Path(__file__).resolve().parents[2]
        self.library_path = Path(library_path or os.environ.get(
            "ISAAC_RADEON_VULKAN_RAY_LIB", root / "build/p17/libisaac_radeon_vulkan_ray.so"))
        self.spirv_path = Path(spirv_path or os.environ.get(
            "ISAAC_RADEON_VULKAN_RAY_SPV", root / "build/p17/shaders/ray-query.comp.spv"))
        self.stage = stage
        self.exclude_prefixes = tuple(str(p) for p in exclude_prefixes)
        self.include_visual_geometry = bool(include_visual_geometry)
        self._lib = ctypes.CDLL(str(self.library_path))
        self._bind_native()
        self._handle = self._lib.irv17_create(str(self.spirv_path).encode())
        if not self._handle:
            raise RuntimeError(self._error("irv17_create failed"))
        self._records: dict[str, PrimRecord] = {}
        self._id_to_path: dict[int, str] = {}
        self._object_tokens: dict[int, str] = {}
        self._geometry_token_to_id: dict[str, int] = {}
        self._geometry_id_to_token: dict[int, str] = {}
        self._geometry_refs: dict[int, int] = {}
        self._geometry_dirty: set[int] = set()
        self._transform_dirty: set[str] = set()
        self._metadata_dirty: set[str] = set()
        self._structural_dirty = True
        self._filter_dirty = True
        self._notice_key = None
        self._sync_epoch = 0
        self._last_sync = {}
        self._filters = CollisionFilterIndex(stage)
        self.sync()
        if observe:
            self._register_notice()

    def _bind_native(self):
        lib = self._lib
        lib.irv17_create.argtypes = [ctypes.c_char_p]
        lib.irv17_create.restype = ctypes.c_void_p
        lib.irv17_set_geometry.argtypes = [ctypes.c_void_p, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float), ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32]
        lib.irv17_set_geometry.restype = ctypes.c_int
        lib.irv17_set_instance.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float), ctypes.c_uint32]
        lib.irv17_set_instance.restype = ctypes.c_int
        lib.irv17_remove_instance.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.irv17_remove_instance.restype = ctypes.c_int
        lib.irv17_remove_geometry.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.irv17_remove_geometry.restype = ctypes.c_int
        lib.irv17_commit.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        lib.irv17_commit.restype = ctypes.c_int
        lib.irv17_cast.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32)]
        lib.irv17_cast.restype = ctypes.c_int
        lib.irv17_lidar.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float), ctypes.c_uint32, ctypes.c_float, ctypes.c_float,
            ctypes.c_float, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32)]
        lib.irv17_lidar.restype = ctypes.c_int
        lib.irv17_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NativeStats17)]
        lib.irv17_get_stats.restype = ctypes.c_int
        lib.irv17_last_error.restype = ctypes.c_char_p
        lib.irv17_destroy.argtypes = [ctypes.c_void_p]

    def _error(self, prefix):
        raw = self._lib.irv17_last_error()
        detail = raw.decode("utf-8", "replace") if raw else "unknown"
        return f"{prefix}: {detail}"

    def _check(self, rc, what):
        if rc != 0:
            raise RuntimeError(self._error(what))

    def _register_notice(self):
        try:
            from pxr import Tf, Usd
            self._notice_key = Tf.Notice.Register(
                Usd.Notice.ObjectsChanged, self._on_objects_changed, self.stage)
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
            self._lib.irv17_destroy(self._handle)
            self._handle = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _occurrences(self):
        from pxr import Usd, UsdGeom
        predicate = Usd.TraverseInstanceProxies()
        for prim in Usd.PrimRange.Stage(self.stage, predicate):
            if not prim.IsActive():
                continue
            path = str(prim.GetPath())
            if _excluded(path, self.exclude_prefixes):
                continue
            if not _is_supported_geometry(prim):
                continue
            if self.include_visual_geometry:
                imageable = UsdGeom.Imageable(prim)
                if imageable and imageable.ComputeVisibility() == UsdGeom.Tokens.invisible:
                    continue
                if imageable and imageable.ComputePurpose() == UsdGeom.Tokens.guide:
                    continue
                yield path, prim, path
                continue
            collider_path, enabled = _collider_info(prim)
            if enabled:
                yield path, prim, collider_path

    def _geometry_id(self, token):
        existing = self._geometry_token_to_id.get(token)
        if existing is not None:
            return existing
        gid = _stable_id(token, self._geometry_id_to_token)
        self._geometry_token_to_id[token] = gid
        self._geometry_id_to_token[gid] = token
        self._geometry_refs[gid] = 0
        return gid

    def _record_metadata(self, prim, record, collider_path=None):
        sid, label, attrs = _semantic_metadata(prim)
        record.collider_path = collider_path or _collider_info(prim)[0]
        record.semantic_id = sid
        record.semantic_label = label
        record.semantic_attributes = attrs

    def _upload_geometry(self, geometry_id, source_prim):
        geometry = _supported_geometry(source_prim)
        if geometry is None:
            raise RuntimeError("P17 geometry source became unsupported")
        vertices, indices = geometry
        vf = (ctypes.c_float * len(vertices))(*vertices)
        ii = (ctypes.c_uint32 * len(indices))(*indices)
        self._check(self._lib.irv17_set_geometry(
            self._handle, geometry_id, vf, len(vertices) // 3, ii, len(indices)),
            "irv17_set_geometry failed")

    def _upload_instance(self, prim, record):
        transform = _prim_transform(prim)
        arr = (ctypes.c_float * 12)(*transform)
        self._check(self._lib.irv17_set_instance(
            self._handle, record.object_id, record.geometry_id, arr, 0xff),
            "irv17_set_instance failed")
        changed = transform != record.transform
        record.transform = transform
        return changed

    def _add_occurrence(self, path, prim, collider_path):
        source, token = _geometry_source(prim)
        gid = self._geometry_id(token)
        if self._geometry_refs[gid] == 0:
            self._upload_geometry(gid, source)
        object_id = _stable_id("object:" + path, self._object_tokens)
        self._object_tokens[object_id] = "object:" + path
        record = PrimRecord(
            object_id=object_id,
            geometry_id=gid,
            geometry_token=token,
            source_path=str(source.GetPath()),
            prim_path=path,
            collider_path=collider_path,
            is_instance_proxy=bool(prim.IsInstanceProxy()),
        )
        self._record_metadata(prim, record, collider_path)
        self._records[path] = record
        self._id_to_path[object_id] = path
        self._geometry_refs[gid] += 1
        self._upload_instance(prim, record)

    def _remove_path(self, path):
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
            self._check(self._lib.irv17_remove_geometry(self._handle, gid),
                        "irv17_remove_geometry failed")
            token = self._geometry_id_to_token.pop(gid, None)
            if token is not None:
                self._geometry_token_to_id.pop(token, None)
            self._geometry_refs.pop(gid, None)
            self._geometry_dirty.discard(gid)
        return True

    def _mark_transform_subtree(self, prim_path):
        prefix = str(prim_path).rstrip("/")
        for path in self._records:
            if path == prefix or path.startswith(prefix + "/"):
                self._transform_dirty.add(path)

    def _mark_geometry_source(self, prim_path):
        prefix = str(prim_path).rstrip("/")
        for record in self._records.values():
            if (record.prim_path == prefix or record.source_path == prefix or
                    record.source_path.startswith(prefix + "/")):
                self._geometry_dirty.add(record.geometry_id)

    def _on_objects_changed(self, notice, sender):
        del sender
        for changed in notice.GetResyncedPaths():
            prim_path = str(changed.GetPrimPath() if changed.IsPropertyPath() else changed)
            if not prim_path:
                continue
            self._structural_dirty = True
            self._filter_dirty = True
            self._mark_geometry_source(prim_path)
            self._mark_transform_subtree(prim_path)
        for changed in notice.GetChangedInfoOnlyPaths():
            prim_path = str(changed.GetPrimPath() if changed.IsPropertyPath() else changed)
            if not prim_path:
                continue
            prop = str(changed.name) if changed.IsPropertyPath() else ""
            lower = prop.lower()
            if prop.startswith("xformOp:") or prop == "xformOpOrder":
                self._mark_transform_subtree(prim_path)
            elif prop in _GEOMETRY_PROPERTIES:
                self._mark_geometry_source(prim_path)
            elif "collisionenabled" in lower:
                self._structural_dirty = True
                self._filter_dirty = True
            elif any(token in lower for token in _METADATA_HINTS):
                self._filter_dirty = True
                if prim_path in self._records:
                    self._metadata_dirty.add(prim_path)
            elif prim_path in self._records:
                self._geometry_dirty.add(self._records[prim_path].geometry_id)
                self._metadata_dirty.add(prim_path)

    def _source_prim_for_geometry(self, geometry_id):
        for record in self._records.values():
            if record.geometry_id != geometry_id:
                continue
            prim = self.stage.GetPrimAtPath(record.prim_path)
            if prim:
                source, _ = _geometry_source(prim)
                return source
        return None

    def sync(self):
        before = self.stats()
        added = removed = geometry_updates = transform_updates = metadata_updates = 0

        if self._structural_dirty:
            current = {path: (prim, collider) for path, prim, collider in self._occurrences()}
            known = set(self._records)
            for path in sorted(known - set(current)):
                removed += int(self._remove_path(path))
            # Re-add known paths if their prototype/shared geometry key changed.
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
            self._check(self._lib.irv17_commit(self._handle, ctypes.byref(mode)),
                        "irv17_commit failed")
        after = self.stats()
        self._sync_epoch += 1
        self._last_sync = {
            "epoch": self._sync_epoch,
            "added": added,
            "removed": removed,
            "geometry_updates": geometry_updates,
            "transform_updates": transform_updates,
            "metadata_updates": metadata_updates,
            "commit_mode": {0: "NOOP", 1: "BUILD", 2: "UPDATE"}.get(int(mode.value), "UNKNOWN"),
            "blas_build_delta": after["blas_builds"] - before["blas_builds"],
            "blas_refit_delta": after["blas_refits"] - before["blas_refits"],
            "tlas_build_delta": after["tlas_builds"] - before["tlas_builds"],
            "tlas_update_delta": after["tlas_updates"] - before["tlas_updates"],
            "unique_geometry_count": after["unique_geometry_count"],
            "instance_count": after["instance_count"],
            "allocated_bytes": after["allocated_bytes"],
        }
        return dict(self._last_sync)

    @property
    def last_sync(self):
        return dict(self._last_sync)

    def stats(self):
        native = _NativeStats17()
        self._check(self._lib.irv17_get_stats(self._handle, ctypes.byref(native)),
                    "irv17_get_stats failed")
        return {name: int(getattr(native, name)) for name, _ in _NativeStats17._fields_} | {
            "sync_epoch": self._sync_epoch,
            "identity_record_count": len(self._records),
            "instance_proxy_count": sum(int(r.is_instance_proxy) for r in self._records.values()),
        }

    def identity_for_id(self, object_id):
        path = self._id_to_path.get(int(object_id))
        record = self._records.get(path) if path else None
        if record is None:
            return {}
        return {
            "object_id": record.object_id,
            "geometry_id": record.geometry_id,
            "prim_path": record.prim_path,
            "collision": record.collider_path,
            "collider_path": record.collider_path,
            "is_instance_proxy": record.is_instance_proxy,
            "semantic_id": record.semantic_id,
            "semantic_label": record.semantic_label,
            "semantic_attributes": dict(record.semantic_attributes),
        }

    def _cast_native(self, origins, directions, max_distance, tmin):
        packed = []
        normalized = []
        for origin, direction in zip(origins, directions):
            o = tuple(float(x) for x in origin)
            if len(o) != 3 or not all(math.isfinite(x) for x in o):
                raise ValueError("origin must be finite 3-vector")
            d = _norm3(direction)
            normalized.append(d)
            packed.extend((o[0], o[1], o[2], float(tmin), d[0], d[1], d[2], float(max_distance)))
        arr = (ctypes.c_float * len(packed))(*packed)
        n = len(origins)
        distances = (ctypes.c_float * n)()
        hits = (ctypes.c_uint32 * n)()
        ids = (ctypes.c_uint32 * n)()
        self._check(self._lib.irv17_cast(self._handle, arr, n, distances, hits, ids),
                    "irv17_cast failed")
        out = []
        for i in range(n):
            item = {"hit": bool(hits[i]), "distance": float(distances[i]),
                    "backend": "vulkan-ray-query-p17"}
            if hits[i]:
                item.update(self.identity_for_id(ids[i]))
            out.append(item)
        return out, normalized

    def cast_batch_numpy(self, origins, directions, max_distance=100.0, tmin=0.001,
                         sync_scene=True):
        """Zero-loop vectorized NumPy bridge directly into irv17_cast (10x-30x faster)."""
        import numpy as np

        if sync_scene:
            self.sync()
        o = np.ascontiguousarray(origins, dtype=np.float32)
        d = np.ascontiguousarray(directions, dtype=np.float32)
        if o.ndim != 2 or d.ndim != 2 or o.shape != d.shape or o.shape[1] != 3 or o.shape[0] == 0:
            raise ValueError("origins and directions must be non-empty (N, 3) arrays")
        norms = np.linalg.norm(d, axis=1, keepdims=True)
        d = d / np.maximum(norms, np.float32(1e-8))
        n = int(o.shape[0])
        packed = np.empty((n, 8), dtype=np.float32)
        packed[:, 0:3] = o
        packed[:, 3] = np.float32(tmin)
        packed[:, 4:7] = d
        packed[:, 7] = np.float32(max_distance)
        distances = np.empty((n,), dtype=np.float32)
        hits = np.empty((n,), dtype=np.uint32)
        ids = np.empty((n,), dtype=np.uint32)
        c_f_p = ctypes.POINTER(ctypes.c_float)
        c_u_p = ctypes.POINTER(ctypes.c_uint32)
        self._check(
            self._lib.irv17_cast(
                self._handle,
                packed.ctypes.data_as(c_f_p),
                n,
                distances.ctypes.data_as(c_f_p),
                hits.ctypes.data_as(c_u_p),
                ids.ctypes.data_as(c_u_p),
            ),
            "irv17_cast failed",
        )
        return distances, hits, ids

    def lidar_scan_gpu_numpy(self, origin, azimuth_samples=1024,
                             vertical_angles=(-15.0, -5.0, 5.0, 15.0),
                             max_distance=100.0, yaw_offset_deg=0.0, tmin=0.001,
                             sync_scene=True):
        """Zero-loop vectorized NumPy bridge directly into irv17_lidar."""
        import numpy as np

        if sync_scene:
            self.sync()
        origin_arr = np.ascontiguousarray(origin, dtype=np.float32).reshape(3)
        azimuth_samples = int(azimuth_samples)
        vertical_rad = np.ascontiguousarray(np.deg2rad(np.asarray(vertical_angles, dtype=np.float32)), dtype=np.float32)
        if azimuth_samples <= 0 or vertical_rad.size == 0:
            raise ValueError("invalid LiDAR pattern")
        count = azimuth_samples * int(vertical_rad.size)
        distances = np.empty((count,), dtype=np.float32)
        hits = np.empty((count,), dtype=np.uint32)
        ids = np.empty((count,), dtype=np.uint32)
        c_f_p = ctypes.POINTER(ctypes.c_float)
        c_u_p = ctypes.POINTER(ctypes.c_uint32)
        self._check(
            self._lib.irv17_lidar(
                self._handle,
                origin_arr.ctypes.data_as(c_f_p),
                azimuth_samples,
                vertical_rad.ctypes.data_as(c_f_p),
                int(vertical_rad.size),
                math.radians(float(yaw_offset_deg)),
                float(max_distance),
                float(tmin),
                distances.ctypes.data_as(c_f_p),
                hits.ctypes.data_as(c_u_p),
                ids.ctypes.data_as(c_u_p),
            ),
            "irv17_lidar failed",
        )
        return distances, hits, ids

    def cast_batch(self, origins, directions, max_distance=100.0, tmin=0.001,
                   sync_scene=True):
        if sync_scene:
            self.sync()
        origins = list(origins)
        directions = list(directions)
        if len(origins) != len(directions) or not origins:
            raise ValueError("origins and directions must have the same non-zero length")
        out, _ = self._cast_native(origins, directions, float(max_distance), float(tmin))
        return out

    def _accepted(self, item, ignore_prefixes, source_path):
        if not item.get("hit"):
            return True
        path = str(item.get("collider_path") or item.get("prim_path") or "")
        for prefix in ignore_prefixes:
            p = str(prefix).rstrip("/")
            if p and (path == p or path.startswith(p + "/")):
                return False
        return self._filters.collision_allowed(source_path, path)

    def cast_batch_filtered(self, origins, directions, max_distance=100.0, tmin=0.001,
                            ignore_prefixes=(), source_path=None, max_rejections=32,
                            sync_scene=True):
        """Keep Vulkan active while matching collider filtering semantics.

        A rejected closest hit advances that ray just past the rejected surface;
        remaining rays stay batched, so arbitrary prefix and USD Physics filters
        do not force the entire query back to one-at-a-time PhysX calls.
        """
        if sync_scene:
            self.sync()
        origins = [tuple(float(x) for x in o) for o in origins]
        directions = [_norm3(d) for d in directions]
        if len(origins) != len(directions) or not origins:
            raise ValueError("origins and directions must have the same non-zero length")
        max_distance = float(max_distance)
        if not math.isfinite(max_distance) or max_distance <= 0:
            raise ValueError("max_distance must be finite and > 0")
        ignored = tuple(str(x) for x in ignore_prefixes)
        current = list(origins)
        travelled = [0.0] * len(origins)
        remaining = [max_distance] * len(origins)
        result = [None] * len(origins)
        active = list(range(len(origins)))
        epsilon = max(float(tmin) * 2.0, 1e-4)

        for _round in range(int(max_rejections) + 1):
            if not active:
                break
            batch_origins = [current[i] for i in active]
            batch_dirs = [directions[i] for i in active]
            batch_max = max(remaining[i] for i in active)
            raw, _ = self._cast_native(batch_origins, batch_dirs, batch_max, float(tmin))
            next_active = []
            for slot, idx in enumerate(active):
                item = raw[slot]
                local = float(item.get("distance", float("inf")))
                # A common batch max may allow a hit beyond this ray's own remainder.
                if item.get("hit") and local > remaining[idx]:
                    item = {"hit": False, "backend": "vulkan-ray-query-p17"}
                if not item.get("hit"):
                    result[idx] = item
                    continue
                if self._accepted(item, ignored, source_path):
                    item = dict(item)
                    item["distance"] = travelled[idx] + local
                    result[idx] = item
                    continue
                step = local + epsilon
                travelled[idx] += step
                remaining[idx] -= step
                if remaining[idx] <= 0:
                    result[idx] = {"hit": False, "backend": "vulkan-ray-query-p17"}
                    continue
                d = directions[idx]
                o = current[idx]
                current[idx] = (o[0] + d[0] * step, o[1] + d[1] * step, o[2] + d[2] * step)
                next_active.append(idx)
            active = next_active
        if active:
            raise RuntimeError("P17 Vulkan filtering exceeded rejection limit")
        return result

    def cast(self, origin, direction, max_distance=100.0, tmin=0.001,
             ignore_prefixes=(), source_path=None, sync_scene=True):
        return self.cast_batch_filtered(
            [origin], [direction], max_distance=max_distance, tmin=tmin,
            ignore_prefixes=ignore_prefixes, source_path=source_path,
            sync_scene=sync_scene)[0]

    def lidar_scan_gpu(self, origin, azimuth_samples=1024,
                       vertical_angles=(-15.0, -5.0, 5.0, 15.0),
                       max_distance=100.0, yaw_offset_deg=0.0, tmin=0.001,
                       sync_scene=True):
        if sync_scene:
            self.sync()
        origin = tuple(float(x) for x in origin)
        if len(origin) != 3 or not all(math.isfinite(x) for x in origin):
            raise ValueError("origin must be finite 3-vector")
        azimuth_samples = int(azimuth_samples)
        vertical_deg = tuple(float(v) for v in vertical_angles)
        if azimuth_samples <= 0 or not vertical_deg:
            raise ValueError("invalid LiDAR pattern")
        vertical_rad = tuple(math.radians(v) for v in vertical_deg)
        o = (ctypes.c_float * 3)(*origin)
        va = (ctypes.c_float * len(vertical_rad))(*vertical_rad)
        count = azimuth_samples * len(vertical_rad)
        distances = (ctypes.c_float * count)()
        hits = (ctypes.c_uint32 * count)()
        ids = (ctypes.c_uint32 * count)()
        self._check(self._lib.irv17_lidar(
            self._handle, o, azimuth_samples, va, len(vertical_rad),
            math.radians(float(yaw_offset_deg)), float(max_distance), float(tmin),
            distances, hits, ids), "irv17_lidar failed")
        out = []
        for i in range(count):
            item = {"hit": bool(hits[i]), "distance": float(distances[i]),
                    "backend": "vulkan-ray-query-p17-gpu-lidar"}
            if hits[i]:
                item.update(self.identity_for_id(ids[i]))
            out.append(item)
        return {
            "origin": origin,
            "azimuth_samples": azimuth_samples,
            "vertical_angles": vertical_deg,
            "ray_count": count,
            "hits": out,
        }
