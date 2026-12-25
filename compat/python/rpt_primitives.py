# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Single-authority primitives for the Radeon Vulkan PathTracer C ABI.

Canonical, dependency-light source of truth (only `ctypes` + `numpy`) for everything
that used to be copy-pasted into the probe/training scripts and the SDG overlay:

  - `RptMeshDesc` / `RptMaterialDesc` / `RptLightDesc`: exact ctypes mirrors of
    `plugins/hdRadeonPathTracer/radeon_pathtracer_capi.h` (C ABI v5).
  - `bind_rpt_core_api(lib)`: `argtypes`/`restype` binding for
    `libradeon_pathtracer_engine.so` entry points.
  - Scene authoring helpers: `make_material`, `make_quad`, `make_sphere`, `make_box`,
    `make_camera_matrices`.
  - Procedural unit primitives: `unit_cube_mesh`, `unit_sphere_mesh`,
    `unit_cylinder_mesh`, `unit_cone_mesh`, `unit_plane_mesh`.

Mesh builders keep the exact vertex/normal/UV/index conventions that the shaders and
USD adapters already depend on: `(positions[f32, (N,3)], normals[f32, (N,3)],
uvs[f32, (N,2)], indices[u32, (M,)])`, unit primitives centered on their pivot, and the
historical cache identity (repeat calls return the same cached arrays).

Consumers: `scripts/probe-pathtracer-v8-rtxrt2.py`,
`scripts/train-radeon-neural-denoiser.py`, `compat/python/isaac_radeon_rtx_sdg.py`.
"""

from __future__ import annotations

import ctypes
import math

import numpy as np

__all__ = [
    "RPT_ABI_VERSION",
    "RptMeshDesc",
    "RptMaterialDesc",
    "RptLightDesc",
    "bind_rpt_core_api",
    "make_material",
    "make_quad",
    "make_sphere",
    "make_box",
    "make_camera_matrices",
    "unit_cube_mesh",
    "unit_sphere_mesh",
    "unit_cylinder_mesh",
    "unit_cone_mesh",
    "unit_plane_mesh",
]

RPT_ABI_VERSION = 5

# ── C ABI struct mirrors (`radeon_pathtracer_capi.h`) ───────────────────────

class RptMeshDesc(ctypes.Structure):
    _fields_ = [
        ("geometry_key", ctypes.c_uint64),
        ("positions", ctypes.POINTER(ctypes.c_float)),
        ("normals", ctypes.POINTER(ctypes.c_float)),
        ("uvs", ctypes.POINTER(ctypes.c_float)),
        ("uvs1", ctypes.POINTER(ctypes.c_float)),
        ("display_colors", ctypes.POINTER(ctypes.c_float)),
        ("num_verts", ctypes.c_uint32),
        ("indices", ctypes.POINTER(ctypes.c_uint32)),
        ("num_indices", ctypes.c_uint32),
        ("material_id", ctypes.c_uint32),
        ("material_bound", ctypes.c_int32),
        ("prim_id", ctypes.c_int32),
        ("instance_id", ctypes.c_int32),
        ("transform", ctypes.c_float * 12),
    ]


class RptMaterialDesc(ctypes.Structure):
    _fields_ = [
        ("albedo", ctypes.c_float * 3),
        ("metallic", ctypes.c_float),
        ("roughness", ctypes.c_float),
        ("ior", ctypes.c_float),
        ("transmission", ctypes.c_float),
        ("clearcoat", ctypes.c_float),
        ("emissive", ctypes.c_float * 3),
        ("emissive_strength", ctypes.c_float),
        ("tex_ids", ctypes.c_int32 * 4),
        ("opacity_tex_id", ctypes.c_int32),
        ("emissive_tex_id", ctypes.c_int32),
        ("ao_tex_id", ctypes.c_int32),
        ("opacity_flags", ctypes.c_uint32),
        ("opacity_const", ctypes.c_float),
        ("opacity_threshold", ctypes.c_float),
        ("bump_factor", ctypes.c_float),
        ("ao_strength", ctypes.c_float),
    ]


class RptLightDesc(ctypes.Structure):
    _fields_ = [
        ("pos_dir", ctypes.c_float * 3),
        ("type", ctypes.c_float),
        ("color", ctypes.c_float * 3),
        ("intensity", ctypes.c_float),
        ("size_params", ctypes.c_float * 4),
        ("right_vec", ctypes.c_float * 4),
        ("up_vec", ctypes.c_float * 4),
    ]


# ── C ABI function signatures ───────────────────────────────────────────────

_F32P = ctypes.POINTER(ctypes.c_float)
_U32P = ctypes.POINTER(ctypes.c_uint32)
_U8P = ctypes.POINTER(ctypes.c_uint8)
_I32P = ctypes.POINTER(ctypes.c_int32)

_CORE_SIGNATURES: dict[str, tuple[list, object]] = {
    "rpt_abi_version": ([], ctypes.c_uint32),
    "rpt_struct_sizes": (
        [ctypes.POINTER(ctypes.c_uint64)] * 3,
        ctypes.c_int,
    ),
    "rpt_create": ([ctypes.c_char_p] * 4, ctypes.c_void_p),
    "rpt_destroy": ([ctypes.c_void_p], None),
    "rpt_device_name": ([ctypes.c_void_p], ctypes.c_char_p),
    "rpt_device_pci_bus_id": ([ctypes.c_void_p], ctypes.c_char_p),
    "rpt_upload_scene": (
        [
            ctypes.c_void_p,
            ctypes.c_uint32, ctypes.POINTER(RptMeshDesc),
            ctypes.c_uint32, ctypes.POINTER(RptMaterialDesc),
            ctypes.c_uint32, ctypes.POINTER(RptLightDesc),
            _F32P,
        ],
        ctypes.c_int,
    ),
    "rpt_update_transforms": ([ctypes.c_void_p, _F32P, ctypes.c_uint32], ctypes.c_int),
    "rpt_update_materials": (
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(RptMaterialDesc)],
        ctypes.c_int,
    ),
    "rpt_update_lights": (
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(RptLightDesc), _F32P, ctypes.c_float],
        ctypes.c_int,
    ),
    "rpt_set_render_scale": ([ctypes.c_void_p, ctypes.c_float], ctypes.c_int),
    "rpt_reset_accumulation": ([ctypes.c_void_p, ctypes.c_int], None),
    "rpt_render_frame": (
        [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            _F32P, _F32P, _F32P,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ],
        ctypes.c_int,
    ),
    "rpt_render_frame_aovs": (
        [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            _F32P, _F32P, _F32P,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            _U8P, _F32P, _F32P, _I32P, _I32P,
        ],
        ctypes.c_int,
    ),
    "rpt_get_stats": (
        [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            _U32P,
        ],
        ctypes.c_int,
    ),
    "rpt_get_stats_v2": (
        [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            _U32P,
            _F32P,
            _I32P,
        ],
        ctypes.c_int,
    ),
}


def bind_rpt_core_api(lib: ctypes.CDLL) -> set[str]:
    """Bind `argtypes`/`restype` on `lib` for every known PathTracer engine entry point.

    Symbols absent from an older engine build are skipped instead of raising, so a probe
    can still run against a reduced `.so`. Returns the set of names actually bound.
    """
    bound: set[str] = set()
    for name, (argtypes, restype) in _CORE_SIGNATURES.items():
        fn = getattr(lib, name, None)
        if fn is None:
            continue
        fn.argtypes = list(argtypes)
        fn.restype = restype
        bound.add(name)
    return bound


# ── Scene authoring helpers ─────────────────────────────────────────────────

def make_material(rgb, rough=0.7, metal=0.0, trans=0.0, ior=1.5, coat=0.0, emissive=(0, 0, 0), estr=0.0) -> RptMaterialDesc:
    """Build an untextured `RptMaterialDesc` (all texture slots disabled)."""
    m = RptMaterialDesc()
    m.albedo[:] = rgb
    m.metallic = metal
    m.roughness = rough
    m.ior = ior
    m.transmission = trans
    m.clearcoat = coat
    m.emissive[:] = emissive
    m.emissive_strength = estr
    m.opacity_const = 1.0
    m.tex_ids[:] = [-1, -1, -1, -1]
    m.opacity_tex_id = -1
    m.emissive_tex_id = -1
    m.ao_tex_id = -1
    return m


def make_quad(p0, p1, p2, p3, n) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single flat quad from 4 corner positions with a constant normal."""
    return (
        np.array([p0, p1, p2, p3], np.float32),
        np.array([n, n, n, n], np.float32),
        np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32),
        np.array([0, 1, 2, 0, 2, 3], np.uint32),
    )


def make_sphere(cx, cy, cz, r, segs=24, rings=16) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """UV sphere with analytic normals, Y-up poles."""
    verts, norms, uvs, idx = [], [], [], []
    for j in range(rings + 1):
        theta = (j / rings) * math.pi
        for i in range(segs + 1):
            phi = (i / segs) * 2.0 * math.pi
            nx, ny, nz = math.sin(theta) * math.cos(phi), math.cos(theta), math.sin(theta) * math.sin(phi)
            verts.append([cx + r * nx, cy + r * ny, cz + r * nz])
            norms.append([nx, ny, nz])
            uvs.append([i / segs, j / rings])
    for j in range(rings):
        for i in range(segs):
            a = j * (segs + 1) + i
            b = a + 1
            c = a + (segs + 1)
            d = c + 1
            idx.extend([a, b, d, a, d, c])
    return (
        np.array(verts, np.float32),
        np.array(norms, np.float32),
        np.array(uvs, np.float32),
        np.array(idx, np.uint32),
    )


def make_box(cx, cy, cz, sx, sy, sz) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Axis-aligned box: 24 flat-shaded vertices, outward normals, per-face UVs."""
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    faces = [
        ([cx - hx, cy - hy, cz + hz], [cx + hx, cy - hy, cz + hz], [cx + hx, cy + hy, cz + hz], [cx - hx, cy + hy, cz + hz], [0, 0, 1]),
        ([cx + hx, cy - hy, cz - hz], [cx - hx, cy - hy, cz - hz], [cx - hx, cy + hy, cz - hz], [cx + hx, cy + hy, cz - hz], [0, 0, -1]),
        ([cx - hx, cy - hy, cz - hz], [cx - hx, cy - hy, cz + hz], [cx - hx, cy + hy, cz + hz], [cx - hx, cy + hy, cz - hz], [-1, 0, 0]),
        ([cx + hx, cy - hy, cz + hz], [cx + hx, cy - hy, cz - hz], [cx + hx, cy + hy, cz - hz], [cx + hx, cy + hy, cz + hz], [1, 0, 0]),
        ([cx - hx, cy + hy, cz + hz], [cx + hx, cy + hy, cz + hz], [cx + hx, cy + hy, cz - hz], [cx - hx, cy + hy, cz - hz], [0, 1, 0]),
        ([cx - hx, cy - hy, cz - hz], [cx + hx, cy - hy, cz - hz], [cx + hx, cy - hy, cz + hz], [cx - hx, cy - hy, cz + hz], [0, -1, 0]),
    ]
    vs, ns, uvs, idxs = [], [], [], []
    for k, (p0, p1, p2, p3, n) in enumerate(faces):
        vs.extend([p0, p1, p2, p3])
        ns.extend([n, n, n, n])
        uvs.extend([[0, 0], [1, 0], [1, 1], [0, 1]])
        b = k * 4
        idxs.extend([b, b + 1, b + 2, b, b + 2, b + 3])
    return (
        np.array(vs, np.float32),
        np.array(ns, np.float32),
        np.array(uvs, np.float32),
        np.array(idxs, np.uint32),
    )


def make_camera_matrices(
    width: int,
    height: int,
    eye,
    target,
    up=(0.0, 1.0, 0.0),
    *,
    fovy_deg: float = 48.0,
    near: float = 0.05,
    far: float = 100.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(inv_view16, inv_proj16, view_proj16)` row-major float32 for the GLSL camera uniforms.

    Right-handed Y-up look-at plus a standard GL perspective projection (`fovy_deg`, `near`,
    `far`), each already transposed so the shaders can use `mat4 * vec4` column-vector math.
    """
    eye_v = np.array(eye, np.float64)
    tgt_v = np.array(target, np.float64)
    up_v = np.array(up, np.float64)
    fwd = tgt_v - eye_v
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up_v)
    right /= np.linalg.norm(right)
    tu = np.cross(right, fwd)
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, 0] = right
    c2w[:3, 1] = tu
    c2w[:3, 2] = -fwd
    c2w[:3, 3] = eye_v
    w2c = np.linalg.inv(c2w)
    t = 1.0 / math.tan(math.radians(fovy_deg) * 0.5)
    proj = np.zeros((4, 4), dtype=np.float64)
    proj[0, 0] = t / (width / height)
    proj[1, 1] = t
    proj[2, 2] = -(far + near) / (far - near)
    proj[2, 3] = -(2.0 * far * near) / (far - near)
    proj[3, 2] = -1.0
    return (
        np.ascontiguousarray(c2w.T, dtype=np.float32),
        np.ascontiguousarray(np.linalg.inv(proj).T, dtype=np.float32),
        np.ascontiguousarray((proj @ w2c).T, dtype=np.float32),
    )


# ── Unit primitive mesh builders (cached; shared by the SDG USD overlay) ────

_PRIM_MESH_CACHE: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def unit_cube_mesh() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if "cube" in _PRIM_MESH_CACHE:
        return _PRIM_MESH_CACHE["cube"]
    # 24 vertices (6 flat faces with outward normals & UVs)
    faces = [
        ((0, 0, 1), [(-0.5, -0.5, 0.5), (0.5, -0.5, 0.5), (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5)]),
        ((0, 0, -1), [(0.5, -0.5, -0.5), (-0.5, -0.5, -0.5), (-0.5, 0.5, -0.5), (0.5, 0.5, -0.5)]),
        ((1, 0, 0), [(0.5, -0.5, 0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (0.5, 0.5, 0.5)]),
        ((-1, 0, 0), [(-0.5, -0.5, -0.5), (-0.5, -0.5, 0.5), (-0.5, 0.5, 0.5), (-0.5, 0.5, -0.5)]),
        ((0, 1, 0), [(-0.5, 0.5, 0.5), (0.5, 0.5, 0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5)]),
        ((0, -1, 0), [(-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, -0.5, 0.5), (-0.5, -0.5, 0.5)]),
    ]
    pos, nrm, uvs, idx = [], [], [], []
    for n, quad in faces:
        base = len(pos)
        for p, uv in zip(quad, [(0, 0), (1, 0), (1, 1), (0, 1)]):
            pos.append(p)
            nrm.append(n)
            uvs.append(uv)
        idx.extend([base, base + 1, base + 2, base, base + 2, base + 3])
    out = (
        np.asarray(pos, dtype=np.float32),
        np.asarray(nrm, dtype=np.float32),
        np.asarray(uvs, dtype=np.float32),
        np.asarray(idx, dtype=np.uint32),
    )
    _PRIM_MESH_CACHE["cube"] = out
    return out


def unit_sphere_mesh(stacks: int = 16, slices: int = 24) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if "sphere" in _PRIM_MESH_CACHE:
        return _PRIM_MESH_CACHE["sphere"]
    pos, nrm, uvs, idx = [], [], [], []
    for i in range(stacks + 1):
        v = i / stacks
        phi = v * math.pi
        sp, cp = math.sin(phi), math.cos(phi)
        for j in range(slices + 1):
            u = j / slices
            theta = u * 2.0 * math.pi
            nx, ny, nz = sp * math.cos(theta), sp * math.sin(theta), cp
            pos.append((nx, ny, nz))
            nrm.append((nx, ny, nz))
            uvs.append((u, v))
    stride = slices + 1
    for i in range(stacks):
        for j in range(slices):
            a = i * stride + j
            b = a + stride
            idx.extend([a, b, a + 1, a + 1, b, b + 1])
    out = (
        np.asarray(pos, dtype=np.float32),
        np.asarray(nrm, dtype=np.float32),
        np.asarray(uvs, dtype=np.float32),
        np.asarray(idx, dtype=np.uint32),
    )
    _PRIM_MESH_CACHE["sphere"] = out
    return out


def unit_cylinder_mesh(slices: int = 24) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if "cylinder" in _PRIM_MESH_CACHE:
        return _PRIM_MESH_CACHE["cylinder"]
    pos, nrm, uvs, idx = [], [], [], []
    for j in range(slices + 1):
        u = j / slices
        th = u * 2.0 * math.pi
        cx, cy = math.cos(th), math.sin(th)
        pos.append((cx, cy, -0.5))
        nrm.append((cx, cy, 0.0))
        uvs.append((u, 0.0))
        pos.append((cx, cy, 0.5))
        nrm.append((cx, cy, 0.0))
        uvs.append((u, 1.0))
    for j in range(slices):
        a = j * 2
        idx.extend([a, a + 2, a + 1, a + 1, a + 2, a + 3])
    # Top and bottom caps
    for z, nz, rev in ((0.5, 1.0, False), (-0.5, -1.0, True)):
        center = len(pos)
        pos.append((0.0, 0.0, z))
        nrm.append((0.0, 0.0, nz))
        uvs.append((0.5, 0.5))
        ring = len(pos)
        for j in range(slices + 1):
            th = (j / slices) * 2.0 * math.pi
            cx, cy = math.cos(th), math.sin(th)
            pos.append((cx, cy, z))
            nrm.append((0.0, 0.0, nz))
            uvs.append((0.5 + 0.5 * cx, 0.5 + 0.5 * cy))
        for j in range(slices):
            if rev:
                idx.extend([center, ring + j + 1, ring + j])
            else:
                idx.extend([center, ring + j, ring + j + 1])
    out = (
        np.asarray(pos, dtype=np.float32),
        np.asarray(nrm, dtype=np.float32),
        np.asarray(uvs, dtype=np.float32),
        np.asarray(idx, dtype=np.uint32),
    )
    _PRIM_MESH_CACHE["cylinder"] = out
    return out


def unit_cone_mesh(slices: int = 24) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if "cone" in _PRIM_MESH_CACHE:
        return _PRIM_MESH_CACHE["cone"]
    pos, nrm, uvs, idx = [], [], [], []
    apex = (0.0, 0.0, 0.5)
    inv_l = 1.0 / math.sqrt(2.0)
    for j in range(slices):
        th0 = (j / slices) * 2.0 * math.pi
        th1 = ((j + 1) / slices) * 2.0 * math.pi
        thm = 0.5 * (th0 + th1)
        base = len(pos)
        n = (math.cos(thm) * inv_l, math.sin(thm) * inv_l, inv_l)
        pos.extend([(math.cos(th0), math.sin(th0), -0.5), (math.cos(th1), math.sin(th1), -0.5), apex])
        nrm.extend([n, n, n])
        uvs.extend([(j / slices, 0.0), ((j + 1) / slices, 0.0), ((j + 0.5) / slices, 1.0)])
        idx.extend([base, base + 1, base + 2])
    center = len(pos)
    pos.append((0.0, 0.0, -0.5))
    nrm.append((0.0, 0.0, -1.0))
    uvs.append((0.5, 0.5))
    ring = len(pos)
    for j in range(slices + 1):
        th = (j / slices) * 2.0 * math.pi
        pos.append((math.cos(th), math.sin(th), -0.5))
        nrm.append((0.0, 0.0, -1.0))
        uvs.append((0.5 + 0.5 * math.cos(th), 0.5 + 0.5 * math.sin(th)))
    for j in range(slices):
        idx.extend([center, ring + j + 1, ring + j])
    out = (
        np.asarray(pos, dtype=np.float32),
        np.asarray(nrm, dtype=np.float32),
        np.asarray(uvs, dtype=np.float32),
        np.asarray(idx, dtype=np.uint32),
    )
    _PRIM_MESH_CACHE["cone"] = out
    return out


def unit_plane_mesh() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if "plane" in _PRIM_MESH_CACHE:
        return _PRIM_MESH_CACHE["plane"]
    pos = np.array([[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [-0.5, 0.5, 0.0]], dtype=np.float32)
    nrm = np.array([[0.0, 0.0, 1.0]] * 4, dtype=np.float32)
    uvs = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    out = (pos, nrm, uvs, idx)
    _PRIM_MESH_CACHE["plane"] = out
    return out
