# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Procedural geometry primitives and camera matrix math for the Radeon path tracer.

Pure `numpy` + `math`: no USD, no Kit, no engine handle. Kept separate from
`compat.isaaclab_radeon_renderer` so the mesh builders and the GLSL camera math can be
reused (probes, tests, SDG overlays) without dragging in the renderer class body.

Conventions (unchanged, they are part of the C ABI / shader contract):

  - builders return `(positions[f32, (N, 3)], normals[f32, (N, 3)], uvs[f32, (N, 2)],
    indices[u32, (M,)])`, wound counter-clockwise and centred on their pivot;
  - `_build_unit_box` / `_build_unit_plane` span [-1, 1], `_build_unit_sphere` is radius 1;
  - `_build_cylinder` / `_build_capsule` / `_build_cone` are Z-aligned and take physical
    `radius` / `half_height`;
  - camera matrices are column-major GLSL `float32[16]` in Isaac Lab's world convention
    (+X forward, +Z up) converted to OpenGL (-Z forward, +Y up).

`compat.isaaclab_radeon_renderer` re-exports every name below at module level.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = [
    "_build_capsule",
    "_build_cone",
    "_build_cylinder",
    "_build_unit_box",
    "_build_unit_plane",
    "_build_unit_sphere",
    "build_camera_matrices_glsl",
    "build_camera_matrices_glsl_batch",
    "quat_mul_xyzw",
    "quat_xyzw_to_rotmat",
]


# ── Pure-NumPy Geometry Primitives (matching Newton GeoType local conventions) ──

def _build_unit_box() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unit box [-1, 1]^3 with crisp flat face normals and [0, 1] UVs."""
    faces = [
        ((0, 0, 1), [(-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]),
        ((0, 0, -1), [(1, -1, -1), (-1, -1, -1), (-1, 1, -1), (1, 1, -1)]),
        ((1, 0, 0), [(1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1)]),
        ((-1, 0, 0), [(-1, 1, -1), (-1, -1, -1), (-1, -1, 1), (-1, 1, 1)]),
        ((0, 1, 0), [(1, 1, -1), (-1, 1, -1), (-1, 1, 1), (1, 1, 1)]),
        ((0, -1, 0), [(-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1)]),
    ]
    pos, nrm, uvs, idx = [], [], [], []
    uv_quad = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    for fi, (n, corners) in enumerate(faces):
        base = fi * 4
        for ci, c in enumerate(corners):
            pos.append(c)
            nrm.append(n)
            uvs.append(uv_quad[ci])
        idx.extend([base, base + 1, base + 2, base, base + 2, base + 3])
    return (
        np.asarray(pos, dtype=np.float32),
        np.asarray(nrm, dtype=np.float32),
        np.asarray(uvs, dtype=np.float32),
        np.asarray(idx, dtype=np.uint32),
    )


def _build_unit_plane(uv_repeat: float = 20.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unit plane [-1, 1]^2 at z=0 with normal +Z."""
    pos = np.array(
        [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]],
        dtype=np.float32,
    )
    nrm = np.array([[0.0, 0.0, 1.0]] * 4, dtype=np.float32)
    uvs = np.array(
        [[0.0, 0.0], [uv_repeat, 0.0], [uv_repeat, uv_repeat], [0.0, uv_repeat]],
        dtype=np.float32,
    )
    idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    return pos, nrm, uvs, idx


def _build_unit_sphere(slices: int = 24, stacks: int = 16) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unit sphere of radius 1 centered at origin."""
    pos, nrm, uvs, idx = [], [], [], []
    for st in range(stacks + 1):
        v = st / stacks
        phi = math.pi * v
        sin_p, cos_p = math.sin(phi), math.cos(phi)
        for sl in range(slices + 1):
            u = sl / slices
            theta = 2.0 * math.pi * u
            x = sin_p * math.cos(theta)
            y = sin_p * math.sin(theta)
            z = cos_p
            pos.append((x, y, z))
            nrm.append((x, y, z))
            uvs.append((u, v))
    stride = slices + 1
    for st in range(stacks):
        for sl in range(slices):
            a = st * stride + sl
            b = a + stride
            idx.extend([a, b, a + 1, a + 1, b, b + 1])
    return (
        np.asarray(pos, dtype=np.float32),
        np.asarray(nrm, dtype=np.float32),
        np.asarray(uvs, dtype=np.float32),
        np.asarray(idx, dtype=np.uint32),
    )


def _build_cylinder(radius: float, half_height: float, slices: int = 24) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Z-aligned cylinder with radius `radius` and z in [-half_height, +half_height]."""
    pos, nrm, uvs, idx = [], [], [], []
    # Side wall
    for i in range(slices + 1):
        u = i / slices
        ang = 2.0 * math.pi * u
        ca, sa = math.cos(ang), math.sin(ang)
        pos.append((radius * ca, radius * sa, -half_height))
        nrm.append((ca, sa, 0.0))
        uvs.append((u, 0.0))
        pos.append((radius * ca, radius * sa, half_height))
        nrm.append((ca, sa, 0.0))
        uvs.append((u, 1.0))
    for i in range(slices):
        b = i * 2
        idx.extend([b, b + 2, b + 1, b + 1, b + 2, b + 3])
    # Top cap (+Z)
    top_center = len(pos)
    pos.append((0.0, 0.0, half_height))
    nrm.append((0.0, 0.0, 1.0))
    uvs.append((0.5, 0.5))
    top_ring = len(pos)
    for i in range(slices):
        ang = 2.0 * math.pi * i / slices
        ca, sa = math.cos(ang), math.sin(ang)
        pos.append((radius * ca, radius * sa, half_height))
        nrm.append((0.0, 0.0, 1.0))
        uvs.append((0.5 + 0.5 * ca, 0.5 + 0.5 * sa))
    for i in range(slices):
        idx.extend([top_center, top_ring + i, top_ring + ((i + 1) % slices)])
    # Bottom cap (-Z)
    bot_center = len(pos)
    pos.append((0.0, 0.0, -half_height))
    nrm.append((0.0, 0.0, -1.0))
    uvs.append((0.5, 0.5))
    bot_ring = len(pos)
    for i in range(slices):
        ang = 2.0 * math.pi * i / slices
        ca, sa = math.cos(ang), math.sin(ang)
        pos.append((radius * ca, radius * sa, -half_height))
        nrm.append((0.0, 0.0, -1.0))
        uvs.append((0.5 + 0.5 * ca, 0.5 + 0.5 * sa))
    for i in range(slices):
        idx.extend([bot_center, bot_ring + ((i + 1) % slices), bot_ring + i])
    return (
        np.asarray(pos, dtype=np.float32),
        np.asarray(nrm, dtype=np.float32),
        np.asarray(uvs, dtype=np.float32),
        np.asarray(idx, dtype=np.uint32),
    )


def _build_capsule(radius: float, half_height: float, slices: int = 24, hemi_stacks: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Z-aligned capsule with cylindrical z in [-half_height, +half_height] and hemisphere caps."""
    pos, nrm, uvs, idx = [], [], [], []
    rings: list[tuple[float, float, float, float]] = []  # (z, ring_r, nz, nr)
    # Top hemisphere (pole z = +half_height + radius down to equator z = +half_height)
    for st in range(hemi_stacks + 1):
        phi = 0.5 * math.pi * (st / hemi_stacks)
        nr = math.sin(phi)
        nz = math.cos(phi)
        rings.append((half_height + radius * nz, radius * nr, nz, nr))
    # Bottom hemisphere (equator z = -half_height down to pole z = -half_height - radius)
    for st in range(hemi_stacks + 1):
        phi = 0.5 * math.pi + 0.5 * math.pi * (st / hemi_stacks)
        nr = math.sin(phi)
        nz = math.cos(phi)
        rings.append((-half_height + radius * nz, radius * nr, nz, nr))

    total_rings = len(rings)
    for ri, (z, rr, nz, nr) in enumerate(rings):
        v = ri / max(total_rings - 1, 1)
        for sl in range(slices + 1):
            u = sl / slices
            ang = 2.0 * math.pi * u
            ca, sa = math.cos(ang), math.sin(ang)
            pos.append((rr * ca, rr * sa, z))
            nrm.append((nr * ca, nr * sa, nz))
            uvs.append((u, v))
    stride = slices + 1
    for ri in range(total_rings - 1):
        for sl in range(slices):
            a = ri * stride + sl
            b = a + stride
            idx.extend([a, b, a + 1, a + 1, b, b + 1])
    return (
        np.asarray(pos, dtype=np.float32),
        np.asarray(nrm, dtype=np.float32),
        np.asarray(uvs, dtype=np.float32),
        np.asarray(idx, dtype=np.uint32),
    )


def _build_cone(radius: float, half_height: float, slices: int = 24) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Z-aligned cone with tip at +half_height and circular base of `radius` at -half_height."""
    pos, nrm, uvs, idx = [], [], [], []
    height = max(2.0 * half_height, 1e-5)
    slope = radius / height
    inv_len = 1.0 / math.sqrt(1.0 + slope * slope)
    nr, nz = inv_len, slope * inv_len
    for i in range(slices + 1):
        u = i / slices
        ang = 2.0 * math.pi * u
        ca, sa = math.cos(ang), math.sin(ang)
        pos.append((radius * ca, radius * sa, -half_height))
        nrm.append((nr * ca, nr * sa, nz))
        uvs.append((u, 0.0))
        pos.append((0.0, 0.0, half_height))
        nrm.append((nr * ca, nr * sa, nz))
        uvs.append((u, 1.0))
    for i in range(slices):
        b = i * 2
        idx.extend([b, b + 2, b + 1])
    bot_center = len(pos)
    pos.append((0.0, 0.0, -half_height))
    nrm.append((0.0, 0.0, -1.0))
    uvs.append((0.5, 0.5))
    bot_ring = len(pos)
    for i in range(slices):
        ang = 2.0 * math.pi * i / slices
        ca, sa = math.cos(ang), math.sin(ang)
        pos.append((radius * ca, radius * sa, -half_height))
        nrm.append((0.0, 0.0, -1.0))
        uvs.append((0.5 + 0.5 * ca, 0.5 + 0.5 * sa))
    for i in range(slices):
        idx.extend([bot_center, bot_ring + ((i + 1) % slices), bot_ring + i])
    return (
        np.asarray(pos, dtype=np.float32),
        np.asarray(nrm, dtype=np.float32),
        np.asarray(uvs, dtype=np.float32),
        np.asarray(idx, dtype=np.uint32),
    )


# ── Camera & Transform Math Helpers ──

def quat_xyzw_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert quaternion(s) `(..., 4)` in `(x, y, z, w)` order to `(..., 3, 3)` rotation matrix."""
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    n = np.sqrt(x * x + y * y + z * z + w * w)
    n = np.where(n > 1e-8, n, 1.0)
    x, y, z, w = x / n, y / n, z / n, w / n
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    out = np.empty((*q.shape[:-1], 3, 3), dtype=np.float32)
    out[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
    out[..., 0, 1] = 2.0 * (xy - wz)
    out[..., 0, 2] = 2.0 * (xz + wy)
    out[..., 1, 0] = 2.0 * (xy + wz)
    out[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
    out[..., 1, 2] = 2.0 * (yz - wx)
    out[..., 2, 0] = 2.0 * (xz - wy)
    out[..., 2, 1] = 2.0 * (yz + wx)
    out[..., 2, 2] = 1.0 - 2.0 * (xx + yy)
    return out


def quat_mul_xyzw(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of quaternions `(..., 4)` in `(x, y, z, w)` order."""
    x1, y1, z1, w1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    x2, y2, z2, w2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        axis=-1,
    ).astype(np.float32)


def build_camera_matrices_glsl(
    pos_w: np.ndarray,
    quat_world_xyzw: np.ndarray,
    intrinsic_3x3: np.ndarray,
    width: int,
    height: int,
    near: float = 0.05,
    far: float = 1000.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute column-major GLSL `invView`, `invProj`, `viewProj` float32[16] arrays.

    Matches Isaac Lab's world camera convention (+X forward, +Z up) converted to OpenGL
    (-Z forward, +Y up) via `q_gl = quat_world * (0.5, -0.5, -0.5, 0.5)`.
    """
    q_world_to_gl = np.array([0.5, -0.5, -0.5, 0.5], dtype=np.float32)
    q_gl = quat_mul_xyzw(np.asarray(quat_world_xyzw, dtype=np.float32), q_world_to_gl)
    rot_c2w = quat_xyzw_to_rotmat(q_gl)

    inv_view = np.eye(4, dtype=np.float64)
    inv_view[:3, :3] = rot_c2w.astype(np.float64)
    inv_view[:3, 3] = np.asarray(pos_w, dtype=np.float64)

    view = np.eye(4, dtype=np.float64)
    view[:3, :3] = rot_c2w.T.astype(np.float64)
    view[:3, 3] = -rot_c2w.T.astype(np.float64) @ np.asarray(pos_w, dtype=np.float64)

    fx = float(intrinsic_3x3[0, 0]) if abs(float(intrinsic_3x3[0, 0])) > 1e-5 else float(width)
    fy = float(intrinsic_3x3[1, 1]) if abs(float(intrinsic_3x3[1, 1])) > 1e-5 else float(height)
    cx = float(intrinsic_3x3[0, 2]) if float(intrinsic_3x3[0, 2]) > 0.0 else 0.5 * float(width)
    cy = float(intrinsic_3x3[1, 2]) if float(intrinsic_3x3[1, 2]) > 0.0 else 0.5 * float(height)
    n = max(float(near), 1e-4)
    f = max(float(far), n + 1.0)

    proj = np.zeros((4, 4), dtype=np.float64)
    proj[0, 0] = 2.0 * fx / float(width)
    proj[0, 2] = 1.0 - 2.0 * cx / float(width)
    proj[1, 1] = 2.0 * fy / float(height)
    proj[1, 2] = 2.0 * cy / float(height) - 1.0
    proj[2, 2] = -(f + n) / (f - n)
    proj[2, 3] = -(2.0 * f * n) / (f - n)
    proj[3, 2] = -1.0

    inv_proj = np.linalg.inv(proj)
    view_proj = proj @ view

    # GLSL mat4 is column-major -> flatten transpose.
    inv_view16 = np.ascontiguousarray(inv_view.T, dtype=np.float32).ravel()
    inv_proj16 = np.ascontiguousarray(inv_proj.T, dtype=np.float32).ravel()
    view_proj16 = np.ascontiguousarray(view_proj.T, dtype=np.float32).ravel()
    return inv_view16, inv_proj16, view_proj16


def build_camera_matrices_glsl_batch(
    positions_w: np.ndarray,
    quats_world_xyzw: np.ndarray,
    intrinsics_3x3: np.ndarray,
    width: int,
    height: int,
    near: float = 0.05,
    far: float = 1000.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized column-major GLSL `(N, 16)` `invViews`, `invProjs`, `viewProjs` for multi-view batching."""
    pos = np.asarray(positions_w, dtype=np.float64)
    quats = np.asarray(quats_world_xyzw, dtype=np.float32)
    intr = np.asarray(intrinsics_3x3, dtype=np.float64)
    n_views = int(pos.shape[0])

    q_world_to_gl = np.broadcast_to(np.array([0.5, -0.5, -0.5, 0.5], dtype=np.float32), (n_views, 4))
    q_gl = quat_mul_xyzw(quats, q_world_to_gl)
    rot_c2w = quat_xyzw_to_rotmat(q_gl).astype(np.float64)  # (N, 3, 3)

    inv_view = np.broadcast_to(np.eye(4, dtype=np.float64), (n_views, 4, 4)).copy()
    inv_view[:, :3, :3] = rot_c2w
    inv_view[:, :3, 3] = pos

    rot_t = np.swapaxes(rot_c2w, 1, 2)
    view = np.broadcast_to(np.eye(4, dtype=np.float64), (n_views, 4, 4)).copy()
    view[:, :3, :3] = rot_t
    view[:, :3, 3] = -np.einsum("nij,nj->ni", rot_t, pos)

    fx = np.where(np.abs(intr[:, 0, 0]) > 1e-5, intr[:, 0, 0], float(width))
    fy = np.where(np.abs(intr[:, 1, 1]) > 1e-5, intr[:, 1, 1], float(height))
    cx = np.where(intr[:, 0, 2] > 0.0, intr[:, 0, 2], 0.5 * float(width))
    cy = np.where(intr[:, 1, 2] > 0.0, intr[:, 1, 2], 0.5 * float(height))
    n = max(float(near), 1e-4)
    f = max(float(far), n + 1.0)

    proj = np.zeros((n_views, 4, 4), dtype=np.float64)
    proj[:, 0, 0] = 2.0 * fx / float(width)
    proj[:, 0, 2] = 1.0 - 2.0 * cx / float(width)
    proj[:, 1, 1] = 2.0 * fy / float(height)
    proj[:, 1, 2] = 2.0 * cy / float(height) - 1.0
    proj[:, 2, 2] = -(f + n) / (f - n)
    proj[:, 2, 3] = -(2.0 * f * n) / (f - n)
    proj[:, 3, 2] = -1.0

    inv_proj = np.linalg.inv(proj)
    view_proj = proj @ view

    inv_views16 = np.ascontiguousarray(np.swapaxes(inv_view, 1, 2), dtype=np.float32).reshape(n_views, 16)
    inv_projs16 = np.ascontiguousarray(np.swapaxes(inv_proj, 1, 2), dtype=np.float32).reshape(n_views, 16)
    view_projs16 = np.ascontiguousarray(np.swapaxes(view_proj, 1, 2), dtype=np.float32).reshape(n_views, 16)
    return inv_views16, inv_projs16, view_projs16
