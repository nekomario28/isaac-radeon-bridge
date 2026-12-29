# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Hybrid 3DGS (3D Gaussian Splatting) Python loader & Vulkan C-ABI bridge.

Provides:
- `RptGaussianDesc` ctypes struct matching `plugins/hdRadeonPathTracer/radeon_pathtracer_capi.h`
- `bind_3dgs_api(lib)` attaching `rpt_upload_gaussians` and `rpt_get_gaussian_count`
- Standard binary little-endian Inria / Nerfstudio / gsplat `.ply` loader & writer
  (`load_3dgs_ply`, `save_3dgs_ply`, `upload_3dgs_ply`) with logit opacity -> sigmoid,
  log scales -> exp, wxyz -> normalized xyzw, `f_dc_0..2` -> linear RGB, and optional
  `f_rest_0..8` -> SH degree 1 coefficients
- Procedural hybrid 3DGS + USD showcase generator (`build_hybrid_3dgs_showcase_gaussians`)
"""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
from typing import Any

import numpy as np

SH_C0 = 0.28209479177387814


class RptGaussianDesc(ctypes.Structure):
    _fields_ = [
        ("pos", ctypes.c_float * 3),
        ("opacity", ctypes.c_float),
        ("quat", ctypes.c_float * 4),
        ("scale", ctypes.c_float * 3),
        ("sh_degree", ctypes.c_float),
        ("color", ctypes.c_float * 3),
        ("pad", ctypes.c_float),
    ]


assert ctypes.sizeof(RptGaussianDesc) == 64


def bind_3dgs_api(lib: ctypes.CDLL) -> None:
    """Attach ctypes signatures for `rpt_upload_gaussians` and `rpt_get_gaussian_count`."""
    lib.rpt_upload_gaussians.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(RptGaussianDesc),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.rpt_upload_gaussians.restype = ctypes.c_int
    lib.rpt_get_gaussian_count.argtypes = [ctypes.c_void_p]
    lib.rpt_get_gaussian_count.restype = ctypes.c_uint32


def _srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))


def _linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def pack_gaussians_to_ctypes(
    positions: np.ndarray,
    opacities: np.ndarray,
    quats_xyzw: np.ndarray,
    scales: np.ndarray,
    colors_linear: np.ndarray,
    sh1_coeffs: np.ndarray | None = None,
) -> tuple[ctypes.Array, np.ndarray | None]:
    """Pack numpy arrays (N,3)/(N,)/(N,4)/(N,3)/(N,3) into contiguous `RptGaussianDesc[N]`."""
    pos = np.ascontiguousarray(positions, dtype=np.float32)
    n = int(pos.shape[0])
    op = np.ascontiguousarray(opacities, dtype=np.float32).reshape(n)
    q = np.ascontiguousarray(quats_xyzw, dtype=np.float32).reshape(n, 4)
    q_norm = np.linalg.norm(q, axis=-1, keepdims=True)
    q = np.where(
        q_norm > 1e-6,
        q / np.maximum(q_norm, 1e-6),
        np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
    )
    sc = np.maximum(np.ascontiguousarray(scales, dtype=np.float32).reshape(n, 3), 1e-4)
    col = np.maximum(np.ascontiguousarray(colors_linear, dtype=np.float32).reshape(n, 3), 0.0)

    has_sh1 = sh1_coeffs is not None and np.asarray(sh1_coeffs).size >= n * 9
    sh1_packed: np.ndarray | None = None
    if has_sh1:
        assert sh1_coeffs is not None
        sh1_in = np.ascontiguousarray(sh1_coeffs, dtype=np.float32).reshape(n, 3, 3)
        sh1_packed = np.zeros((n, 3, 4), dtype=np.float32)
        sh1_packed[:, :, :3] = sh1_in
        sh1_packed = np.ascontiguousarray(sh1_packed.reshape(n * 12), dtype=np.float32)

    raw = np.zeros((n, 16), dtype=np.float32)
    raw[:, 0:3] = pos
    raw[:, 3] = np.clip(op, 0.0, 1.0)
    raw[:, 4:8] = q
    raw[:, 8:11] = sc
    raw[:, 11] = 1.0 if has_sh1 else 0.0
    raw[:, 12:15] = col
    raw[:, 15] = 0.0
    raw = np.ascontiguousarray(raw)
    arr_t = RptGaussianDesc * n
    buf = arr_t.from_buffer_copy(raw.tobytes())
    return buf, sh1_packed


def upload_gaussians(
    lib: ctypes.CDLL,
    eng: ctypes.c_void_p,
    positions: np.ndarray,
    opacities: np.ndarray,
    quats_xyzw: np.ndarray,
    scales: np.ndarray,
    colors_linear: np.ndarray,
    sh1_coeffs: np.ndarray | None = None,
) -> int:
    """Upload Gaussian splats into a live `PathTracerEngine` instance via C ABI."""
    bind_3dgs_api(lib)
    n = int(np.asarray(positions).shape[0])
    if n == 0:
        return int(lib.rpt_upload_gaussians(eng, 0, None, None))
    arr, sh1_flat = pack_gaussians_to_ctypes(
        positions, opacities, quats_xyzw, scales, colors_linear, sh1_coeffs
    )
    sh1_ptr = sh1_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if sh1_flat is not None else None
    return int(lib.rpt_upload_gaussians(eng, n, arr, sh1_ptr))


def upload_3dgs_ply(
    lib: ctypes.CDLL,
    eng: ctypes.c_void_p,
    path: str | Path,
    *,
    max_gaussians: int | None = None,
    min_opacity: float = 0.02,
    srgb_to_linear: bool = True,
) -> dict[str, Any]:
    """Load a binary little-endian 3DGS `.ply` and upload it into `PathTracerEngine`."""
    data = load_3dgs_ply(
        path,
        max_gaussians=max_gaussians,
        min_opacity=min_opacity,
        srgb_to_linear=srgb_to_linear,
    )
    ok = upload_gaussians(
        lib,
        eng,
        data["positions"],
        data["opacities"],
        data["quats_xyzw"],
        data["scales"],
        data["colors_linear"],
        data["sh1_coeffs"],
    )
    if not ok:
        raise RuntimeError(f"rpt_upload_gaussians failed for {path}")
    return data


_PLY_DTYPES = {
    "float": "<f4",
    "float32": "<f4",
    "double": "<f8",
    "float64": "<f8",
    "uchar": "<u1",
    "uint8": "<u1",
    "int": "<i4",
    "int32": "<i4",
}


def load_3dgs_ply(
    path: str | Path,
    *,
    max_gaussians: int | None = None,
    min_opacity: float = 0.02,
    srgb_to_linear: bool = True,
) -> dict[str, Any]:
    """Load a standard Inria / Nerfstudio / gsplat binary little-endian 3DGS `.ply` file."""
    p = Path(path)
    with p.open("rb") as fh:
        header_lines: list[str] = []
        while True:
            line = fh.readline()
            if not line:
                raise ValueError(f"Unexpected EOF reading PLY header in {p}")
            s = line.decode("ascii", errors="strict").strip()
            header_lines.append(s)
            if s == "end_header":
                break
        if not header_lines or header_lines[0] != "ply":
            raise ValueError(f"Not a PLY file: {p}")

        fmt = ""
        n_verts = 0
        in_vertex = False
        props: list[tuple[str, str]] = []
        for s in header_lines[1:]:
            parts = s.split()
            if not parts or parts[0] == "comment":
                continue
            if parts[0] == "format":
                fmt = parts[1]
            elif parts[0] == "element":
                in_vertex = parts[1] == "vertex"
                if in_vertex:
                    n_verts = int(parts[2])
            elif parts[0] == "property" and in_vertex:
                if parts[1] == "list":
                    raise ValueError(f"List properties unsupported in vertex element of {p}")
                if parts[1] not in _PLY_DTYPES:
                    raise ValueError(f"Unsupported PLY property dtype '{parts[1]}' in {p}")
                props.append((parts[2], _PLY_DTYPES[parts[1]]))

        if fmt != "binary_little_endian":
            raise ValueError(f"Only binary_little_endian 3DGS PLY supported (got '{fmt}')")
        dtype = np.dtype(props)
        raw = np.frombuffer(fh.read(n_verts * dtype.itemsize), dtype=dtype, count=n_verts)

    names = set(raw.dtype.names or ())
    for req in ("x", "y", "z", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"):
        if req not in names:
            raise ValueError(f"3DGS PLY {p} missing required property '{req}'")

    pos = np.stack([raw["x"], raw["y"], raw["z"]], axis=-1).astype(np.float32)
    op_logit = raw["opacity"].astype(np.float32)
    opacities = 1.0 / (1.0 + np.exp(-np.clip(op_logit, -20.0, 20.0)))
    scales = np.exp(
        np.clip(
            np.stack([raw["scale_0"], raw["scale_1"], raw["scale_2"]], axis=-1).astype(np.float32),
            -12.0,
            4.0,
        )
    )
    # Inria 3DGS stores quaternion as (w, x, y, z) -> convert to (x, y, z, w)
    quats = np.stack([raw["rot_1"], raw["rot_2"], raw["rot_3"], raw["rot_0"]], axis=-1).astype(np.float32)
    q_norm = np.linalg.norm(quats, axis=-1, keepdims=True)
    quats = np.where(
        q_norm > 1e-6,
        quats / np.maximum(q_norm, 1e-6),
        np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
    )

    if {"f_dc_0", "f_dc_1", "f_dc_2"}.issubset(names):
        f_dc = np.stack([raw["f_dc_0"], raw["f_dc_1"], raw["f_dc_2"]], axis=-1).astype(np.float32)
        col_srgb = np.clip(0.5 + SH_C0 * f_dc, 0.0, 1.0)
        colors = _srgb_to_linear(col_srgb) if srgb_to_linear else col_srgb
    elif {"red", "green", "blue"}.issubset(names):
        col_srgb = np.stack([raw["red"], raw["green"], raw["blue"]], axis=-1).astype(np.float32) / 255.0
        colors = _srgb_to_linear(col_srgb) if srgb_to_linear else col_srgb
    else:
        colors = np.full((n_verts, 3), 0.5, dtype=np.float32)

    sh1 = None
    f_rest_names = [f"f_rest_{k}" for k in range(9)]
    if all(fn in names for fn in f_rest_names):
        k_rest = sum(1 for nm in names if nm.startswith("f_rest_")) // 3
        if k_rest >= 3:
            sh1 = np.zeros((n_verts, 3, 3), dtype=np.float32)
            for c in range(3):
                for b in range(3):
                    sh1[:, b, c] = raw[f"f_rest_{c * k_rest + b}"].astype(np.float32)

    keep = opacities >= float(min_opacity)
    pos, opacities, quats, scales, colors = pos[keep], opacities[keep], quats[keep], scales[keep], colors[keep]
    if sh1 is not None:
        sh1 = sh1[keep]
    if max_gaussians is not None and pos.shape[0] > max_gaussians:
        order = np.argsort(-(opacities * np.prod(scales, axis=-1)))[:max_gaussians]
        pos, opacities, quats, scales, colors = (
            pos[order],
            opacities[order],
            quats[order],
            scales[order],
            colors[order],
        )
        if sh1 is not None:
            sh1 = sh1[order]

    return {
        "positions": pos,
        "opacities": opacities,
        "quats_xyzw": quats,
        "scales": scales,
        "colors_linear": colors,
        "sh1_coeffs": sh1,
        "count": int(pos.shape[0]),
    }


def save_3dgs_ply(
    path: str | Path,
    positions: np.ndarray,
    opacities: np.ndarray,
    quats_xyzw: np.ndarray,
    scales: np.ndarray,
    colors_linear: np.ndarray,
    sh1_coeffs: np.ndarray | None = None,
) -> Path:
    """Write standard Inria/gsplat binary little-endian 3DGS `.ply` file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    pos = np.asarray(positions, dtype=np.float32)
    n = int(pos.shape[0])
    op = np.clip(np.asarray(opacities, dtype=np.float32).reshape(n), 1e-4, 1.0 - 1e-4)
    op_logit = np.log(op / (1.0 - op))
    sc_log = np.log(np.maximum(np.asarray(scales, dtype=np.float32).reshape(n, 3), 1e-5))
    q = np.asarray(quats_xyzw, dtype=np.float32).reshape(n, 4)
    col_srgb = _linear_to_srgb(np.asarray(colors_linear, dtype=np.float32).reshape(n, 3))
    f_dc = (col_srgb - 0.5) / SH_C0

    has_sh1 = sh1_coeffs is not None and np.asarray(sh1_coeffs).size >= n * 9
    fields = [
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("f_dc_0", "<f4"), ("f_dc_1", "<f4"), ("f_dc_2", "<f4"),
    ]
    if has_sh1:
        for k in range(9):
            fields.append((f"f_rest_{k}", "<f4"))
    fields.extend([
        ("opacity", "<f4"),
        ("scale_0", "<f4"), ("scale_1", "<f4"), ("scale_2", "<f4"),
        ("rot_0", "<f4"), ("rot_1", "<f4"), ("rot_2", "<f4"), ("rot_3", "<f4"),
    ])

    arr = np.zeros(n, dtype=np.dtype(fields))
    arr["x"], arr["y"], arr["z"] = pos[:, 0], pos[:, 1], pos[:, 2]
    arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"] = f_dc[:, 0], f_dc[:, 1], f_dc[:, 2]
    if has_sh1:
        sh1 = np.asarray(sh1_coeffs, dtype=np.float32).reshape(n, 3, 3)
        for c in range(3):
            for b in range(3):
                arr[f"f_rest_{c * 3 + b}"] = sh1[:, b, c]
    arr["opacity"] = op_logit
    arr["scale_0"], arr["scale_1"], arr["scale_2"] = sc_log[:, 0], sc_log[:, 1], sc_log[:, 2]
    arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"] = q[:, 3], q[:, 0], q[:, 1], q[:, 2]

    header = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {n}",
        *[f"property float {name}" for name, _ in fields],
        "end_header\n",
    ]
    with p.open("wb") as fh:
        fh.write("\n".join(header).encode("ascii"))
        fh.write(arr.tobytes())
    return p


def build_hybrid_3dgs_showcase_gaussians(num_splats: int = 50000, seed: int = 42) -> dict[str, Any]:
    """Generate a deterministic Y-up procedural 3DGS studio scene for hybrid USD compositing.

    Layout around a USD robot centered at `(0, 0..2.1, 0)` viewed from `(0, 1.85, 5.2)`:
    - Textured studio backdrop wall + sunlit warm archway (`z ~ -2.4..-2.9`, with SH1 sheen)
    - Mid-depth colorful flanking geometric props (sculpted pillars, orbs, foliage clusters)
    - Crisp foreground translucent cyan/amber glass-mist ribbon strictly on the left side
      (`x in [-0.95, -0.22], z in [1.25, 1.50]`) so it overlaps the left arm/torso while
      leaving the right side of the USD robot completely unoccluded for exact depth proof.
    """
    n_total = max(int(num_splats), 4000)
    rng = np.random.default_rng(seed)

    # Exact budget split summing to n_total
    n_wall = int(n_total * 0.42)
    n_arch = int(n_total * 0.22)
    n_props = int(n_total * 0.28)
    n_wisp = n_total - (n_wall + n_arch + n_props)

    # Scale splat size slightly inversely with sqrt(density) for crisp high-count detail
    density_scale = max(0.55, math.sqrt(50000.0 / float(n_total)))

    pos_l: list[np.ndarray] = []
    op_l: list[np.ndarray] = []
    q_l: list[np.ndarray] = []
    sc_l: list[np.ndarray] = []
    col_l: list[np.ndarray] = []
    sh1_l: list[np.ndarray] = []

    def _add(p: np.ndarray, op: np.ndarray, q: np.ndarray, sc: np.ndarray, col: np.ndarray, sh1: np.ndarray | None = None) -> None:
        m = p.shape[0]
        pos_l.append(p.astype(np.float32))
        op_l.append(np.clip(op, 0.0, 1.0).astype(np.float32))
        q_l.append(q.astype(np.float32))
        sc_l.append(np.maximum(sc, 1e-4).astype(np.float32))
        col_l.append(np.clip(col, 0.0, 1.0).astype(np.float32))
        sh1_l.append(sh1.astype(np.float32) if sh1 is not None else np.zeros((m, 3, 3), dtype=np.float32))

    # 1) Textured Studio Backdrop Wall + Side Panels (behind USD robot, z ~ -2.85)
    wx = rng.uniform(-4.6, 4.6, n_wall)
    wy = rng.uniform(0.05, 3.85, n_wall)
    wz = -2.85 + rng.normal(0.0, 0.05, n_wall)
    # Add gentle curved corner wrap
    curve = np.maximum(np.abs(wx) - 2.9, 0.0)
    wz += curve * curve * 0.42
    p_wall = np.stack([wx, wy, wz], axis=-1)
    q_wall = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (n_wall, 1))
    sc_wall = np.stack([
        rng.uniform(0.055, 0.095, n_wall) * density_scale,
        rng.uniform(0.055, 0.095, n_wall) * density_scale,
        np.full(n_wall, 0.025 * density_scale, dtype=np.float32),
    ], axis=-1)
    # Sunlit warm plaster gradient with subtle vertical ribbing & skylight bloom
    rib = 0.08 * np.sin(wx * 5.2) + 0.04 * np.cos(wy * 4.0)
    sun = np.exp(-((wx - 0.0) ** 2 / 4.2 + (wy - 2.15) ** 2 / 2.2))
    col_wall = np.stack([
        0.18 + 0.56 * sun + 0.14 * (1.0 - wy / 4.0) + rib,
        0.16 + 0.44 * sun + 0.12 * (wy / 4.0) + rib * 0.7,
        0.24 + 0.28 * sun + 0.20 * (wy / 4.0) - rib * 0.3,
    ], axis=-1)
    sh1_wall = np.zeros((n_wall, 3, 3), dtype=np.float32)
    sh1_wall[:, 1, 0] = 0.12 * sun
    sh1_wall[:, 1, 1] = 0.10 * sun
    sh1_wall[:, 2, 2] = 0.08 * (1.0 - sun)
    _add(p_wall, rng.uniform(0.84, 0.96, n_wall), q_wall, sc_wall, col_wall, sh1_wall)

    # 2) Sunlit Curved Rainbow / Terracotta-Gold Archway (framing robot from z = -2.15)
    theta = rng.uniform(0.04 * math.pi, 0.96 * math.pi, n_arch)
    r_arch = 2.05 + rng.normal(0.0, 0.18, n_arch)
    z_arch = -2.15 + rng.normal(0.0, 0.14, n_arch)
    p_arch = np.stack([r_arch * np.cos(theta), 0.18 + r_arch * np.sin(theta) * 1.05, z_arch], axis=-1)
    ang = theta * 0.5
    q_arch = np.stack([np.zeros(n_arch), np.zeros(n_arch), np.sin(ang), np.cos(ang)], axis=-1)
    sc_arch = np.stack([
        rng.uniform(0.040, 0.072, n_arch) * density_scale,
        rng.uniform(0.026, 0.052, n_arch) * density_scale,
        rng.uniform(0.032, 0.060, n_arch) * density_scale,
    ], axis=-1)
    t_norm = (theta - 0.04 * math.pi) / (0.92 * math.pi)
    col_arch = np.stack([
        0.18 + 0.78 * np.power(np.cos(t_norm * math.pi * 0.72), 2.0),
        0.24 + 0.66 * np.sin(t_norm * math.pi),
        0.20 + 0.76 * np.power(np.sin(t_norm * math.pi * 0.80), 2.0),
    ], axis=-1)
    sh1_arch = np.zeros((n_arch, 3, 3), dtype=np.float32)
    sh1_arch[:, 1, :] = col_arch * 0.22
    sh1_arch[:, 2, 0] = 0.10
    _add(p_arch, rng.uniform(0.74, 0.95, n_arch), q_arch, sc_arch, col_arch, sh1_arch)

    # 3) Mid-depth flanking colorful 3DGS props: 2 sculpted orbs + 2 botanical foliage columns
    n_q = n_props // 4
    specs = [
        ("orb", -2.05, 0.78, -0.55, 0.48, (0.92, 0.28, 0.14), 1.0, n_q),
        ("orb", 2.05, 0.78, -0.55, 0.48, (0.12, 0.56, 0.96), -1.0, n_q),
        ("col", -1.65, 0.0, -1.45, 0.34, (0.16, 0.68, 0.36), 1.0, n_q),
        ("col", 1.65, 0.0, -1.45, 0.34, (0.86, 0.54, 0.14), -1.0, n_props - 3 * n_q),
    ]
    for kind, cx, cy, cz, rad, rgb, side_s, cnt in specs:
        if kind == "orb":
            # Uniform shell points with slight volumetric jitter
            u = rng.uniform(-1.0, 1.0, cnt)
            phi = rng.uniform(0.0, 2.0 * math.pi, cnt)
            s = np.sqrt(np.maximum(1.0 - u * u, 0.0))
            rr = rad * (0.82 + rng.uniform(0.0, 0.22, cnt))
            px = cx + rr * s * np.cos(phi)
            py = cy + rr * u
            pz = cz + rr * s * np.sin(phi)
            p_p = np.stack([px, py, pz], axis=-1)
            sc_p = np.full((cnt, 3), 0.036 * density_scale, dtype=np.float32)
            shade = 0.55 + 0.45 * np.clip(u * 0.5 + 0.5, 0.0, 1.0)
            col_p = np.array(rgb, dtype=np.float32)[None, :] * shade[:, None]
        else:
            ang_c = rng.uniform(0.0, 2.0 * math.pi, cnt)
            hh = rng.uniform(0.08, 2.35, cnt)
            bulge = rad * (0.72 + 0.35 * np.sin(hh * 2.4)) + rng.normal(0.0, 0.04, cnt)
            px = cx + bulge * np.cos(ang_c)
            py = cy + hh
            pz = cz + bulge * np.sin(ang_c)
            p_p = np.stack([px, py, pz], axis=-1)
            sc_p = np.stack([
                rng.uniform(0.030, 0.052, cnt) * density_scale,
                rng.uniform(0.028, 0.048, cnt) * density_scale,
                rng.uniform(0.030, 0.052, cnt) * density_scale,
            ], axis=-1)
            shade = 0.48 + 0.52 * (hh / 2.35) + 0.10 * np.cos(ang_c * 3.0)
            col_p = np.array(rgb, dtype=np.float32)[None, :] * shade[:, None]
        q_p = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (cnt, 1))
        sh1_p = np.zeros((cnt, 3, 3), dtype=np.float32)
        sh1_p[:, 0, 0] = 0.18 * side_s
        sh1_p[:, 2, 2] = 0.22
        _add(p_p, rng.uniform(0.76, 0.96, cnt), q_p, sc_p, col_p, sh1_p)

    # 4) Foreground translucent cyan/amber glass-mist ribbon strictly IN FRONT of left side of USD robot
    # Keeps x in [-0.95, -0.24], z in [1.28, 1.50] so right side of USD robot (x > 0.05) stays 100% unoccluded!
    wt = rng.uniform(0.0, 1.0, n_wisp)
    wx_f = -0.92 + wt * 0.62 + rng.normal(0.0, 0.022, n_wisp)
    wx_f = np.clip(wx_f, -1.02, -0.24)
    wy_f = 1.08 + 0.22 * np.sin(wt * 2.0 * math.pi) + rng.normal(0.0, 0.055, n_wisp)
    wz_f = 1.38 + rng.normal(0.0, 0.035, n_wisp)
    p_wisp = np.stack([wx_f, wy_f, wz_f], axis=-1)
    q_wisp = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (n_wisp, 1))
    sc_wisp = np.full((n_wisp, 3), 0.022 * density_scale, dtype=np.float32)
    col_wisp = np.stack([
        0.10 + 0.72 * wt,
        0.78 + 0.16 * (1.0 - wt),
        0.96 - 0.62 * wt,
    ], axis=-1)
    _add(p_wisp, rng.uniform(0.10, 0.20, n_wisp), q_wisp, sc_wisp, col_wisp)

    pos = np.concatenate(pos_l, axis=0)
    op = np.concatenate(op_l, axis=0)
    q = np.concatenate(q_l, axis=0)
    sc = np.concatenate(sc_l, axis=0)
    col = np.concatenate(col_l, axis=0)
    sh1 = np.concatenate(sh1_l, axis=0)
    return {
        "positions": pos,
        "opacities": op,
        "quats_xyzw": q,
        "scales": sc,
        "colors_linear": col,
        "sh1_coeffs": sh1,
        "count": int(pos.shape[0]),
    }


__all__ = [
    "RptGaussianDesc",
    "SH_C0",
    "bind_3dgs_api",
    "build_hybrid_3dgs_showcase_gaussians",
    "load_3dgs_ply",
    "pack_gaussians_to_ctypes",
    "save_3dgs_ply",
    "upload_3dgs_ply",
    "upload_gaussians",
]
