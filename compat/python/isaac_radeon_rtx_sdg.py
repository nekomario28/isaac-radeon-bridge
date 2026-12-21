# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""AMD Radeon Vulkan PathTracer + P17 adapters for Isaac Sim 6.0.1 experimental RTX sensors & Replicator SDG.

Reuses canonical repository authorities without duplicating allocator/lifetime code:
  - `compat/isaaclab_radeon_renderer.py`: C ABI v5 loader (`libradeon_pathtracer_engine.so`),
    USD lights/materials extraction, and `RptMeshDesc`/`RptMaterialDesc`/`RptLightDesc`.
  - `compat/radeon_replicator_annotators.py`: canonical `BBOX_2D_DTYPE` / `BBOX_3D_DTYPE`.
  - `compat/python/isaac_radeon_sensors.py`: `RadeonCamera`, `RadeonLidar`, P17 Vulkan Ray-Query,
    and USD semantic label resolution.

Provides drop-in AMD-native implementations for:
  - `isaacsim.sensors.experimental.rtx`: `RtxCamera`, `CameraSensor`, `TiledCameraSensor`,
    `Lidar`, `LidarSensor` (with GPU OpenCV Fisheye & OpenCV Pinhole lens distortion,
    Warp `cuda:0` arrays, pre-allocated `out=`, and live ROS 2 PointCloud2/LaserScan writers).
  - `omni.replicator.core`: `rep.functional.create.*`, `rep.functional.modify.*`,
    `rep.backends.get("DiskBackend")`, `rep.writers.get("BasicWriter")`,
    `rep.orchestrator.{set_capture_on_play, step, wait_until_complete}`,
    plus `bounding_box_3d`, `bounding_box_2d_loose`, and `motion_vectors`.

Honest backend policy:
  Every payload explicitly reports `"HdRadeonPathTracer-Vulkan"`, `"vulkan-ray-query-p17"`,
  or `"radeon-cpu-raycast"`. Never spoofs NVIDIA RTX, OptiX, or DLSS.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import time
import zlib
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from compat.radeon_replicator_annotators import BBOX_2D_DTYPE, BBOX_3D_DTYPE
except Exception:
    BBOX_2D_DTYPE = np.dtype(
        [
            ("semanticId", "<u4"),
            ("x_min", "<i4"),
            ("y_min", "<i4"),
            ("x_max", "<i4"),
            ("y_max", "<i4"),
            ("occlusionRatio", "<f4"),
        ]
    )
    BBOX_3D_DTYPE = np.dtype(
        [
            ("semanticId", "<u4"),
            ("x_min", "<f4"),
            ("y_min", "<f4"),
            ("z_min", "<f4"),
            ("x_max", "<f4"),
            ("y_max", "<f4"),
            ("z_max", "<f4"),
            ("transform", "<f4", (4, 4)),
            ("occlusionRatio", "<f4"),
        ]
    )


# ── Pure-Python PNG Fallback (zero mandatory Pillow/cv2 dependency) ───────────

def _write_png_rgba_or_rgb(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.ascontiguousarray(arr)
    if img.ndim == 2:
        if img.dtype == np.uint32:
            # Map uint32 label IDs deterministically to RGB for colorized PNG or 16-bit grayscale
            img = np.clip(img, 0, 65535).astype(np.uint16)
        elif img.dtype != np.uint8 and img.dtype != np.uint16:
            img = np.clip(img, 0, 255).astype(np.uint8)
    elif img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)

    try:
        from PIL import Image  # type: ignore

        Image.fromarray(img).save(str(path))
        return
    except Exception:
        pass

    try:
        import cv2  # type: ignore

        if img.ndim == 3 and img.shape[2] == 3:
            cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            return
        if img.ndim == 3 and img.shape[2] == 4:
            cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGBA2BGRA))
            return
        cv2.imwrite(str(path), img)
        return
    except Exception:
        pass

    # Minimal stdlib PNG writer (RGB8 / RGBA8 / Gray8 / Gray16)
    h, w = int(img.shape[0]), int(img.shape[1])
    if img.ndim == 2:
        if img.dtype == np.uint16:
            bit_depth, color_type = 16, 0
            raw_rows = img.astype(">u2")
        else:
            bit_depth, color_type = 8, 0
            raw_rows = img.astype(np.uint8)
    elif img.shape[2] == 4:
        bit_depth, color_type = 8, 6
        raw_rows = img
    else:
        bit_depth, color_type = 8, 2
        raw_rows = img[..., :3]

    row_bytes = raw_rows.reshape(h, -1).tobytes()
    stride = len(row_bytes) // max(1, h)
    scanlines = bytearray()
    for y in range(h):
        scanlines.append(0)
        scanlines.extend(row_bytes[y * stride : (y + 1) * stride])

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, bit_depth, color_type, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(bytes(scanlines), 6)) + _chunk(b"IEND", b"")
    path.write_bytes(png)


# ── Analytical OpenCV Lens Distortion Helpers (shared by CPU fallback & CameraInfo) ──

def read_usd_camera_distortion(cam_prim: Any, width: int = 0, height: int = 0) -> dict[str, Any]:
    """Read `OmniLensDistortionOpenCv{Fisheye,Pinhole}API` attributes from a USD Camera prim."""
    out: dict[str, Any] = {
        "model": "",
        "model_id": 0,
        "fx": 0.0,
        "fy": 0.0,
        "cx": float(width) * 0.5,
        "cy": float(height) * 0.5,
        "k1": 0.0,
        "k2": 0.0,
        "k3": 0.0,
        "k4": 0.0,
        "k5": 0.0,
        "k6": 0.0,
        "p1": 0.0,
        "p2": 0.0,
        "src_width": float(width),
        "src_height": float(height),
        "max_fov_rad": 1.56,
    }
    if cam_prim is None:
        return out
    try:
        m_attr = cam_prim.GetAttribute("omni:lensdistortion:model")
        model = str(m_attr.Get() or "").strip() if (m_attr and m_attr.IsValid()) else ""
        if model not in ("opencvFisheye", "opencvPinhole"):
            # Also detect schemas applied without explicit model attr
            for attr in cam_prim.GetAttributes():
                nm = attr.GetName()
                if nm.startswith("omni:lensdistortion:opencvFisheye:fx") and attr.Get():
                    model = "opencvFisheye"
                    break
                if nm.startswith("omni:lensdistortion:opencvPinhole:fx") and attr.Get():
                    model = "opencvPinhole"
                    break
        if model not in ("opencvFisheye", "opencvPinhole"):
            return out

        pfx = f"omni:lensdistortion:{model}:"

        def _f(suffix: str, default: float = 0.0) -> float:
            a = cam_prim.GetAttribute(pfx + suffix)
            if a and a.IsValid():
                v = a.Get()
                if v is not None:
                    return float(v)
            return default

        fx = _f("fx", 0.0)
        fy = _f("fy", 0.0)
        if fx <= 1e-4 or fy <= 1e-4:
            return out
        out["model"] = model
        out["model_id"] = 2 if model == "opencvFisheye" else 1
        out["fx"] = fx
        out["fy"] = fy
        out["cx"] = _f("cx", float(width) * 0.5)
        out["cy"] = _f("cy", float(height) * 0.5)
        out["k1"] = _f("k1", 0.0)
        out["k2"] = _f("k2", 0.0)
        out["k3"] = _f("k3", 0.0)
        out["k4"] = _f("k4", 0.0)
        if model == "opencvPinhole":
            out["k5"] = _f("k5", 0.0)
            out["k6"] = _f("k6", 0.0)
            out["p1"] = _f("p1", 0.0)
            out["p2"] = _f("p2", 0.0)
        sz_attr = cam_prim.GetAttribute(pfx + "imageSize")
        if sz_attr and sz_attr.IsValid() and sz_attr.Get() is not None:
            sz = sz_attr.Get()
            if len(sz) >= 2 and float(sz[0]) > 0.0 and float(sz[1]) > 0.0:
                out["src_width"] = float(sz[0])
                out["src_height"] = float(sz[1])
        else:
            nw = _f("nominalWidth", 0.0)
            nh = _f("nominalHeight", 0.0)
            if nw > 0.0 and nh > 0.0:
                out["src_width"] = nw
                out["src_height"] = nh
    except Exception:
        pass
    return out


def compute_distorted_camera_rays(
    width: int,
    height: int,
    intrinsics_3x3: np.ndarray,
    distortion: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate USD camera-space unit ray directions `(H*W, 3)` and valid mask `(H*W,)`."""
    model_id = int((distortion or {}).get("model_id", 0))
    us = (np.arange(width, dtype=np.float64) + 0.5) / float(max(width, 1))
    vs = (np.arange(height, dtype=np.float64) + 0.5) / float(max(height, 1))
    uu, vv = np.meshgrid(us, vs)

    if model_id in (1, 2) and distortion is not None and float(distortion.get("fx", 0.0)) > 1e-4:
        img_w = float(distortion.get("src_width") or width)
        img_h = float(distortion.get("src_height") or height)
        px = uu * img_w
        py = vv * img_h
        xd = (px - float(distortion["cx"])) / float(distortion["fx"])
        yd = (py - float(distortion["cy"])) / float(distortion["fy"])
        k1 = float(distortion.get("k1", 0.0))
        k2 = float(distortion.get("k2", 0.0))
        k3 = float(distortion.get("k3", 0.0))
        k4 = float(distortion.get("k4", 0.0))
        if model_id == 2:
            rd = np.hypot(xd, yd)
            max_theta = min(float(distortion.get("max_fov_rad", 1.56)), 1.56)
            theta = np.clip(rd, 0.0, max_theta)
            for _ in range(6):
                t2 = theta * theta
                t4 = t2 * t2
                t6 = t4 * t2
                t8 = t4 * t4
                poly = 1.0 + k1 * t2 + k2 * t4 + k3 * t6 + k4 * t8
                dpoly = 1.0 + 3.0 * k1 * t2 + 5.0 * k2 * t4 + 7.0 * k3 * t6 + 9.0 * k4 * t8
                safe_dp = np.where(np.abs(dpoly) > 1e-5, dpoly, 1.0)
                theta = np.clip(theta - (theta * poly - rd) / safe_dp, 0.0, 1.65)
            valid = (theta <= max_theta + 0.02) & (rd <= max_theta * 2.5)
            safe_rd = np.where(rd > 1e-7, rd, 1.0)
            st = np.sin(theta)
            dx = np.where(rd > 1e-7, (xd / safe_rd) * st, 0.0)
            dy = np.where(rd > 1e-7, -(yd / safe_rd) * st, 0.0)
            dz = -np.cos(theta)
            dirs = np.stack([dx, dy, dz], axis=-1).reshape(-1, 3)
            dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-8)
            return dirs.astype(np.float32), valid.reshape(-1)
        else:
            k5 = float(distortion.get("k5", 0.0))
            k6 = float(distortion.get("k6", 0.0))
            p1 = float(distortion.get("p1", 0.0))
            p2 = float(distortion.get("p2", 0.0))
            xu = xd.copy()
            yu = yd.copy()
            for _ in range(8):
                r2 = np.minimum(xu * xu + yu * yu, 16.0)
                r4 = r2 * r2
                r6 = r4 * r2
                num = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
                den = 1.0 + k4 * r2 + k5 * r4 + k6 * r6
                kr = np.clip(num / np.where(np.abs(den) > 1e-4, den, 1.0), 0.1, 10.0)
                tx = 2.0 * p1 * xu * yu + p2 * (r2 + 2.0 * xu * xu)
                ty = p1 * (r2 + 2.0 * yu * yu) + 2.0 * p2 * xu * yu
                xu = (xd - tx) / kr
                yu = (yd - ty) / kr
            dirs = np.stack([xu, -yu, -np.ones_like(xu)], axis=-1).reshape(-1, 3)
            dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-8)
            return dirs.astype(np.float32), np.ones((width * height,), dtype=bool)

    fx = max(abs(float(intrinsics_3x3[0, 0])), 1e-6)
    fy = max(abs(float(intrinsics_3x3[1, 1])), 1e-6)
    cx = float(intrinsics_3x3[0, 2])
    cy = float(intrinsics_3x3[1, 2])
    xs = (np.arange(width, dtype=np.float64) + 0.5 - cx) / fx
    ys = -(np.arange(height, dtype=np.float64) + 0.5 - cy) / fy
    gx, gy = np.meshgrid(xs, ys)
    dirs = np.stack([gx, gy, -np.ones_like(gx)], axis=-1).reshape(-1, 3)
    dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-8)
    return dirs.astype(np.float32), np.ones((width * height,), dtype=bool)


# ── Unit Primitive Mesh Generators (cached for USD Cube/Sphere/Cylinder/Cone/Plane) ──

_PRIM_MESH_CACHE: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def _unit_cube_mesh() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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


def _unit_sphere_mesh(stacks: int = 16, slices: int = 24) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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


def _unit_cylinder_mesh(slices: int = 24) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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


def _unit_cone_mesh(slices: int = 24) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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


def _unit_plane_mesh() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if "plane" in _PRIM_MESH_CACHE:
        return _PRIM_MESH_CACHE["plane"]
    pos = np.array([[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [-0.5, 0.5, 0.0]], dtype=np.float32)
    nrm = np.array([[0.0, 0.0, 1.0]] * 4, dtype=np.float32)
    uvs = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    out = (pos, nrm, uvs, idx)
    _PRIM_MESH_CACHE["plane"] = out
    return out


# ── Shared Single-Authority USD Stage -> Vulkan PathTracer C-ABI Renderer ────

def _resolve_fabric_hierarchy(stage: Any) -> tuple[Any | None, Any | None]:
    """Return `(usdrt_stage, fabric_hierarchy)` when Fabric Scene Delegate is active, else `(None, None)`."""
    try:
        import omni.usd  # type: ignore
        import usdrt  # type: ignore

        ctx = omni.usd.get_context()
        if ctx is None or ctx.get_stage() is not stage:
            return None, None
        stage_id = ctx.get_stage_id()
        if not stage_id:
            return None, None
        stage_rt = usdrt.Usd.Stage.Attach(stage_id)
        if stage_rt is None:
            return None, None
        hier = usdrt.hierarchy.IFabricHierarchy().get_fabric_hierarchy(
            stage_rt.GetFabricId(), stage_rt.GetStageIdAsStageId()
        )
        if hier is not None:
            hier.update_world_xforms()
        return stage_rt, hier
    except Exception:
        return None, None


def _get_world_xform_usd_or_fabric(
    prim: Any,
    xcache: Any,
    stage_rt: Any | None = None,
    fabric_hier: Any | None = None,
) -> Any:
    """Read live world transform from USDRT Fabric when authored in Fabric (Replicator/Newton FSD), else pxr USD."""
    if stage_rt is not None and fabric_hier is not None and prim is not None and prim.IsValid():
        try:
            import usdrt  # type: ignore
            from pxr import Gf  # type: ignore

            p_str = str(prim.GetPath())
            rt_prim = stage_rt.GetPrimAtPath(p_str)
            has_fabric_xform = False
            cur = rt_prim
            depth = 0
            while cur and cur.IsValid() and depth < 32:
                if cur.HasAttribute("omni:fabric:worldMatrix") or cur.HasAttribute("omni:fabric:localMatrix"):
                    has_fabric_xform = True
                    break
                cur_path = str(cur.GetPath())
                if cur_path in ("/", ""):
                    break
                cur = cur.GetParent()
                depth += 1
            if has_fabric_xform:
                m_rt = fabric_hier.get_world_xform(usdrt.Sdf.Path(p_str))
                return Gf.Matrix4d(
                    float(m_rt[0][0]), float(m_rt[0][1]), float(m_rt[0][2]), float(m_rt[0][3]),
                    float(m_rt[1][0]), float(m_rt[1][1]), float(m_rt[1][2]), float(m_rt[1][3]),
                    float(m_rt[2][0]), float(m_rt[2][1]), float(m_rt[2][2]), float(m_rt[2][3]),
                    float(m_rt[3][0]), float(m_rt[3][1]), float(m_rt[3][2]), float(m_rt[3][3]),
                )
        except Exception:
            pass
    return xcache.GetLocalToWorldTransform(prim)


class _UsdPathTracerSession:
    """Renders any live USD stage via `libradeon_pathtracer_engine.so` (C ABI v5) with GPU lens distortion."""

    def __init__(self) -> None:
        self._lib: Any = None
        self._engine: Any = None
        self._stage: Any = None
        self._scene_sig: tuple[Any, ...] = ()
        self._prim_paths: dict[int, str] = {}
        self._prim_local_bounds: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._prim_world_xforms: dict[int, np.ndarray] = {}
        self._uploaded_prims: list[Any] = []
        self._uploaded_local_scales: list[np.ndarray] = []
        self._init_failed = False

    def close(self) -> None:
        if self._lib is not None and self._engine:
            try:
                self._lib.rpt_destroy(self._engine)
            except Exception:
                pass
        self._engine = None
        self._stage = None
        self._scene_sig = ()
        self._uploaded_prims = []
        self._uploaded_local_scales = []

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _ensure_engine(self) -> bool:
        if self._engine:
            return True
        if self._init_failed or os.environ.get("ISAAC_RADEON_FORCE_CPU_RAYCAST", "0") == "1":
            return False
        if os.environ.get("ISAAC_RADEON_SENSOR_PATHTRACER", "1") == "0":
            return False
        try:
            from compat.isaaclab_radeon_renderer import _load_engine_library, resolve_engine_artifacts

            lib_path, spv, denoise_spv, aa_spv, restir_gi_spv = resolve_engine_artifacts()
            lib = _load_engine_library(lib_path)
            if not hasattr(lib, "rpt_render_frame_aovs"):
                self._init_failed = True
                return False
            eng = lib.rpt_create(
                str(spv).encode("utf-8"),
                str(denoise_spv).encode("utf-8") if denoise_spv.exists() else None,
                str(aa_spv).encode("utf-8") if aa_spv.exists() else None,
                str(restir_gi_spv).encode("utf-8") if restir_gi_spv.exists() else None,
            )
            if not eng:
                self._init_failed = True
                return False
            self._lib = lib
            self._engine = eng
            return True
        except Exception as exc:
            if os.environ.get("ISAAC_RADEON_TRACE", "0") == "1":
                print(f"[isaac_radeon_rtx_sdg] PathTracer engine init fallback: {exc}", flush=True)
            self._init_failed = True
            return False

    @staticmethod
    def _extract_prim_material_color(prim: Any, usd_mat_map: dict[str, dict[str, Any]]) -> tuple[tuple[float, float, float], float, float]:
        from pxr import UsdGeom, UsdShade  # type: ignore

        try:
            binding = UsdShade.MaterialBindingAPI(prim)
            bound_mat, _ = binding.ComputeBoundMaterial()
            if bound_mat and bound_mat.GetPrim().IsValid():
                mpath = str(bound_mat.GetPrim().GetPath())
                if mpath in usd_mat_map:
                    props = usd_mat_map[mpath]
                    col = props.get("albedo", (0.72, 0.72, 0.72))
                    return (
                        (float(col[0]), float(col[1]), float(col[2])),
                        float(props.get("roughness", 0.5)),
                        float(props.get("metallic", 0.0)),
                    )
                # Direct fallback for Isaac Sim 6.0 OmniPbrMaterial Shader subprims
                for child in bound_mat.GetPrim().GetAllChildren():
                    for k in ("inputs:diffuse_color_constant", "inputs:diffuseColor", "inputs:base_color_constant"):
                        a = child.GetAttribute(k)
                        if a and a.IsValid() and a.Get() is not None:
                            c = a.Get()
                            r_attr = child.GetAttribute("inputs:reflection_roughness_constant") or child.GetAttribute("inputs:roughness")
                            m_attr = child.GetAttribute("inputs:metallic_constant") or child.GetAttribute("inputs:metallic")
                            rv = float(r_attr.Get()) if (r_attr and r_attr.IsValid() and r_attr.Get() is not None) else 0.45
                            mv = float(m_attr.Get()) if (m_attr and m_attr.IsValid() and m_attr.Get() is not None) else 0.0
                            return (float(c[0]), float(c[1]), float(c[2])), rv, mv
        except Exception:
            pass
        try:
            dc = UsdGeom.Gprim(prim).GetDisplayColorAttr().Get()
            if dc and len(dc) > 0:
                c = dc[0]
                return (float(c[0]), float(c[1]), float(c[2])), 0.5, 0.0
        except Exception:
            pass
        return (0.72, 0.72, 0.72), 0.5, 0.0

    def sync_stage(self, stage: Any) -> bool:
        if stage is None or not self._ensure_engine():
            return False
        from pxr import Gf, UsdGeom  # type: ignore
        from compat.isaaclab_radeon_renderer import (
            RptLightDesc,
            RptMaterialDesc,
            RptMeshDesc,
            _default_studio_lights,
            _extract_usd_lights,
            _extract_usd_pbr_materials,
            _load_image_rgba32f,
        )

        # Quick signature check to avoid full BLAS rebuild when only transforms changed
        geom_prims: list[tuple[Any, str]] = []
        light_sig: list[tuple[Any, ...]] = []
        for prim in stage.Traverse():
            if not prim.IsActive():
                continue
            tname = prim.GetTypeName()
            if "Light" in tname:
                def _la(nm: str) -> Any:
                    a = prim.GetAttribute(nm)
                    return a.Get() if (a and a.IsValid()) else None
                col_v = _la("inputs:color") or _la("color")
                col_t = (round(float(col_v[0]), 3), round(float(col_v[1]), 3), round(float(col_v[2]), 3)) if col_v is not None else None
                light_sig.append((
                    str(prim.GetPath()),
                    tname,
                    _la("inputs:intensity") or _la("intensity"),
                    _la("inputs:exposure") or _la("exposure"),
                    col_t,
                    _la("inputs:shaping:cone:angle") or _la("shaping:cone:angle"),
                    _la("inputs:shaping:cone:softness") or _la("shaping:cone:softness"),
                    _la("inputs:shaping:focus") or _la("shaping:focus"),
                ))
                continue
            if not prim.IsA(UsdGeom.Gprim):
                continue
            img = UsdGeom.Imageable(prim)
            if img.ComputeVisibility() == UsdGeom.Tokens.invisible:
                continue
            if img.ComputePurpose() in (UsdGeom.Tokens.guide, UsdGeom.Tokens.proxy):
                continue
            if tname in ("Mesh", "Cube", "Sphere", "Cylinder", "Cone", "Plane"):
                geom_prims.append((prim, tname))

        sig = (id(stage), tuple((str(p.GetPath()), tn) for p, tn in geom_prims), tuple(light_sig))
        xcache = UsdGeom.XformCache()
        stage_rt, fabric_hier = _resolve_fabric_hierarchy(stage)

        if sig == self._scene_sig and self._uploaded_prims:
            # Fast O(N) transform-only TLAS update!
            n_inst = len(self._uploaded_prims)
            xforms = np.empty((n_inst, 12), dtype=np.float32)
            for idx, (prim, local_sc) in enumerate(zip(self._uploaded_prims, self._uploaded_local_scales)):
                m = _get_world_xform_usd_or_fabric(prim, xcache, stage_rt, fabric_hier)
                # USD row-vector matrix -> column-vector 3x4 row-major
                rot_sc = np.array(
                    [
                        [m[0][0] * local_sc[0], m[1][0] * local_sc[1], m[2][0] * local_sc[2]],
                        [m[0][1] * local_sc[0], m[1][1] * local_sc[1], m[2][1] * local_sc[2]],
                        [m[0][2] * local_sc[0], m[1][2] * local_sc[1], m[2][2] * local_sc[2]],
                    ],
                    dtype=np.float32,
                )
                tr = np.array([m[3][0], m[3][1], m[3][2]], dtype=np.float32)
                xforms[idx, 0:3] = rot_sc[0]
                xforms[idx, 3] = tr[0]
                xforms[idx, 4:7] = rot_sc[1]
                xforms[idx, 7] = tr[1]
                xforms[idx, 8:11] = rot_sc[2]
                xforms[idx, 11] = tr[2]
                w4 = np.eye(4, dtype=np.float32)
                w4[:3, :3] = rot_sc
                w4[:3, 3] = tr
                self._prim_world_xforms[idx + 1] = w4
            self._lib.rpt_update_transforms(
                self._engine,
                xforms.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_uint32(n_inst),
            )
            return True

        # Full scene upload
        lights, dome_tint, dome_hdri_path = _extract_usd_lights(stage)
        if not lights:
            lights, dome_tint = _default_studio_lights()
        usd_mat_map = _extract_usd_pbr_materials(stage)

        tex_arrays: list[np.ndarray] = []
        tex_w: list[int] = []
        tex_h: list[int] = []
        tex_srgb: list[int] = []
        tex_cache: dict[str, int] = {}
        env_tex_id = -1
        if dome_hdri_path:
            hdr = _load_image_rgba32f(dome_hdri_path)
            if hdr is not None:
                env_tex_id = len(tex_arrays)
                tex_arrays.append(hdr)
                tex_h.append(int(hdr.shape[0]))
                tex_w.append(int(hdr.shape[1]))
                tex_srgb.append(0 if dome_hdri_path.lower().endswith((".hdr", ".exr")) else 1)
        for props in usd_mat_map.values():
            for tkey, is_srgb in (("albedo_tex", 1), ("normal_tex", 0), ("roughness_tex", 0), ("metallic_tex", 0)):
                tp = props.get(tkey)
                if tp and tp not in tex_cache:
                    im = _load_image_rgba32f(tp)
                    if im is not None:
                        tex_cache[tp] = len(tex_arrays)
                        tex_arrays.append(im)
                        tex_h.append(int(im.shape[0]))
                        tex_w.append(int(im.shape[1]))
                        tex_srgb.append(is_srgb)
        if tex_arrays:
            nt = len(tex_arrays)
            self._lib.rpt_upload_textures(
                self._engine,
                nt,
                (ctypes.c_uint32 * nt)(*tex_w),
                (ctypes.c_uint32 * nt)(*tex_h),
                (ctypes.c_uint32 * nt)(*tex_srgb),
                (ctypes.POINTER(ctypes.c_float) * nt)(*[a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for a in tex_arrays]),
                env_tex_id,
            )

        keep_alive: list[np.ndarray] = []
        mesh_descs: list[Any] = []
        mat_descs: list[Any] = []
        mat_cache: dict[tuple[Any, ...], int] = {}
        prim_paths: dict[int, str] = {}
        prim_bounds: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        prim_xforms: dict[int, np.ndarray] = {}
        uploaded_prims: list[Any] = []
        uploaded_scales: list[np.ndarray] = []

        def _get_mat_id(col: tuple[float, float, float], rough: float, metal: float) -> int:
            key = (round(col[0], 4), round(col[1], 4), round(col[2], 4), round(rough, 3), round(metal, 3))
            if key in mat_cache:
                return mat_cache[key]
            md = RptMaterialDesc()
            md.albedo[0], md.albedo[1], md.albedo[2] = float(col[0]), float(col[1]), float(col[2])
            md.metallic = float(np.clip(metal, 0.0, 1.0))
            md.roughness = float(np.clip(rough, 0.04, 1.0))
            md.ior = 1.5
            md.transmission = 0.0
            md.clearcoat = 0.0
            md.emissive[0] = md.emissive[1] = md.emissive[2] = 0.0
            md.emissive_strength = 0.0
            md.tex_ids[0] = md.tex_ids[1] = md.tex_ids[2] = md.tex_ids[3] = -1
            md.opacity_tex_id = md.emissive_tex_id = md.ao_tex_id = -1
            md.opacity_flags = 0
            md.opacity_const = 1.0
            md.opacity_threshold = 0.5
            md.bump_factor = 1.0
            md.ao_strength = 1.0
            mid = len(mat_descs)
            mat_descs.append(md)
            mat_cache[key] = mid
            return mid

        for prim, tname in geom_prims:
            local_sc = np.array([1.0, 1.0, 1.0], dtype=np.float32)
            geom_key = 0
            pos_arr: np.ndarray
            nrm_arr: np.ndarray | None = None
            uv_arr: np.ndarray | None = None
            idx_arr: np.ndarray

            if tname == "Cube":
                sz = float(UsdGeom.Cube(prim).GetSizeAttr().Get() or 2.0)
                local_sc = np.array([sz, sz, sz], dtype=np.float32)
                pos_arr, nrm_arr, uv_arr, idx_arr = _unit_cube_mesh()
                geom_key = 1
            elif tname == "Sphere":
                rad = float(UsdGeom.Sphere(prim).GetRadiusAttr().Get() or 1.0)
                local_sc = np.array([rad, rad, rad], dtype=np.float32)
                pos_arr, nrm_arr, uv_arr, idx_arr = _unit_sphere_mesh()
                geom_key = 2
            elif tname == "Cylinder":
                cyl = UsdGeom.Cylinder(prim)
                rad = float(cyl.GetRadiusAttr().Get() or 1.0)
                ht = float(cyl.GetHeightAttr().Get() or 2.0)
                local_sc = np.array([rad, rad, ht], dtype=np.float32)
                pos_arr, nrm_arr, uv_arr, idx_arr = _unit_cylinder_mesh()
                geom_key = 3
            elif tname == "Cone":
                cn = UsdGeom.Cone(prim)
                rad = float(cn.GetRadiusAttr().Get() or 1.0)
                ht = float(cn.GetHeightAttr().Get() or 2.0)
                local_sc = np.array([rad, rad, ht], dtype=np.float32)
                pos_arr, nrm_arr, uv_arr, idx_arr = _unit_cone_mesh()
                geom_key = 4
            elif tname == "Plane":
                pl = UsdGeom.Plane(prim)
                w_p = float(pl.GetWidthAttr().Get() or 2.0)
                l_p = float(pl.GetLengthAttr().Get() or 2.0)
                local_sc = np.array([w_p, l_p, 1.0], dtype=np.float32)
                pos_arr, nrm_arr, uv_arr, idx_arr = _unit_plane_mesh()
                geom_key = 5
            else:
                mesh = UsdGeom.Mesh(prim)
                pts = mesh.GetPointsAttr().Get()
                counts = mesh.GetFaceVertexCountsAttr().Get()
                indices = mesh.GetFaceVertexIndicesAttr().Get()
                if not pts or not counts or not indices:
                    continue
                pos_arr = np.ascontiguousarray(np.asarray(pts, dtype=np.float32).reshape(-1, 3))
                orient = mesh.GetOrientationAttr().Get()
                flip = str(orient) == "leftHanded"
                tri_list: list[int] = []
                n_pts = int(pos_arr.shape[0])
                n_idx = len(indices)
                cur = 0
                for c in counts:
                    ci = int(c)
                    if ci >= 3 and cur + ci <= n_idx:
                        i0 = int(indices[cur])
                        if 0 <= i0 < n_pts:
                            for k in range(1, ci - 1):
                                i1 = int(indices[cur + k])
                                i2 = int(indices[cur + k + 1])
                                if 0 <= i1 < n_pts and 0 <= i2 < n_pts:
                                    if flip:
                                        tri_list.extend([i0, i2, i1])
                                    else:
                                        tri_list.extend([i0, i1, i2])
                    cur += max(0, ci)
                if not tri_list:
                    continue
                idx_arr = np.ascontiguousarray(np.asarray(tri_list, dtype=np.uint32))
                raw_nrm = mesh.GetNormalsAttr().Get()
                if raw_nrm and len(raw_nrm) == n_pts:
                    nrm_arr = np.ascontiguousarray(np.asarray(raw_nrm, dtype=np.float32).reshape(-1, 3))
                for uv_name in ("primvars:st", "primvars:uv", "primvars:st0"):
                    ua = prim.GetAttribute(uv_name)
                    if ua and ua.IsValid():
                        uv_val = ua.Get()
                        if uv_val and len(uv_val) == n_pts:
                            uv_arr = np.ascontiguousarray(np.asarray(uv_val, dtype=np.float32).reshape(-1, 2))
                            break
                h = hashlib.blake2b(pos_arr.tobytes() + idx_arr.tobytes(), digest_size=8).digest()
                geom_key = int.from_bytes(h, "little") or 99

            keep_alive.append(pos_arr)
            keep_alive.append(idx_arr)
            if nrm_arr is not None:
                keep_alive.append(nrm_arr)
            if uv_arr is not None:
                keep_alive.append(uv_arr)

            col, rough, metal = self._extract_prim_material_color(prim, usd_mat_map)
            mat_id = _get_mat_id(col, rough, metal)
            pid = len(uploaded_prims) + 1
            ppath = str(prim.GetPath())
            prim_paths[pid] = ppath
            prim_bounds[pid] = (pos_arr.min(axis=0).copy(), pos_arr.max(axis=0).copy())

            m = _get_world_xform_usd_or_fabric(prim, xcache, stage_rt, fabric_hier)
            rot_sc = np.array(
                [
                    [m[0][0] * local_sc[0], m[1][0] * local_sc[1], m[2][0] * local_sc[2]],
                    [m[0][1] * local_sc[0], m[1][1] * local_sc[1], m[2][1] * local_sc[2]],
                    [m[0][2] * local_sc[0], m[1][2] * local_sc[1], m[2][2] * local_sc[2]],
                ],
                dtype=np.float32,
            )
            tr = np.array([m[3][0], m[3][1], m[3][2]], dtype=np.float32)
            w4 = np.eye(4, dtype=np.float32)
            w4[:3, :3] = rot_sc
            w4[:3, 3] = tr
            prim_xforms[pid] = w4

            md = RptMeshDesc()
            md.geometry_key = int(geom_key)
            md.positions = pos_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            md.normals = nrm_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if nrm_arr is not None else None
            md.uvs = uv_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if uv_arr is not None else None
            md.uvs1 = None
            md.display_colors = None
            md.num_verts = int(pos_arr.shape[0])
            md.indices = idx_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
            md.num_indices = int(idx_arr.size)
            md.material_id = int(mat_id)
            md.material_bound = 1
            md.prim_id = int(pid)
            md.instance_id = int(pid)
            md.transform[0], md.transform[1], md.transform[2], md.transform[3] = (
                float(rot_sc[0, 0]), float(rot_sc[0, 1]), float(rot_sc[0, 2]), float(tr[0])
            )
            md.transform[4], md.transform[5], md.transform[6], md.transform[7] = (
                float(rot_sc[1, 0]), float(rot_sc[1, 1]), float(rot_sc[1, 2]), float(tr[1])
            )
            md.transform[8], md.transform[9], md.transform[10], md.transform[11] = (
                float(rot_sc[2, 0]), float(rot_sc[2, 1]), float(rot_sc[2, 2]), float(tr[2])
            )
            mesh_descs.append(md)
            uploaded_prims.append(prim)
            uploaded_scales.append(local_sc)

        if not mesh_descs:
            return False
        if not mat_descs:
            _get_mat_id((0.65, 0.65, 0.65), 0.5, 0.0)

        ok = self._lib.rpt_upload_scene(
            self._engine,
            len(mesh_descs),
            (RptMeshDesc * len(mesh_descs))(*mesh_descs),
            len(mat_descs),
            (RptMaterialDesc * len(mat_descs))(*mat_descs),
            len(lights),
            (RptLightDesc * len(lights))(*lights) if lights else None,
            (ctypes.c_float * 3)(*dome_tint),
        )
        if ok != 1:
            return False
        self._stage = stage
        self._scene_sig = sig
        self._prim_paths = prim_paths
        self._prim_local_bounds = prim_bounds
        self._prim_world_xforms = prim_xforms
        self._uploaded_prims = uploaded_prims
        self._uploaded_local_scales = uploaded_scales
        return True

    def render_camera(
        self,
        stage: Any,
        cam_prim: Any,
        width: int,
        height: int,
        *,
        fallback_pos: np.ndarray | None = None,
        fallback_quat_wxyz: np.ndarray | None = None,
        fallback_K: np.ndarray | None = None,
        spp: int | None = None,
        max_bounces: int = 4,
    ) -> dict[str, Any] | None:
        if not self.sync_stage(stage):
            return None
        from pxr import UsdGeom  # type: ignore

        w = max(1, int(width))
        h = max(1, int(height))

        # Camera world-to-view & view-to-world matrices (column-major GLSL mat4)
        if cam_prim is not None and cam_prim.IsValid():
            xcache = UsdGeom.XformCache()
            stage_rt, fabric_hier = _resolve_fabric_hierarchy(stage)
            m_usd = _get_world_xform_usd_or_fabric(cam_prim, xcache, stage_rt, fabric_hier)
            # USD uses row vectors: v_world = v_local * M_usd -> column-vector M_col = M_usd^T
            view_to_world = np.array(
                [[m_usd[c][r] for c in range(4)] for r in range(4)],
                dtype=np.float64,
            )
            cam_obj = UsdGeom.Camera(cam_prim)
            fl = float(cam_obj.GetFocalLengthAttr().Get() or 24.0)
            hap = float(cam_obj.GetHorizontalApertureAttr().Get() or 20.955)
            vap = float(cam_obj.GetVerticalApertureAttr().Get() or (hap * float(h) / float(w)))
            clip_attr = cam_obj.GetClippingRangeAttr().Get()
            near_c = float(clip_attr[0]) if (clip_attr is not None and float(clip_attr[0]) > 1e-5) else 0.05
            far_c = float(clip_attr[1]) if (clip_attr is not None and float(clip_attr[1]) > near_c + 1e-2) else 1000.0
            fx = float(w) * fl / max(hap, 1e-6)
            fy = float(h) * fl / max(vap, 1e-6)
            cx = float(w) * 0.5
            cy = float(h) * 0.5
            dist = read_usd_camera_distortion(cam_prim, w, h)
        else:
            from isaac_radeon_sensors import _quat_wxyz_to_rot_matrix

            view_to_world = np.eye(4, dtype=np.float64)
            if fallback_quat_wxyz is not None:
                view_to_world[:3, :3] = _quat_wxyz_to_rot_matrix(tuple(float(v) for v in fallback_quat_wxyz))
            if fallback_pos is not None:
                view_to_world[:3, 3] = np.asarray(fallback_pos, dtype=np.float64).reshape(3)
            near_c, far_c = 0.05, 1000.0
            if fallback_K is not None:
                fx, fy = float(fallback_K[0, 0]), float(fallback_K[1, 1])
                cx, cy = float(fallback_K[0, 2]), float(fallback_K[1, 2])
            else:
                fx = fy = float(w)
                cx, cy = float(w) * 0.5, float(h) * 0.5
            dist = {"model_id": 0}

        # Normalize rotation columns to prevent non-unit camera scale skew
        for c in range(3):
            n = float(np.linalg.norm(view_to_world[:3, c]))
            if n > 1e-8:
                view_to_world[:3, c] /= n

        world_to_view = np.linalg.inv(view_to_world)
        # OpenGL / USD right-handed perspective projection matrix (-Z forward, NDC z in [-1, 1])
        proj = np.zeros((4, 4), dtype=np.float64)
        proj[0, 0] = 2.0 * fx / float(w)
        proj[1, 1] = 2.0 * fy / float(h)
        proj[0, 2] = 1.0 - 2.0 * cx / float(w)
        proj[1, 2] = 2.0 * cy / float(h) - 1.0
        proj[2, 2] = -(far_c + near_c) / max(far_c - near_c, 1e-4)
        proj[2, 3] = -(2.0 * far_c * near_c) / max(far_c - near_c, 1e-4)
        proj[3, 2] = -1.0
        inv_proj = np.linalg.inv(proj)
        view_proj = proj @ world_to_view

        # GLSL mat4 is column-major (Fortran order of column-vector 4x4 matrix)
        inv_view_cm = np.ascontiguousarray(view_to_world.T.astype(np.float32).reshape(16))
        inv_proj_cm = np.ascontiguousarray(inv_proj.T.astype(np.float32).reshape(16))
        view_proj_cm = np.ascontiguousarray(view_proj.T.astype(np.float32).reshape(16))

        if hasattr(self._lib, "rpt_set_camera_distortion"):
            self._lib.rpt_set_camera_distortion(
                self._engine,
                ctypes.c_int32(int(dist.get("model_id", 0))),
                ctypes.c_float(float(dist.get("fx", 0.0))),
                ctypes.c_float(float(dist.get("fy", 0.0))),
                ctypes.c_float(float(dist.get("cx", 0.0))),
                ctypes.c_float(float(dist.get("cy", 0.0))),
                ctypes.c_float(float(dist.get("k1", 0.0))),
                ctypes.c_float(float(dist.get("k2", 0.0))),
                ctypes.c_float(float(dist.get("k3", 0.0))),
                ctypes.c_float(float(dist.get("k4", 0.0))),
                ctypes.c_float(float(dist.get("k5", 0.0))),
                ctypes.c_float(float(dist.get("k6", 0.0))),
                ctypes.c_float(float(dist.get("p1", 0.0))),
                ctypes.c_float(float(dist.get("p2", 0.0))),
                ctypes.c_float(float(dist.get("src_width", float(w)))),
                ctypes.c_float(float(dist.get("src_height", float(h)))),
                ctypes.c_float(float(dist.get("max_fov_rad", 1.56))),
            )
        if hasattr(self._lib, "rpt_set_camera_clip_range"):
            self._lib.rpt_set_camera_clip_range(self._engine, ctypes.c_float(near_c), ctypes.c_float(far_c))

        # Reset accumulation so each sensor snapshot reflects current camera/pose cleanly
        self._lib.rpt_reset_accumulation(self._engine, 1)

        out_rgba = np.empty((h, w, 4), dtype=np.uint8)
        out_lin_depth = np.empty((h, w), dtype=np.float32)
        out_normal4 = np.empty((h, w, 4), dtype=np.float32)
        out_prim_id = np.empty((h, w), dtype=np.int32)
        out_inst_id = np.empty((h, w), dtype=np.int32)

        z_up = 1
        try:
            if str(UsdGeom.GetStageUpAxis(stage)).upper() == "Y":
                z_up = 0
        except Exception:
            pass
        eff_spp = int(spp) if spp is not None else max(1, int(os.environ.get("ISAAC_RADEON_SENSOR_SPP", "8")))

        t0 = time.perf_counter()
        ok = self._lib.rpt_render_frame_aovs(
            self._engine,
            ctypes.c_uint32(w),
            ctypes.c_uint32(h),
            inv_view_cm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            inv_proj_cm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            view_proj_cm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_uint32(eff_spp),
            ctypes.c_uint32(max_bounces),
            ctypes.c_float(1.0),
            ctypes.c_int(1),
            ctypes.c_int(z_up),
            ctypes.c_int(0),
            out_rgba.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_lin_depth.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_normal4.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_prim_id.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_inst_id.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        ray_ms = (time.perf_counter() - t0) * 1000.0
        if ok != 1:
            return None

        # Compute exact camera-space ray directions for planar depth & world pointcloud
        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        dirs_cam, ray_valid = compute_distorted_camera_rays(w, h, K, dist)
        rot_w = view_to_world[:3, :3].astype(np.float32)
        cam_origin = view_to_world[:3, 3].astype(np.float32)
        dirs_world = dirs_cam @ rot_w.T
        z_scale = np.abs(dirs_cam[:, 2]).reshape(h, w)

        miss = (~ray_valid.reshape(h, w)) | (out_prim_id <= 0) | (~np.isfinite(out_lin_depth)) | (out_lin_depth > 5e4)
        dist_cam = np.where(miss, np.float32(np.inf), out_lin_depth).astype(np.float32)
        dist_plane = np.where(miss, np.float32(np.inf), out_lin_depth * z_scale).astype(np.float32)

        hit_flat = ~miss.reshape(-1)
        if np.any(hit_flat):
            pointcloud = (cam_origin[None, :] + out_lin_depth.reshape(-1)[hit_flat, None] * dirs_world[hit_flat]).astype(np.float32)
        else:
            pointcloud = np.zeros((0, 3), dtype=np.float32)

        # Clean unit normals (xyz) + alpha=1 on hits
        normals_hw = out_normal4[..., :3].copy()
        normals_hw[miss] = 0.0
        normals4_hw = np.zeros((h, w, 4), dtype=np.float32)
        normals4_hw[..., :3] = normals_hw
        normals4_hw[..., 3] = np.where(miss, 0.0, 1.0).astype(np.float32)

        return {
            "rgba": out_rgba,
            "rgb": out_rgba[..., :3].copy(),
            "distance_to_camera": dist_cam,
            "distance_to_image_plane": dist_plane,
            "normals": normals_hw,
            "normals4": normals4_hw,
            "prim_id": out_prim_id,
            "instance_id": out_inst_id,
            "pointcloud": pointcloud,
            "id_to_path": dict(self._prim_paths),
            "prim_bounds": dict(self._prim_local_bounds),
            "prim_xforms": dict(self._prim_world_xforms),
            "view_proj": view_proj.astype(np.float32),
            "world_to_view": world_to_view.astype(np.float32),
            "view_to_world": view_to_world.astype(np.float32),
            "distortion": dist,
            "backend": "HdRadeonPathTracer-Vulkan",
            "ray_time_ms": ray_ms,
        }


_SHARED_PT_SESSION: _UsdPathTracerSession | None = None


def get_shared_usd_pathtracer_session() -> _UsdPathTracerSession:
    global _SHARED_PT_SESSION
    if _SHARED_PT_SESSION is None:
        _SHARED_PT_SESSION = _UsdPathTracerSession()
    return _SHARED_PT_SESSION


def compute_bboxes_3d_and_loose_2d(
    inst_ids: np.ndarray,
    inst_to_sem: dict[int, int],
    id_to_path: dict[int, str],
    prim_bounds: dict[int, tuple[np.ndarray, np.ndarray]],
    prim_xforms: dict[int, np.ndarray],
    view_proj: np.ndarray | None,
) -> tuple[np.ndarray, list[str], np.ndarray, list[str]]:
    """Compute Replicator-compatible `bounding_box_3d` and `bounding_box_2d_loose` from visible prims."""
    h, w = int(inst_ids.shape[0]), int(inst_ids.shape[1])
    rows_3d: list[tuple[Any, ...]] = []
    paths_3d: list[str] = []
    rows_loose: list[tuple[int, int, int, int, int, float]] = []
    paths_loose: list[str] = []

    for raw_id in np.unique(inst_ids):
        iid = int(raw_id)
        if iid <= 0:
            continue
        sem_id = int(inst_to_sem.get(iid, 0))
        ppath = id_to_path.get(iid, "")
        bmin, bmax = prim_bounds.get(iid, (np.array([-0.5, -0.5, -0.5], dtype=np.float32), np.array([0.5, 0.5, 0.5], dtype=np.float32)))
        w4 = prim_xforms.get(iid, np.eye(4, dtype=np.float32))
        rows_3d.append(
            (
                sem_id,
                float(bmin[0]),
                float(bmin[1]),
                float(bmin[2]),
                float(bmax[0]),
                float(bmax[1]),
                float(bmax[2]),
                w4.astype(np.float32),
                0.0,
            )
        )
        paths_3d.append(ppath)

        if view_proj is not None:
            corners = np.array(
                [
                    [x, y, z, 1.0]
                    for x in (bmin[0], bmax[0])
                    for y in (bmin[1], bmax[1])
                    for z in (bmin[2], bmax[2])
                ],
                dtype=np.float32,
            )
            world_c = corners @ w4.T
            clip_c = world_c @ view_proj.T
            valid_c = clip_c[:, 3] > 1e-5
            if np.any(valid_c):
                ndc = clip_c[valid_c, :2] / clip_c[valid_c, 3:4]
                px = np.clip((ndc[:, 0] * 0.5 + 0.5) * float(w), 0.0, float(w - 1))
                py = np.clip((0.5 - ndc[:, 1] * 0.5) * float(h), 0.0, float(h - 1))
                rows_loose.append((sem_id, int(px.min()), int(py.min()), int(px.max()), int(py.max()), 0.0))
                paths_loose.append(ppath)
                continue
        ys, xs = np.nonzero(inst_ids == iid)
        if xs.size > 0:
            rows_loose.append((sem_id, int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()), 0.0))
            paths_loose.append(ppath)

    arr_3d = np.array(rows_3d, dtype=BBOX_3D_DTYPE) if rows_3d else np.zeros((0,), dtype=BBOX_3D_DTYPE)
    arr_loose = np.array(rows_loose, dtype=BBOX_2D_DTYPE) if rows_loose else np.zeros((0,), dtype=BBOX_2D_DTYPE)
    return arr_3d, paths_3d, arr_loose, paths_loose


# ── Isaac Sim 6.0.1 `isaacsim.sensors.experimental.rtx` Adapters (WP2) ───────

def _set_usd_attr_typed(prim: Any, name: str, value: Any) -> None:
    from pxr import Gf, Sdf  # type: ignore

    existing = prim.GetAttribute(name)
    if existing and existing.IsValid():
        try:
            existing.Set(value)
            return
        except Exception:
            pass
    if isinstance(value, bool):
        prim.CreateAttribute(name, Sdf.ValueTypeNames.Bool).Set(value)
    elif isinstance(value, int):
        prim.CreateAttribute(name, Sdf.ValueTypeNames.Int).Set(value)
    elif isinstance(value, float):
        prim.CreateAttribute(name, Sdf.ValueTypeNames.Float).Set(value)
    elif isinstance(value, Gf.Vec2i):
        prim.CreateAttribute(name, Sdf.ValueTypeNames.Int2).Set(value)
    elif isinstance(value, Gf.Vec2f):
        prim.CreateAttribute(name, Sdf.ValueTypeNames.Float2).Set(value)
    elif isinstance(value, (Gf.Vec3f, Gf.Vec3d)):
        prim.CreateAttribute(name, Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(float(value[0]), float(value[1]), float(value[2])))
    elif isinstance(value, (list, tuple)) and len(value) == 2 and all(isinstance(x, int) for x in value):
        prim.CreateAttribute(name, Sdf.ValueTypeNames.Int2).Set(Gf.Vec2i(int(value[0]), int(value[1])))
    elif isinstance(value, (list, tuple)) and len(value) == 2 and all(isinstance(x, (int, float)) for x in value):
        prim.CreateAttribute(name, Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(float(value[0]), float(value[1])))
    else:
        prim.CreateAttribute(name, Sdf.ValueTypeNames.String).Set(str(value))


def _coerce_vec_n(val: Any, dim: int) -> np.ndarray | None:
    if val is None:
        return None
    if hasattr(val, "numpy"):
        arr = np.asarray(val.numpy(), dtype=np.float64)
    else:
        arr = np.asarray(val, dtype=np.float64)
    arr = arr.reshape(-1)
    if arr.size < dim:
        return None
    return arr[:dim]


class _RadeonCameraOpticalHandle:
    """Lightweight `.camera` handle matching `RtxCamera.camera` optical accessors."""

    def __init__(self, prim: Any) -> None:
        self._prim = prim

    def enforce_square_pixels(self, resolution: tuple[int, int], modes: str = "horizontal") -> None:
        if self._prim is None:
            return
        try:
            from pxr import UsdGeom  # type: ignore

            h, w = int(resolution[0]), int(resolution[1])
            if h <= 0 or w <= 0:
                return
            cam = UsdGeom.Camera(self._prim)
            hap = float(cam.GetHorizontalApertureAttr().Get() or 20.955)
            vap = float(cam.GetVerticalApertureAttr().Get() or (hap * h / w))
            if modes == "vertical":
                cam.CreateHorizontalApertureAttr().Set(vap * (float(w) / float(h)))
            else:
                cam.CreateVerticalApertureAttr().Set(hap * (float(h) / float(w)))
        except Exception:
            pass

    def set_focal_lengths(self, focal_length_mm: float) -> None:
        if self._prim is not None:
            from pxr import UsdGeom  # type: ignore

            UsdGeom.Camera(self._prim).CreateFocalLengthAttr().Set(float(focal_length_mm))

    def set_clipping_ranges(self, near: float, far: float) -> None:
        if self._prim is not None:
            from pxr import Gf, UsdGeom  # type: ignore

            UsdGeom.Camera(self._prim).CreateClippingRangeAttr().Set(Gf.Vec2f(float(near), float(far)))


class RadeonRtxCamera:
    """Drop-in AMD Radeon adapter matching `isaacsim.sensors.experimental.rtx.RtxCamera`."""

    def __init__(
        self,
        path: str,
        *,
        tick_rate: float | None = None,
        schemas: list[str] | None = None,
        attributes: dict[str, Any] | None = None,
        positions: Any = None,
        translations: Any = None,
        orientations: Any = None,
        scales: Any = None,
        reset_xform_op_properties: bool = True,
        **kwargs: Any,
    ) -> None:
        del reset_xform_op_properties, kwargs
        self.paths = [str(path)]
        self.prims: list[Any] = []
        self._stage: Any = None
        self._camera_handle = _RadeonCameraOpticalHandle(None)

        try:
            import omni.usd  # type: ignore
            from pxr import Gf, Sdf, Tf, UsdGeom  # type: ignore

            stage = omni.usd.get_context().get_stage()
            if stage is not None:
                self._stage = stage
                prim = stage.GetPrimAtPath(self.paths[0])
                if not prim or not prim.IsValid():
                    cam = UsdGeom.Camera.Define(stage, self.paths[0])
                    prim = cam.GetPrim()
                    cam.CreateFocalLengthAttr().Set(24.0)
                    cam.CreateHorizontalApertureAttr().Set(20.955)
                    cam.CreateClippingRangeAttr().Set(Gf.Vec2f(0.05, 1000.0))
                self.prims = [prim]
                self._camera_handle = _RadeonCameraOpticalHandle(prim)

                has_lens_schema = False
                for sch in (schemas or []):
                    s_name = str(sch)
                    if "OmniLensDistortion" in s_name:
                        has_lens_schema = True
                    try:
                        tf_type = Tf.Type.FindByName(s_name)
                        if tf_type and not tf_type.IsUnknown():
                            prim.ApplyAPI(tf_type)
                    except Exception:
                        pass

                if tick_rate is not None:
                    _set_usd_attr_typed(prim, "omni:sensor:tickRate", float(tick_rate))

                if has_lens_schema or any(str(k).startswith("omni:lensdistortion:") for k in (attributes or {})):
                    if not prim.GetAttribute("omni:lensdistortion:model").IsValid():
                        prim.CreateAttribute("omni:lensdistortion:model", Sdf.ValueTypeNames.Token).Set("")

                for k, v in (attributes or {}).items():
                    _set_usd_attr_typed(prim, str(k), v)

                pos_vec = _coerce_vec_n(translations if translations is not None else positions, 3)
                ori_vec = _coerce_vec_n(orientations, 4)
                scl_vec = _coerce_vec_n(scales, 3)
                if pos_vec is not None or ori_vec is not None or scl_vec is not None:
                    xf = UsdGeom.Xformable(prim)
                    xf.ClearXformOpOrder()
                    if pos_vec is not None:
                        xf.AddTranslateOp().Set(Gf.Vec3d(float(pos_vec[0]), float(pos_vec[1]), float(pos_vec[2])))
                    if ori_vec is not None:
                        xf.AddOrientOp().Set(
                            Gf.Quatf(float(ori_vec[0]), Gf.Vec3f(float(ori_vec[1]), float(ori_vec[2]), float(ori_vec[3])))
                        )
                    if scl_vec is not None:
                        xf.AddScaleOp().Set(Gf.Vec3f(float(scl_vec[0]), float(scl_vec[1]), float(scl_vec[2])))
        except Exception:
            pass

    @property
    def camera(self) -> _RadeonCameraOpticalHandle:
        return self._camera_handle


def _to_warp_or_numpy(arr_np: np.ndarray, *, out: Any = None, device: str | None = None) -> Any:
    """Convert numpy array into Warp `cuda:0` array (or fill caller's pre-allocated `out=`)."""
    arr = np.ascontiguousarray(arr_np)
    try:
        import warp as wp  # type: ignore

        if out is not None and isinstance(out, wp.array):
            src_cpu = wp.array(arr, dtype=out.dtype, device="cpu")
            wp.copy(out, src_cpu)
            return out
        if device == "cpu":
            return wp.array(arr, device="cpu")
        target = device or ("cuda:0" if wp.is_cuda_available() else "cpu")
        return wp.array(arr, device=target)
    except Exception:
        if out is not None and isinstance(out, np.ndarray):
            np.copyto(out, arr)
            return out
        return arr


class RadeonCameraSensor:
    """Drop-in AMD Radeon adapter matching `isaacsim.sensors.experimental.rtx.CameraSensor`.

    Uses OpenCV/NumPy `resolution=(height, width)` convention and returns `(wp.array, info_dict)`
    on `cuda:0` by default (supporting pre-allocated `out=` Warp arrays and GPU lens distortion).
    """

    _CPU_PASSTHROUGH_ANNOTATORS = frozenset(
        {"bounding_box_2d_tight", "bounding_box_2d_loose", "bounding_box_3d"}
    )

    def __init__(
        self,
        path: str | RadeonRtxCamera,
        *,
        resolution: tuple[int, int],
        annotators: str | list[str] | None = None,
        writers: str | list[str] | None = None,
        render_vars: list[str] | None = None,
    ) -> None:
        del render_vars
        self._resolution = (max(1, int(resolution[0])), max(1, int(resolution[1])))  # (H, W)
        if isinstance(path, RadeonRtxCamera):
            self._rtx_camera = path
        else:
            self._rtx_camera = RadeonRtxCamera(str(path))
        self._rtx_camera.camera.enforce_square_pixels(self._resolution, modes="horizontal")
        self._annotators: list[str] = []
        if annotators is not None:
            self.attach_annotators(annotators)
        self._writers: list[Any] = list(writers) if isinstance(writers, (list, tuple)) else ([writers] if writers else [])
        self._prev_view_proj: np.ndarray | None = None
        self._prev_hit_world: np.ndarray | None = None
        self._fallback_cam: Any = None

    @property
    def camera(self) -> _RadeonCameraOpticalHandle:
        return self._rtx_camera.camera

    @property
    def authoring_object(self) -> RadeonRtxCamera:
        return self._rtx_camera

    @property
    def resolution(self) -> tuple[int, int]:
        return self._resolution

    def attach_annotators(self, annotators: str | list[str]) -> dict[str, Any]:
        names = [annotators] if isinstance(annotators, str) else list(annotators)
        for n in names:
            if n not in self._annotators:
                self._annotators.append(str(n))
        return {n: n for n in names}

    def close(self) -> None:
        if self._fallback_cam is not None:
            try:
                self._fallback_cam.close()
            except Exception:
                pass
            self._fallback_cam = None

    def _get_stage_and_prim(self) -> tuple[Any, Any]:
        stage = self._rtx_camera._stage
        if stage is None:
            try:
                import omni.usd  # type: ignore

                stage = omni.usd.get_context().get_stage()
            except Exception:
                stage = None
        prim = self._rtx_camera.prims[0] if self._rtx_camera.prims else None
        if (prim is None or not prim.IsValid()) and stage is not None:
            prim = stage.GetPrimAtPath(self._rtx_camera.paths[0])
        return stage, prim

    def _render_all(self) -> dict[str, Any]:
        from isaac_radeon_sensors import (
            RadeonCamera,
            _compute_tight_bboxes_2d,
            _extract_semantic_label_usd,
        )

        h, w = self._resolution
        stage, cam_prim = self._get_stage_and_prim()
        pt_out = get_shared_usd_pathtracer_session().render_camera(stage, cam_prim, w, h)
        if pt_out is not None:
            id_to_path = pt_out["id_to_path"]
            prim_id_hw = pt_out["prim_id"]
            inst_id_hw = np.where(prim_id_hw > 0, prim_id_hw, 0).astype(np.uint32)
            inst_id_labels = {"0": "BACKGROUND", **{str(cid): pp for cid, pp in id_to_path.items()}}
            sem_hw = np.zeros((h, w), dtype=np.uint32)
            sem_class_to_id: dict[str, int] = {}
            sem_id_to_labels: dict[str, dict[str, str]] = {"0": {"class": "BACKGROUND"}}
            inst_to_sem: dict[int, int] = {}
            for cid, ppath in id_to_path.items():
                label = _extract_semantic_label_usd(stage, ppath)
                if label not in sem_class_to_id:
                    sid = len(sem_class_to_id) + 1
                    sem_class_to_id[label] = sid
                    sem_id_to_labels[str(sid)] = {"class": label}
                sid = sem_class_to_id[label]
                inst_to_sem[cid] = sid
                sem_hw[inst_id_hw == cid] = sid

            bbox_tight, bbox_tight_paths = _compute_tight_bboxes_2d(inst_id_hw, inst_to_sem, id_to_path)
            bbox_3d, bbox_3d_paths, bbox_loose, bbox_loose_paths = compute_bboxes_3d_and_loose_2d(
                inst_id_hw,
                inst_to_sem,
                id_to_path,
                pt_out["prim_bounds"],
                pt_out["prim_xforms"],
                pt_out["view_proj"],
            )

            # Screen-space optical flow motion_vectors (H, W, 2) float32
            mv = np.zeros((h, w, 2), dtype=np.float32)
            if self._prev_view_proj is not None and pt_out["pointcloud"].size > 0:
                d_cam = pt_out["distance_to_camera"]
                valid = np.isfinite(d_cam) & (prim_id_hw > 0)
                if np.any(valid):
                    ys, xs = np.nonzero(valid)
                    # Approximate previous pixel coordinates via current hit points * prev_view_proj
                    K_w = float(w)
                    K_h = float(h)
                    cur_v2w = pt_out["view_to_world"]
                    fx_est = abs(float(pt_out["view_proj"][0, 0])) * 0.5 * K_w
                    fy_est = abs(float(pt_out["view_proj"][1, 1])) * 0.5 * K_h
                    K_mat = np.array([[max(fx_est, 1.0), 0.0, K_w * 0.5], [0.0, max(fy_est, 1.0), K_h * 0.5], [0.0, 0.0, 1.0]])
                    dirs_c, _ = compute_distorted_camera_rays(w, h, K_mat, pt_out["distortion"])
                    dirs_w = (dirs_c @ cur_v2w[:3, :3].T).reshape(h, w, 3)
                    world_p = cur_v2w[:3, 3][None, :] + d_cam[ys, xs, None] * dirs_w[ys, xs]
                    homo = np.concatenate([world_p, np.ones((world_p.shape[0], 1), dtype=np.float32)], axis=1)
                    prev_clip = homo @ self._prev_view_proj.T
                    ok_w = prev_clip[:, 3] > 1e-5
                    if np.any(ok_w):
                        ndc_p = prev_clip[ok_w, :2] / prev_clip[ok_w, 3:4]
                        px_prev = (ndc_p[:, 0] * 0.5 + 0.5) * K_w
                        py_prev = (0.5 - ndc_p[:, 1] * 0.5) * K_h
                        mv[ys[ok_w], xs[ok_w], 0] = (px_prev - (xs[ok_w].astype(np.float32) + 0.5))
                        mv[ys[ok_w], xs[ok_w], 1] = (py_prev - (ys[ok_w].astype(np.float32) + 0.5))
            self._prev_view_proj = pt_out["view_proj"].copy()

            backend_name = str(pt_out["backend"])
            return {
                "rgba": pt_out["rgba"],
                "rgb": pt_out["rgb"],
                "distance_to_image_plane": pt_out["distance_to_image_plane"],
                "distance_to_camera": pt_out["distance_to_camera"],
                "normals": pt_out["normals4"],
                "pointcloud": {"data": pt_out["pointcloud"], "info": {"backend": backend_name}},
                "semantic_segmentation": {
                    "data": sem_hw,
                    "info": {"idToLabels": sem_id_to_labels, "backend": backend_name},
                },
                "instance_id_segmentation": {
                    "data": inst_id_hw,
                    "info": {"idToLabels": inst_id_labels, "backend": backend_name},
                },
                "instance_segmentation": {
                    "data": inst_id_hw,
                    "info": {
                        "idToLabels": inst_id_labels,
                        "idToSemantics": {
                            str(cid): sem_id_to_labels.get(str(inst_to_sem.get(cid, 0)), {"class": "unlabeled"})
                            for cid in id_to_path
                        },
                        "backend": backend_name,
                    },
                },
                "bounding_box_2d_tight": {
                    "data": bbox_tight,
                    "info": {"idToLabels": sem_id_to_labels, "primPaths": bbox_tight_paths, "backend": backend_name},
                },
                "bounding_box_2d_loose": {
                    "data": bbox_loose,
                    "info": {"idToLabels": sem_id_to_labels, "primPaths": bbox_loose_paths, "backend": backend_name},
                },
                "bounding_box_3d": {
                    "data": bbox_3d,
                    "info": {"idToLabels": sem_id_to_labels, "primPaths": bbox_3d_paths, "backend": backend_name},
                },
                "motion_vectors": mv,
                "backend": backend_name,
            }

        # Fallback: RadeonCamera (Vulkan P17 / CPU raycast with OpenCV distortion support)
        if self._fallback_cam is None:
            self._fallback_cam = RadeonCamera(prim_path=self._rtx_camera.paths[0], resolution=(w, h))
            self._fallback_cam.initialize()
        self._fallback_cam.set_resolution((w, h))
        aovs = self._fallback_cam._render_aovs()
        n4 = np.zeros((h, w, 4), dtype=np.float32)
        n4[..., :3] = aovs["normals"]
        n4[..., 3] = np.where(aovs["prim_id"] > 0, 1.0, 0.0)
        aovs["normals"] = n4
        aovs.setdefault("bounding_box_2d_loose", aovs["bounding_box_2d_tight"])
        aovs.setdefault(
            "bounding_box_3d",
            {"data": np.zeros((0,), dtype=BBOX_3D_DTYPE), "info": {"idToLabels": {"0": {"class": "BACKGROUND"}}, "primPaths": [], "backend": aovs["backend"]}},
        )
        aovs.setdefault("motion_vectors", np.zeros((h, w, 2), dtype=np.float32))
        return aovs

    def get_data(
        self,
        annotator_name: str,
        *,
        out: Any = None,
        device: str | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        aovs = self._render_all()
        backend_name = str(aovs.get("backend", "radeon-cpu-raycast"))
        h, w = self._resolution
        name = str(annotator_name)

        if name == "rgb":
            arr = np.ascontiguousarray(aovs["rgb"][..., :3], dtype=np.uint8).reshape(h, w, 3)
            return _to_warp_or_numpy(arr, out=out, device=device), {"backend": backend_name}
        if name == "rgba":
            arr = np.ascontiguousarray(aovs["rgba"], dtype=np.uint8).reshape(h, w, 4)
            return _to_warp_or_numpy(arr, out=out, device=device), {"backend": backend_name}
        if name in ("distance_to_image_plane", "depth"):
            arr = np.ascontiguousarray(aovs["distance_to_image_plane"], dtype=np.float32).reshape(h, w, 1)
            return _to_warp_or_numpy(arr, out=out, device=device), {"backend": backend_name}
        if name == "distance_to_camera":
            arr = np.ascontiguousarray(aovs["distance_to_camera"], dtype=np.float32).reshape(h, w, 1)
            return _to_warp_or_numpy(arr, out=out, device=device), {"backend": backend_name}
        if name == "normals":
            arr = np.ascontiguousarray(aovs["normals"], dtype=np.float32).reshape(h, w, 4)
            return _to_warp_or_numpy(arr, out=out, device=device), {"backend": backend_name}
        if name == "motion_vectors":
            arr = np.ascontiguousarray(aovs["motion_vectors"], dtype=np.float32).reshape(h, w, 2)
            return _to_warp_or_numpy(arr, out=out, device=device), {"backend": backend_name}
        if name == "pointcloud":
            pc = np.ascontiguousarray(aovs["pointcloud"]["data"], dtype=np.float32).reshape(-1, 3)
            return _to_warp_or_numpy(pc, out=out, device=device), dict(aovs["pointcloud"]["info"])
        if name in ("semantic_segmentation", "instance_id_segmentation", "instance_segmentation"):
            item = aovs[name]
            arr = np.ascontiguousarray(item["data"], dtype=np.uint32).reshape(h, w, 1)
            return _to_warp_or_numpy(arr, out=out, device=device), dict(item["info"])
        if name in self._CPU_PASSTHROUGH_ANNOTATORS:
            item = aovs[name]
            return item["data"], dict(item["info"])
        raise ValueError(f"Unsupported CameraSensor annotator {name!r}")


class RadeonTiledCameraSensor:
    """Drop-in AMD Radeon adapter matching `isaacsim.sensors.experimental.rtx.TiledCameraSensor`."""

    def __init__(
        self,
        paths: str | list[str | RadeonRtxCamera],
        *,
        resolution: tuple[int, int],
        annotators: str | list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        del kwargs
        import re

        self._resolution = (max(1, int(resolution[0])), max(1, int(resolution[1])))
        resolved: list[str | RadeonRtxCamera]
        if isinstance(paths, str):
            resolved = []
            try:
                import omni.usd  # type: ignore

                stage = omni.usd.get_context().get_stage()
                if stage is not None:
                    rx = re.compile(paths)
                    for prim in stage.Traverse():
                        p_str = str(prim.GetPath())
                        if rx.fullmatch(p_str) or rx.search(p_str):
                            if prim.GetTypeName() == "Camera":
                                resolved.append(p_str)
                    resolved.sort()
            except Exception:
                pass
            if not resolved:
                resolved = [paths]
        else:
            resolved = list(paths)

        self._sensors = [
            RadeonCameraSensor(p, resolution=self._resolution, annotators=annotators)
            for p in resolved
        ]

    def __len__(self) -> int:
        return len(self._sensors)

    @property
    def resolution(self) -> tuple[int, int]:
        return self._resolution

    @property
    def tiled_resolution(self) -> tuple[int, int]:
        n = max(1, len(self._sensors))
        cols = max(1, math.ceil(math.sqrt(n)))
        rows = max(1, math.ceil(n / cols))
        return (rows * self._resolution[0], cols * self._resolution[1])

    def get_data(
        self,
        annotator_name: str,
        *,
        tiled: bool = False,
        out: Any = None,
        device: str | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        frames = []
        infos = []
        for s in self._sensors:
            d, info = s.get_data(annotator_name, device="cpu")
            arr = d.numpy() if hasattr(d, "numpy") else np.asarray(d)
            frames.append(arr)
            infos.append(info)
        if not frames:
            empty = np.zeros((0, *self._resolution, 3), dtype=np.uint8)
            return _to_warp_or_numpy(empty, out=out, device=device), {"cameras": []}
        if tiled:
            n = len(frames)
            cols = max(1, math.ceil(math.sqrt(n)))
            rows = max(1, math.ceil(n / cols))
            h, w = self._resolution
            tail = frames[0].shape[2:]
            canvas = np.zeros((rows * h, cols * w, *tail), dtype=frames[0].dtype)
            for idx, fr in enumerate(frames):
                r, c = divmod(idx, cols)
                canvas[r * h : (r + 1) * h, c * w : (c + 1) * w] = fr
            return _to_warp_or_numpy(canvas, out=out, device=device), {"cameras": infos, "tiled": True}
        stacked = np.stack(frames, axis=0)
        return _to_warp_or_numpy(stacked, out=out, device=device), {"cameras": infos, "tiled": False}

    def close(self) -> None:
        for s in self._sensors:
            s.close()


_LIDAR_CONFIG_PRESETS: dict[str, dict[str, Any]] = {
    "example_rotary": {
        "scanRateBaseHz": 10.0,
        "nearRangeM": 0.2,
        "farRangeM": 100.0,
        "patternFiringRateHz": 18000,
        "vertical_channels": 16,
        "horizontal_samples": 360,
        "min_elevation_deg": -15.0,
        "max_elevation_deg": 15.0,
    },
    "example_rotary_2d": {
        "scanRateBaseHz": 10.0,
        "nearRangeM": 0.2,
        "farRangeM": 100.0,
        "patternFiringRateHz": 3600,
        "vertical_channels": 1,
        "horizontal_samples": 360,
        "min_elevation_deg": 0.0,
        "max_elevation_deg": 0.0,
    },
}


class RadeonLidarSensor:
    """Drop-in AMD Radeon adapter matching `isaacsim.sensors.experimental.rtx.LidarSensor`.

    Wraps a `Lidar` authoring object, backs scans with P17 Vulkan Ray-Query (CPU fallback),
    and supports live ROS 2 PointCloud2 & LaserScan writers (`attach_writer(...)`).
    """

    def __init__(
        self,
        path: Any,
        *,
        annotators: str | list[str] | None = None,
        writers: str | list[str] | None = None,
        render_vars: list[str] | None = None,
    ) -> None:
        del render_vars
        from isaac_radeon_sensors import RadeonExperimentalLidar, RadeonLidar

        if isinstance(path, RadeonExperimentalLidar):
            self._lidar = path
        else:
            self._lidar = RadeonExperimentalLidar([str(path)])
        self._annotators = [annotators] if isinstance(annotators, str) else list(annotators or [])
        self._writers: list[dict[str, Any]] = []
        self._rcl_ctx: Any = None
        self._ros_node: Any = None
        self._update_sub: Any = None
        self._last_pub_s: dict[int, float] = {}

        prim_path = self._lidar.paths[0]
        cfg_key = str(getattr(self._lidar, "config", "Example_Rotary")).strip().lower()
        preset = _LIDAR_CONFIG_PRESETS.get(cfg_key, _LIDAR_CONFIG_PRESETS["example_rotary"])
        pos = [0.0, 0.0, 0.5]
        ori = [1.0, 0.0, 0.0, 0.0]
        near_r = float(preset["nearRangeM"])
        far_r = float(preset["farRangeM"])
        scan_hz = float(preset["scanRateBaseHz"])
        v_ch = int(preset["vertical_channels"])
        h_s = int(preset["horizontal_samples"])
        try:
            import omni.usd  # type: ignore
            from pxr import UsdGeom  # type: ignore

            stage = omni.usd.get_context().get_stage()
            if stage is not None:
                prim = stage.GetPrimAtPath(prim_path)
                if prim and prim.IsValid():
                    stage_rt, fabric_hier = _resolve_fabric_hierarchy(stage)
                    m = _get_world_xform_usd_or_fabric(prim, UsdGeom.XformCache(), stage_rt, fabric_hier)
                    pos = [float(m[3][0]), float(m[3][1]), float(m[3][2])]
                    a_nr = prim.GetAttribute("omni:sensor:Core:nearRangeM")
                    a_fr = prim.GetAttribute("omni:sensor:Core:farRangeM")
                    a_hz = prim.GetAttribute("omni:sensor:Core:scanRateBaseHz")
                    if a_nr and a_nr.IsValid() and a_nr.Get():
                        near_r = float(a_nr.Get())
                    if a_fr and a_fr.IsValid() and a_fr.Get():
                        far_r = float(a_fr.Get())
                    if a_hz and a_hz.IsValid() and a_hz.Get():
                        scan_hz = float(a_hz.Get())
        except Exception:
            pass

        self._scan_hz = max(0.5, scan_hz)
        self._radeon_lidar = RadeonLidar(
            prim_path=prim_path,
            position=pos,
            orientation=ori,
            config_file_name=str(getattr(self._lidar, "config", "Example_Rotary")),
            horizontal_samples=h_s,
            vertical_channels=v_ch,
            min_elevation_deg=float(preset["min_elevation_deg"]),
            max_elevation_deg=float(preset["max_elevation_deg"]),
            min_range=near_r,
            max_range=far_r,
        )
        self._radeon_lidar.initialize()
        for w_name in (writers if isinstance(writers, (list, tuple)) else ([writers] if writers else [])):
            self.attach_writer(str(w_name))

    @property
    def lidar(self) -> Any:
        return self._lidar

    def _sync_pose_from_stage(self) -> None:
        try:
            import omni.usd  # type: ignore
            from pxr import UsdGeom  # type: ignore

            stage = omni.usd.get_context().get_stage()
            if stage is not None:
                self._radeon_lidar._stage = stage
                prim = stage.GetPrimAtPath(self._lidar.paths[0])
                if prim and prim.IsValid():
                    stage_rt, fabric_hier = _resolve_fabric_hierarchy(stage)
                    m = _get_world_xform_usd_or_fabric(prim, UsdGeom.XformCache(), stage_rt, fabric_hier)
                    self._radeon_lidar._position = np.array([m[3][0], m[3][1], m[3][2]], dtype=np.float64)
                    q = m.ExtractRotationQuat()
                    im = q.GetImaginary()
                    self._radeon_lidar._orientation = np.array([q.GetReal(), im[0], im[1], im[2]], dtype=np.float64)
        except Exception:
            pass

    def get_data(
        self,
        annotator_name: str = "generic-model-output",
        *,
        out: Any = None,
        device: str | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        self._sync_pose_from_stage()
        frame = self._radeon_lidar.get_current_frame()
        pts = np.ascontiguousarray(frame["data"], dtype=np.float32)
        info = {
            "backend": frame["backend"],
            "num_points": frame["num_points"],
            "ray_time_ms": frame["ray_time_ms"],
            "annotator": annotator_name,
            "distance": frame["distance"],
            "azimuth": frame["azimuth"],
            "elevation": frame["elevation"],
            "intensity": frame["intensity"],
        }
        return _to_warp_or_numpy(pts, out=out, device=device), info

    def _ensure_ros2_node(self) -> Any | None:
        if self._ros_node is not None:
            return self._ros_node
        try:
            import rclpy  # type: ignore
            import rclpy.context  # type: ignore

            self._rcl_ctx = rclpy.context.Context()
            self._rcl_ctx.init(args=[])
            node_name = f"isaac_radeon_lidar_{abs(hash(self._lidar.paths[0])) & 0xFFFF:04x}"
            self._ros_node = rclpy.create_node(node_name, context=self._rcl_ctx)
            return self._ros_node
        except Exception:
            self._rcl_ctx = None
            return None

    def _ensure_update_hook(self) -> None:
        if self._update_sub is not None:
            return
        try:
            import omni.kit.app  # type: ignore

            app = omni.kit.app.get_app()
            if app is not None:
                self._update_sub = app.get_update_event_stream().create_subscription_to_pop(
                    self._on_app_update,
                    name=f"isaac.radeon.lidar_sensor.{self._lidar.paths[0]}",
                )
        except Exception:
            pass

    def attach_writer(self, writer_name: str, **kwargs: Any) -> dict[str, Any]:
        wname = str(writer_name)
        entry: dict[str, Any] = {"name": wname, "kwargs": dict(kwargs), "pub": None, "published_count": 0}
        if wname in ("RtxLidarROS2PublishPointCloud", "RtxLidarROS2PublishLaserScan"):
            node = self._ensure_ros2_node()
            if node is not None:
                topic = str(kwargs.get("topicName") or ("point_cloud" if "PointCloud" in wname else "scan"))
                if not topic.startswith("/"):
                    topic = "/" + topic
                try:
                    from sensor_msgs.msg import LaserScan, PointCloud2  # type: ignore

                    msg_cls = PointCloud2 if "PointCloud" in wname else LaserScan
                    entry["pub"] = node.create_publisher(msg_cls, topic, 10)
                    entry["topic"] = topic
                except Exception:
                    pass
        self._writers.append(entry)
        self._ensure_update_hook()
        return entry

    def _publish_writers_once(self) -> None:
        if not self._writers:
            return
        self._sync_pose_from_stage()
        frame = self._radeon_lidar.get_current_frame()
        now_s = time.monotonic()

        for idx, entry in enumerate(self._writers):
            pub = entry.get("pub")
            wname = entry["name"]
            if pub is None:
                continue
            kw = entry["kwargs"]
            hz = float(kw.get("rotationRate") or self._scan_hz)
            min_dt = 1.0 / max(hz, 0.5)
            if (now_s - self._last_pub_s.get(idx, 0.0)) < min_dt * 0.5:
                continue
            self._last_pub_s[idx] = now_s
            frame_id = str(kw.get("frameId") or "base_scan")
            try:
                from builtin_interfaces.msg import Time as RosTime  # type: ignore
                from sensor_msgs.msg import LaserScan, PointCloud2, PointField  # type: ignore

                wall = time.time()
                stamp = RosTime(sec=int(wall), nanosec=int((wall - int(wall)) * 1e9))
                if wname == "RtxLidarROS2PublishPointCloud":
                    pts = frame["data"]
                    inten = frame["intensity"]
                    n_pts = int(pts.shape[0])
                    buf = np.empty((n_pts, 4), dtype=np.float32)
                    if n_pts > 0:
                        buf[:, :3] = pts
                        buf[:, 3] = inten
                    msg = PointCloud2()
                    msg.header.stamp = stamp
                    msg.header.frame_id = frame_id
                    msg.height = 1
                    msg.width = n_pts
                    msg.fields = [
                        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
                        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
                        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
                        PointField(name="intensity", offset=12, datatype=PointField.FLOAT32, count=1),
                    ]
                    msg.is_bigendian = False
                    msg.point_step = 16
                    msg.row_step = 16 * n_pts
                    msg.is_dense = True
                    msg.data = buf.tobytes()
                    pub.publish(msg)
                    entry["published_count"] += 1
                elif wname == "RtxLidarROS2PublishLaserScan":
                    depth_r = kw.get("depthRange") or [self._radeon_lidar.min_range, self._radeon_lidar.max_range]
                    az_r = kw.get("azimuthRange") or [-180.0, 180.0]
                    ang_min = math.radians(float(az_r[0]))
                    ang_max = math.radians(float(az_r[1]))
                    n_bins = max(4, int(self._radeon_lidar.horizontal_samples))
                    ranges = np.full((n_bins,), np.inf, dtype=np.float32)
                    if frame["distance"].size > 0:
                        az_vals = frame["azimuth"]
                        span = max(ang_max - ang_min, 1e-6)
                        bins = np.clip(((az_vals - ang_min) / span * n_bins).astype(np.int32), 0, n_bins - 1)
                        for b_idx, d_val in zip(bins, frame["distance"]):
                            if d_val < ranges[b_idx]:
                                ranges[b_idx] = d_val
                    msg = LaserScan()
                    msg.header.stamp = stamp
                    msg.header.frame_id = frame_id
                    msg.angle_min = float(ang_min)
                    msg.angle_max = float(ang_max)
                    msg.angle_increment = float((ang_max - ang_min) / n_bins)
                    msg.scan_time = float(1.0 / max(hz, 0.5))
                    msg.range_min = float(depth_r[0])
                    msg.range_max = float(depth_r[1])
                    msg.ranges = ranges.tolist()
                    pub.publish(msg)
                    entry["published_count"] += 1
            except Exception:
                pass

    def _on_app_update(self, _event: Any) -> None:
        try:
            import omni.timeline  # type: ignore

            tl = omni.timeline.get_timeline_interface()
            if tl is not None and not tl.is_playing():
                return
        except Exception:
            pass
        self._publish_writers_once()

    def close(self) -> None:
        self._update_sub = None
        if self._ros_node is not None:
            try:
                self._ros_node.destroy_node()
            except Exception:
                pass
            self._ros_node = None
        if self._rcl_ctx is not None:
            try:
                if self._rcl_ctx.ok():
                    self._rcl_ctx.shutdown()
            except Exception:
                pass
            self._rcl_ctx = None
        self._radeon_lidar.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# ── Full `omni.replicator.core` SDG Compatibility (WP3) ──────────────────────

def _look_at_quat_wxyz(eye: tuple[float, float, float], target: tuple[float, float, float], up: tuple[float, float, float]) -> tuple[float, float, float, float]:
    """Compute USD camera orientation quaternion (w, x, y, z) where local -Z looks at `target`."""
    e = np.array(eye, dtype=np.float64)
    t = np.array(target, dtype=np.float64)
    u = np.array(up, dtype=np.float64)
    fwd = t - e
    fn = float(np.linalg.norm(fwd))
    if fn < 1e-8:
        return (1.0, 0.0, 0.0, 0.0)
    z_axis = -(fwd / fn)  # USD camera looks down -Z
    x_axis = np.cross(u, z_axis)
    xn = float(np.linalg.norm(x_axis))
    if xn < 1e-6:
        alt = np.array([1.0, 0.0, 0.0]) if abs(z_axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        x_axis = np.cross(alt, z_axis)
        xn = float(np.linalg.norm(x_axis))
    x_axis /= max(xn, 1e-8)
    y_axis = np.cross(z_axis, x_axis)
    R = np.column_stack([x_axis, y_axis, z_axis])
    # Rotation matrix to quaternion (w, x, y, z)
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return (float(w), float(x), float(y), float(z))


def _resolve_rep_stage_and_path(parent: Any, name: str, default_name: str) -> tuple[Any, str]:
    import omni.usd  # type: ignore

    stage = omni.usd.get_context().get_stage()
    if stage is None:
        omni.usd.get_context().new_stage()
        stage = omni.usd.get_context().get_stage()
    p_str = ""
    if parent is not None:
        if hasattr(parent, "GetPath"):
            p_str = str(parent.GetPath())
        else:
            p_str = str(parent)
    p_str = p_str.rstrip("/")
    nm = (name or default_name).lstrip("/")
    full = f"{p_str}/{nm}" if p_str else f"/{nm}"
    return stage, full


def _apply_rep_xform(prim: Any, position: Any = None, rotation: Any = None, scale: Any = None, look_at: Any = None) -> None:
    from pxr import Gf, UsdGeom  # type: ignore

    xf = UsdGeom.Xformable(prim)
    if position is None and rotation is None and scale is None and look_at is None:
        return
    xf.ClearXformOpOrder()
    pos_t = tuple(float(v) for v in position) if position is not None else (0.0, 0.0, 0.0)
    if position is not None:
        xf.AddTranslateOp().Set(Gf.Vec3d(*pos_t))
    if look_at is not None:
        stage = prim.GetStage()
        up_axis = str(UsdGeom.GetStageUpAxis(stage)).upper() if stage is not None else "Z"
        up_vec = (0.0, 1.0, 0.0) if up_axis == "Y" else (0.0, 0.0, 1.0)
        q = _look_at_quat_wxyz(pos_t, tuple(float(v) for v in look_at), up_vec)
        xf.AddOrientOp().Set(Gf.Quatf(q[0], Gf.Vec3f(q[1], q[2], q[3])))
    elif rotation is not None:
        r = tuple(float(v) for v in rotation)
        if len(r) == 4:
            xf.AddOrientOp().Set(Gf.Quatf(r[0], Gf.Vec3f(r[1], r[2], r[3])))
        elif len(r) == 3:
            xf.AddRotateXYZOp().Set(Gf.Vec3f(*r))
    if scale is not None:
        if isinstance(scale, (int, float)):
            s = (float(scale), float(scale), float(scale))
        else:
            s = tuple(float(v) for v in scale)
        xf.AddScaleOp().Set(Gf.Vec3f(*s))


class _RadeonReplicatorFunctionalCreate:
    @staticmethod
    def xform(name: str = "Xform", parent: Any = None, position: Any = None, rotation: Any = None, scale: Any = None, **kwargs: Any) -> Any:
        del kwargs
        from pxr import UsdGeom  # type: ignore

        stage, path = _resolve_rep_stage_and_path(parent, name, "Xform")
        prim = UsdGeom.Xform.Define(stage, path).GetPrim()
        _apply_rep_xform(prim, position=position, rotation=rotation, scale=scale)
        return prim

    @staticmethod
    def dome_light(intensity: float = 1000.0, color: Any = None, texture: str = "", parent: Any = None, name: str = "DomeLight", **kwargs: Any) -> Any:
        del kwargs
        from pxr import Gf, Sdf, UsdLux  # type: ignore

        stage, path = _resolve_rep_stage_and_path(parent, name, "DomeLight")
        dl = UsdLux.DomeLight.Define(stage, path)
        dl.CreateIntensityAttr().Set(float(intensity))
        if color is not None:
            dl.CreateColorAttr().Set(Gf.Vec3f(float(color[0]), float(color[1]), float(color[2])))
        if texture:
            dl.CreateTextureFileAttr().Set(Sdf.AssetPath(str(texture)))
        return dl.GetPrim()

    @staticmethod
    def distant_light(intensity: float = 1000.0, color: Any = None, rotation: Any = None, parent: Any = None, name: str = "DistantLight", **kwargs: Any) -> Any:
        del kwargs
        from pxr import Gf, UsdLux  # type: ignore

        stage, path = _resolve_rep_stage_and_path(parent, name, "DistantLight")
        lt = UsdLux.DistantLight.Define(stage, path)
        lt.CreateIntensityAttr().Set(float(intensity))
        if color is not None:
            lt.CreateColorAttr().Set(Gf.Vec3f(float(color[0]), float(color[1]), float(color[2])))
        _apply_rep_xform(lt.GetPrim(), rotation=rotation)
        return lt.GetPrim()

    @staticmethod
    def rect_light(intensity: float = 1000.0, width: float = 1.0, height: float = 1.0, position: Any = None, rotation: Any = None, parent: Any = None, name: str = "RectLight", **kwargs: Any) -> Any:
        del kwargs
        from pxr import UsdLux  # type: ignore

        stage, path = _resolve_rep_stage_and_path(parent, name, "RectLight")
        lt = UsdLux.RectLight.Define(stage, path)
        lt.CreateIntensityAttr().Set(float(intensity))
        lt.CreateWidthAttr().Set(float(width))
        lt.CreateHeightAttr().Set(float(height))
        _apply_rep_xform(lt.GetPrim(), position=position, rotation=rotation)
        return lt.GetPrim()

    @staticmethod
    def sphere_light(intensity: float = 1000.0, radius: float = 0.5, position: Any = None, parent: Any = None, name: str = "SphereLight", **kwargs: Any) -> Any:
        del kwargs
        from pxr import UsdLux  # type: ignore

        stage, path = _resolve_rep_stage_and_path(parent, name, "SphereLight")
        lt = UsdLux.SphereLight.Define(stage, path)
        lt.CreateIntensityAttr().Set(float(intensity))
        lt.CreateRadiusAttr().Set(float(radius))
        _apply_rep_xform(lt.GetPrim(), position=position)
        return lt.GetPrim()

    @staticmethod
    def cube(position: Any = None, rotation: Any = None, scale: Any = None, size: float = 1.0, parent: Any = None, name: str = "Cube", **kwargs: Any) -> Any:
        del kwargs
        from pxr import UsdGeom  # type: ignore

        stage, path = _resolve_rep_stage_and_path(parent, name, "Cube")
        c = UsdGeom.Cube.Define(stage, path)
        c.CreateSizeAttr().Set(float(size))
        _apply_rep_xform(c.GetPrim(), position=position, rotation=rotation, scale=scale)
        return c.GetPrim()

    @staticmethod
    def sphere(position: Any = None, rotation: Any = None, scale: Any = None, radius: float = 0.5, parent: Any = None, name: str = "Sphere", **kwargs: Any) -> Any:
        del kwargs
        from pxr import UsdGeom  # type: ignore

        stage, path = _resolve_rep_stage_and_path(parent, name, "Sphere")
        s = UsdGeom.Sphere.Define(stage, path)
        s.CreateRadiusAttr().Set(float(radius))
        _apply_rep_xform(s.GetPrim(), position=position, rotation=rotation, scale=scale)
        return s.GetPrim()

    @staticmethod
    def cylinder(position: Any = None, rotation: Any = None, scale: Any = None, radius: float = 0.5, height: float = 1.0, parent: Any = None, name: str = "Cylinder", **kwargs: Any) -> Any:
        del kwargs
        from pxr import UsdGeom  # type: ignore

        stage, path = _resolve_rep_stage_and_path(parent, name, "Cylinder")
        c = UsdGeom.Cylinder.Define(stage, path)
        c.CreateRadiusAttr().Set(float(radius))
        c.CreateHeightAttr().Set(float(height))
        _apply_rep_xform(c.GetPrim(), position=position, rotation=rotation, scale=scale)
        return c.GetPrim()

    @staticmethod
    def cone(position: Any = None, rotation: Any = None, scale: Any = None, radius: float = 0.5, height: float = 1.0, parent: Any = None, name: str = "Cone", **kwargs: Any) -> Any:
        del kwargs
        from pxr import UsdGeom  # type: ignore

        stage, path = _resolve_rep_stage_and_path(parent, name, "Cone")
        c = UsdGeom.Cone.Define(stage, path)
        c.CreateRadiusAttr().Set(float(radius))
        c.CreateHeightAttr().Set(float(height))
        _apply_rep_xform(c.GetPrim(), position=position, rotation=rotation, scale=scale)
        return c.GetPrim()

    @staticmethod
    def plane(position: Any = None, rotation: Any = None, scale: Any = None, size: float = 10.0, parent: Any = None, name: str = "Plane", **kwargs: Any) -> Any:
        del kwargs
        from pxr import UsdGeom  # type: ignore

        stage, path = _resolve_rep_stage_and_path(parent, name, "Plane")
        p = UsdGeom.Plane.Define(stage, path)
        p.CreateWidthAttr().Set(float(size))
        p.CreateLengthAttr().Set(float(size))
        _apply_rep_xform(p.GetPrim(), position=position, rotation=rotation, scale=scale)
        return p.GetPrim()

    @staticmethod
    def camera(
        position: Any = None,
        rotation: Any = None,
        look_at: Any = None,
        focal_length: float = 24.0,
        clipping_range: tuple[float, float] = (0.05, 1000.0),
        parent: Any = None,
        name: str = "Camera",
        **kwargs: Any,
    ) -> Any:
        del kwargs
        from pxr import Gf, UsdGeom  # type: ignore

        stage, path = _resolve_rep_stage_and_path(parent, name, "Camera")
        cam = UsdGeom.Camera.Define(stage, path)
        cam.CreateFocalLengthAttr().Set(float(focal_length))
        cam.CreateHorizontalApertureAttr().Set(20.955)
        cam.CreateClippingRangeAttr().Set(Gf.Vec2f(float(clipping_range[0]), float(clipping_range[1])))
        _apply_rep_xform(cam.GetPrim(), position=position, rotation=rotation, look_at=look_at)
        return cam.GetPrim()


class _RadeonReplicatorFunctionalModify:
    @staticmethod
    def semantics(prim: Any, semantics: dict[str, Any] | list[tuple[str, str]], mode: str = "add") -> Any:
        del mode
        from pxr import Sdf  # type: ignore

        target = prim
        if isinstance(prim, str):
            import omni.usd  # type: ignore

            stage = omni.usd.get_context().get_stage()
            target = stage.GetPrimAtPath(prim) if stage is not None else None
        if target is None or not target.IsValid():
            return prim
        items = list(semantics.items()) if isinstance(semantics, dict) else list(semantics)
        for k, v in items:
            key = str(k).strip() or "class"
            val = str(v[0] if isinstance(v, (list, tuple)) and v else v).strip()
            target.CreateAttribute(f"semantic:{key}:params:semanticType", Sdf.ValueTypeNames.String).Set(key)
            target.CreateAttribute(f"semantic:{key}:params:semanticData", Sdf.ValueTypeNames.String).Set(val)
            target.CreateAttribute(f"semantics:labels:{key}", Sdf.ValueTypeNames.TokenArray).Set([val])
        return target

    @staticmethod
    def pose(
        prim: Any,
        position_value: Any = None,
        rotation_value: Any = None,
        rotation_order: Any = None,
        scale_value: Any = None,
        relative_to: Any = None,
        look_at_value: Any = None,
        *,
        position: Any = None,
        rotation: Any = None,
        scale: Any = None,
        look_at: Any = None,
        **kwargs: Any,
    ) -> Any:
        del rotation_order, relative_to, kwargs
        pos = position_value if position_value is not None else position
        rot = rotation_value if rotation_value is not None else rotation
        scl = scale_value if scale_value is not None else scale
        lat = look_at_value if look_at_value is not None else look_at
        targets = prim if isinstance(prim, (list, tuple)) else [prim]
        for p in targets:
            if p is not None and hasattr(p, "IsValid") and p.IsValid():
                _apply_rep_xform(p, position=pos, rotation=rot, scale=scl, look_at=lat)
        return prim

    @staticmethod
    def visibility(prim: Any, visible: bool = True) -> Any:
        from pxr import UsdGeom  # type: ignore

        if prim is not None and hasattr(prim, "IsValid") and prim.IsValid():
            img = UsdGeom.Imageable(prim)
            if visible:
                img.MakeVisible()
            else:
                img.MakeInvisible()
        return prim


class _RadeonReplicatorFunctionalNamespace:
    create = _RadeonReplicatorFunctionalCreate
    modify = _RadeonReplicatorFunctionalModify


class RadeonDiskBackend:
    """Drop-in `rep.backends.get('DiskBackend')` implementation."""

    def __init__(self) -> None:
        self.output_dir: Path = Path(os.getcwd()) / "_out_radeon_replicator"

    def initialize(self, output_dir: str, **kwargs: Any) -> None:
        del kwargs
        self.output_dir = Path(str(output_dir))
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def write_image(self, rel_path: str, data: np.ndarray) -> Path:
        dst = self.output_dir / rel_path
        _write_png_rgba_or_rgb(dst, data)
        return dst

    def write_blob(self, rel_path: str, data: bytes) -> Path:
        dst = self.output_dir / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        return dst

    def write_npy(self, rel_path: str, arr: np.ndarray) -> Path:
        dst = self.output_dir / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(dst), arr)
        return dst

    def write_json(self, rel_path: str, payload: Any) -> Path:
        dst = self.output_dir / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return dst


class _RadeonReplicatorBackendsNamespace:
    @staticmethod
    def get(name: str) -> RadeonDiskBackend:
        if str(name) == "DiskBackend":
            return RadeonDiskBackend()
        raise ValueError(f"Unsupported Radeon Replicator backend {name!r}; supported: ['DiskBackend']")


_ACTIVE_WRITERS: list[RadeonBasicWriter] = []


class RadeonBasicWriter:
    """Drop-in `rep.writers.get('BasicWriter')` matching Isaac Sim 6.0.1 output file layout."""

    def __init__(self) -> None:
        self._backend: RadeonDiskBackend = RadeonDiskBackend()
        self._enabled: dict[str, bool] = {}
        self._render_products: list[Any] = []
        self._sensors: dict[int, RadeonCameraSensor] = {}
        self._frame_id = 0

    def initialize(
        self,
        *,
        output_dir: str | None = None,
        backend: RadeonDiskBackend | None = None,
        rgb: bool = False,
        distance_to_image_plane: bool = False,
        distance_to_camera: bool = False,
        normals: bool = False,
        semantic_segmentation: bool = False,
        instance_id_segmentation: bool = False,
        instance_segmentation: bool = False,
        bounding_box_2d_tight: bool = False,
        bounding_box_2d_loose: bool = False,
        bounding_box_3d: bool = False,
        pointcloud: bool = False,
        motion_vectors: bool = False,
        **kwargs: Any,
    ) -> None:
        del kwargs
        if backend is not None:
            self._backend = backend
        elif output_dir is not None:
            self._backend = RadeonDiskBackend()
            self._backend.initialize(output_dir=output_dir)
        self._enabled = {
            "rgb": bool(rgb),
            "distance_to_image_plane": bool(distance_to_image_plane),
            "distance_to_camera": bool(distance_to_camera),
            "normals": bool(normals),
            "semantic_segmentation": bool(semantic_segmentation),
            "instance_id_segmentation": bool(instance_id_segmentation),
            "instance_segmentation": bool(instance_segmentation),
            "bounding_box_2d_tight": bool(bounding_box_2d_tight),
            "bounding_box_2d_loose": bool(bounding_box_2d_loose),
            "bounding_box_3d": bool(bounding_box_3d),
            "pointcloud": bool(pointcloud),
            "motion_vectors": bool(motion_vectors),
        }
        self._frame_id = 0

    def attach(self, render_products: Any) -> None:
        rps = list(render_products) if isinstance(render_products, (list, tuple)) else [render_products]
        self._render_products = rps
        self._sensors = {}
        if self not in _ACTIVE_WRITERS:
            _ACTIVE_WRITERS.append(self)

    def detach(self) -> None:
        self._render_products = []
        self._sensors = {}
        if self in _ACTIVE_WRITERS:
            _ACTIVE_WRITERS.remove(self)

    def write(self) -> int:
        if not self._render_products:
            return 0
        written = 0
        multi_rp = len(self._render_products) > 1
        fid = self._frame_id
        for rp_idx, rp in enumerate(self._render_products):
            prefix = f"RenderProduct_{rp_idx}/" if multi_rp else ""
            w, h = int(rp.resolution[0]), int(rp.resolution[1])
            sensor = self._sensors.get(rp_idx)
            if sensor is None or sensor.resolution != (h, w):
                sensor = RadeonCameraSensor(rp.camera_prim_path, resolution=(h, w))
                self._sensors[rp_idx] = sensor
            aovs = sensor._render_all()
            if self._enabled.get("rgb"):
                self._backend.write_image(f"{prefix}rgb_{fid:04d}.png", aovs["rgba"])
                written += 1
            if self._enabled.get("distance_to_image_plane"):
                self._backend.write_npy(f"{prefix}distance_to_image_plane_{fid:04d}.npy", aovs["distance_to_image_plane"])
                written += 1
            if self._enabled.get("distance_to_camera"):
                self._backend.write_npy(f"{prefix}distance_to_camera_{fid:04d}.npy", aovs["distance_to_camera"])
                written += 1
            if self._enabled.get("normals"):
                self._backend.write_npy(f"{prefix}normals_{fid:04d}.npy", aovs["normals"])
                written += 1
            if self._enabled.get("semantic_segmentation"):
                sem = aovs["semantic_segmentation"]
                self._backend.write_image(f"{prefix}semantic_segmentation_{fid:04d}.png", sem["data"])
                self._backend.write_json(f"{prefix}semantic_segmentation_labels_{fid:04d}.json", sem["info"]["idToLabels"])
                written += 2
            if self._enabled.get("instance_id_segmentation"):
                ins = aovs["instance_id_segmentation"]
                self._backend.write_image(f"{prefix}instance_id_segmentation_{fid:04d}.png", ins["data"])
                self._backend.write_json(f"{prefix}instance_id_segmentation_labels_{fid:04d}.json", ins["info"]["idToLabels"])
                written += 2
            if self._enabled.get("instance_segmentation"):
                ins = aovs["instance_segmentation"]
                self._backend.write_image(f"{prefix}instance_segmentation_{fid:04d}.png", ins["data"])
                self._backend.write_json(f"{prefix}instance_segmentation_labels_{fid:04d}.json", ins["info"]["idToLabels"])
                written += 2
            for bb_key in ("bounding_box_2d_tight", "bounding_box_2d_loose", "bounding_box_3d"):
                if self._enabled.get(bb_key):
                    bb = aovs[bb_key]
                    self._backend.write_npy(f"{prefix}{bb_key}_{fid:04d}.npy", bb["data"])
                    self._backend.write_json(f"{prefix}{bb_key}_labels_{fid:04d}.json", bb["info"]["idToLabels"])
                    self._backend.write_json(f"{prefix}{bb_key}_prim_paths_{fid:04d}.json", bb["info"]["primPaths"])
                    written += 3
            if self._enabled.get("pointcloud"):
                self._backend.write_npy(f"{prefix}pointcloud_{fid:04d}.npy", aovs["pointcloud"]["data"])
                written += 1
            if self._enabled.get("motion_vectors"):
                self._backend.write_npy(f"{prefix}motion_vectors_{fid:04d}.npy", aovs["motion_vectors"])
                written += 1
        self._frame_id += 1
        return written


class _RadeonReplicatorWritersNamespace:
    _default_writers: list[str] = ["BasicWriter"]
    _node_writers: dict[str, dict[str, Any]] = {}
    _custom_writers: dict[str, Any] = {}
    _upstream: Any = None

    @classmethod
    def get(cls, name: str) -> Any:
        key = str(name)
        if key == "BasicWriter":
            return RadeonBasicWriter()
        if key in cls._custom_writers:
            factory = cls._custom_writers[key]
            return factory() if callable(factory) else factory
        if cls._upstream is not None and hasattr(cls._upstream, "get"):
            return cls._upstream.get(key)
        raise ValueError(f"Unsupported Radeon Replicator writer {name!r}; supported: ['BasicWriter']")

    @classmethod
    def register(cls, writer_cls: Any, name: str | None = None) -> None:
        key = str(name or getattr(writer_cls, "__name__", ""))
        if key:
            cls._custom_writers[key] = writer_cls
        if cls._upstream is not None and hasattr(cls._upstream, "register"):
            try:
                cls._upstream.register(writer_cls)
            except Exception:
                pass

    @classmethod
    def register_node_writer(cls, *args: Any, **kwargs: Any) -> None:
        name = str(kwargs.get("name", args[0] if args else ""))
        if name:
            cls._node_writers[name] = {"args": args, "kwargs": kwargs}
        if cls._upstream is not None and hasattr(cls._upstream, "register_node_writer"):
            try:
                cls._upstream.register_node_writer(*args, **kwargs)
            except Exception:
                pass

    @classmethod
    def detach(cls, *args: Any, **kwargs: Any) -> None:
        for w in list(_ACTIVE_WRITERS):
            w.detach()
        if cls._upstream is not None and hasattr(cls._upstream, "detach"):
            try:
                cls._upstream.detach(*args, **kwargs)
            except Exception:
                pass

    @classmethod
    def get_all(cls) -> list[str]:
        names = {"BasicWriter"} | set(cls._custom_writers.keys()) | set(cls._node_writers.keys())
        if cls._upstream is not None and hasattr(cls._upstream, "get_all"):
            try:
                names.update(cls._upstream.get_all())
            except Exception:
                pass
        return sorted(names)


def trigger_active_replicator_writers() -> int:
    total = 0
    for w in list(_ACTIVE_WRITERS):
        total += w.write()
    return total


def patch_loaded_replicator_module(rep_mod: Any | None = None) -> bool:
    """Overlay AMD Radeon Vulkan PathTracer render-product/writer/annotator APIs onto `omni.replicator.core`.

    Preserves native USD-only Replicator modules (`rep.functional`, `rep.distribution`,
    `rep.randomizer`, `rep.trigger`, etc.) while replacing the NVIDIA-RTX-only render product,
    annotator, backend, writer, and orchestrator endpoints.
    """
    mod = rep_mod if rep_mod is not None else sys.modules.get("omni.replicator.core")
    if mod is None:
        return False
    from isaac_radeon_sensors import (
        RadeonAnnotatorRegistry,
        RadeonRenderProduct,
        RadeonReplicatorAnnotator,
        _RadeonReplicatorCreateNamespace,
        _RadeonReplicatorOrchestratorNamespace,
    )

    orig_annot = getattr(mod, "AnnotatorRegistry", None)
    if orig_annot is not None and orig_annot is not RadeonAnnotatorRegistry:
        RadeonAnnotatorRegistry._upstream = orig_annot
    orig_writers = getattr(mod, "writers", None)
    if orig_writers is not None and orig_writers is not _RadeonReplicatorWritersNamespace:
        _RadeonReplicatorWritersNamespace._upstream = orig_writers
    if not hasattr(mod, "WriterRegistry") or getattr(mod, "WriterRegistry", None) is None:
        setattr(mod, "WriterRegistry", _RadeonReplicatorWritersNamespace)

    if hasattr(mod, "create") and mod.create is not None:
        try:
            setattr(mod.create, "render_product", _RadeonReplicatorCreateNamespace.render_product)
        except Exception:
            setattr(mod, "create", _RadeonReplicatorCreateNamespace)
    else:
        setattr(mod, "create", _RadeonReplicatorCreateNamespace)
    if not hasattr(mod, "functional"):
        setattr(mod, "functional", _RadeonReplicatorFunctionalNamespace)
    setattr(mod, "AnnotatorRegistry", RadeonAnnotatorRegistry)
    setattr(mod, "backends", _RadeonReplicatorBackendsNamespace)
    setattr(mod, "writers", _RadeonReplicatorWritersNamespace)
    setattr(mod, "orchestrator", _RadeonReplicatorOrchestratorNamespace)
    setattr(mod, "DiskBackend", RadeonDiskBackend)
    setattr(mod, "BasicWriter", RadeonBasicWriter)
    setattr(mod, "RadeonRenderProduct", RadeonRenderProduct)
    setattr(mod, "RadeonReplicatorAnnotator", RadeonReplicatorAnnotator)
    setattr(mod, "RADEON_REPLICATOR_BACKEND", "HdRadeonPathTracer-Vulkan")
    return True


# ── `isaacsim.sensors.experimental.rtx` Registry Parity Helpers ──────────────

ANNOTATOR_SPEC: dict[str, dict[str, Any]] = {
    "generic-model-output": {"name": "GenericModelOutput"},
    "stable-id-map": {"name": "StableIdMap"},
}

WRITER_SPEC: dict[str, dict[str, Any]] = {
    "draw-point-cloud": {"name": "RtxSensorDebugDrawPointCloud", "defaults": {}},
}

SUPPORTED_LIDAR_CONFIGS: tuple[str, ...] = tuple(sorted(_LIDAR_CONFIG_PRESETS.keys()))


def register_annotator_spec(name: str, spec: dict[str, Any]) -> None:
    ANNOTATOR_SPEC[str(name)] = dict(spec)


def unregister_annotator_spec(name: str) -> None:
    ANNOTATOR_SPEC.pop(str(name), None)


def register_writer_spec(name: str, spec: dict[str, Any]) -> None:
    WRITER_SPEC[str(name)] = dict(spec)


def unregister_writer_spec(name: str) -> None:
    WRITER_SPEC.pop(str(name), None)


def patch_loaded_experimental_rtx_module(mod: Any) -> bool:
    """Overlay AMD Radeon Vulkan PathTracer + P17 sensor classes onto `isaacsim.sensors.experimental.rtx`."""
    if mod is None:
        return False
    from isaac_radeon_sensors import RadeonCamera, RadeonExperimentalLidar, RadeonLidar

    setattr(mod, "Lidar", RadeonExperimentalLidar)
    setattr(mod, "LidarSensor", RadeonLidarSensor)
    setattr(mod, "LidarRtx", RadeonLidar)
    setattr(mod, "RtxCamera", RadeonRtxCamera)
    setattr(mod, "CameraSensor", RadeonCameraSensor)
    setattr(mod, "TiledCameraSensor", RadeonTiledCameraSensor)
    setattr(mod, "Camera", RadeonCamera)
    if not hasattr(mod, "register_annotator_spec"):
        setattr(mod, "register_annotator_spec", register_annotator_spec)
    if not hasattr(mod, "unregister_annotator_spec"):
        setattr(mod, "unregister_annotator_spec", unregister_annotator_spec)
    if not hasattr(mod, "register_writer_spec"):
        setattr(mod, "register_writer_spec", register_writer_spec)
    if not hasattr(mod, "unregister_writer_spec"):
        setattr(mod, "unregister_writer_spec", unregister_writer_spec)
    if not hasattr(mod, "SUPPORTED_LIDAR_CONFIGS"):
        setattr(mod, "SUPPORTED_LIDAR_CONFIGS", SUPPORTED_LIDAR_CONFIGS)
    setattr(mod, "RADEON_RTX_SENSORS_BACKEND", "HdRadeonPathTracer-Vulkan+P17")
    return True

