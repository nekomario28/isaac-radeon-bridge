# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Replicator Functional API, disk backend and writer implementations for the Radeon SDG overlay.

Sibling of `compat/python/isaac_radeon_rtx_sdg.py`, which re-exports every name here so existing
`from isaac_radeon_rtx_sdg import ...` call sites stay unchanged. Split out to keep the
`omni.replicator.core` compatibility surface in one reviewable module:

  - `_RadeonReplicatorFunctionalNamespace`: `rep.functional.create.*` / `rep.functional.modify.*`
    (`xform`, `dome_light`, `rect_light`, `camera`, `semantics`, `pose`, `visibility`, ...).
  - `RadeonDiskBackend` + `_RadeonReplicatorBackendsNamespace`: `rep.backends.get("DiskBackend")`.
  - `RadeonBasicWriter` + `_RadeonReplicatorWritersNamespace`: `rep.writers.get("BasicWriter")`
    with the Isaac Sim 6.0.1 `RenderProduct_{i}/<aov>_{frame:04d}.{png,npy,json}` file layout.
  - `_write_png_rgba_or_rgb`: pure-Python PNG fallback (Pillow / cv2 / stdlib zlib, in that order).

Deliberately free of module-level imports from `isaac_radeon_rtx_sdg`: the single SDG symbol these
classes need, `RadeonCameraSensor`, is resolved lazily inside `RadeonBasicWriter.write()`, matching
the lazy `pxr` / `omni.usd` import style used throughout the overlay. That keeps the dependency
graph one-directional (`isaac_radeon_rtx_sdg` -> `radeon_replicator_writers`) with no import cycles.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import struct
from typing import Any
import zlib

import numpy as np

__all__ = [
    "RadeonBasicWriter",
    "RadeonDiskBackend",
    "_ACTIVE_WRITERS",
    "_RadeonReplicatorBackendsNamespace",
    "_RadeonReplicatorFunctionalCreate",
    "_RadeonReplicatorFunctionalModify",
    "_RadeonReplicatorFunctionalNamespace",
    "_RadeonReplicatorWritersNamespace",
    "_apply_rep_xform",
    "_look_at_quat_wxyz",
    "_new_camera_sensor",
    "_resolve_rep_stage_and_path",
    "_write_png_rgba_or_rgb",
]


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


# ── Replicator Functional API, Disk backend & BasicWriter ────────────────────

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


def _new_camera_sensor(camera_prim_path: Any, resolution: tuple[int, int]) -> Any:
    """Build the SDG camera sensor for a render product, imported lazily to avoid an import cycle."""
    from isaac_radeon_rtx_sdg import RadeonCameraSensor  # type: ignore

    return RadeonCameraSensor(camera_prim_path, resolution=resolution)


_ACTIVE_WRITERS: list[RadeonBasicWriter] = []


class RadeonBasicWriter:
    """Drop-in `rep.writers.get('BasicWriter')` matching Isaac Sim 6.0.1 output file layout."""

    def __init__(self) -> None:
        self._backend: RadeonDiskBackend = RadeonDiskBackend()
        self._enabled: dict[str, bool] = {}
        self._render_products: list[Any] = []
        self._sensors: dict[int, Any] = {}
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
                sensor = _new_camera_sensor(rp.camera_prim_path, (h, w))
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
