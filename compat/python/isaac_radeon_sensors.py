# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Official-signature Camera and LiDAR drop-in compatibility adapters for AMD Radeon.

Provides:
  - `RadeonCamera`: API-compatible with `isaacsim.sensors.camera.Camera`
    (USD Camera prim, intrinsics matrix K, world pose, live Hydra Storm RGBA/RGB
     viewport capture when available, and hardware Vulkan Ray-Query P17
     `distance_to_image_plane` float32 depth with CPU raycast fallback).
  - `RadeonLidar`: API-compatible with `isaacsim.sensors.rtx.LidarRtx`
    (3D multi-channel rotary LiDAR returning `(N, 3)` float32 XYZ + distance +
     azimuth + elevation + intensity via AMD Radeon Vulkan Ray-Query P17
     with CPU raycast fallback).
  - `install_official_sensor_aliases()`: safe runtime hook registering
    `RadeonCamera` / `RadeonLidar` under `isaacsim.sensors.camera`,
    `isaacsim.sensors.rtx`, and `isaacsim.sensors.experimental.rtx` without
    shadowing real `isaacsim.*` packages (such as `isaacsim.sensors.experimental.physics`).

Honest backend policy:
  Every frame dictionary explicitly reports the actual execution `"backend"`:
    - `"radeon-storm-viewport+vulkan-rayquery-p17"` (Hydra Storm RGBA + Vulkan P17 depth)
    - `"vulkan-ray-query-p17"` (AMD Radeon hardware Vulkan Ray-Query BLAS/TLAS)
    - `"radeon-cpu-raycast"` (CPU Moller-Trumbore fallback when Vulkan/stage unavailable)
  Never spoofs NVIDIA RTX, DLSS, or OptiX.
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.abc
import importlib.machinery
import math
import os
from pathlib import Path
import sys
import time
import types
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SENSOR_TARGET_MODULES = {
    "isaacsim.sensors.camera",
    "isaacsim.sensors.rtx",
    "isaacsim.sensors.experimental.rtx",
}


def _ensure_repo_on_syspath() -> None:
    repo_str = str(_REPO_ROOT)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)


def _try_create_p17_backend(stage: Any, include_visual_geometry: bool = True) -> Any | None:
    """Instantiate persistent P17 Vulkan Ray-Query backend on AMD Radeon when available."""
    if stage is None:
        return None
    if os.environ.get("ISAAC_RADEON_FORCE_CPU_RAYCAST", "0") == "1":
        return None
    lib_path = Path(
        os.environ.get(
            "ISAAC_RADEON_VULKAN_RAY_LIB",
            _REPO_ROOT / "build/p17/libisaac_radeon_vulkan_ray.so",
        )
    )
    spv_path = Path(
        os.environ.get(
            "ISAAC_RADEON_VULKAN_RAY_SPV",
            _REPO_ROOT / "build/p17/shaders/ray-query.comp.spv",
        )
    )
    if not lib_path.is_file() or not spv_path.is_file():
        return None
    try:
        _ensure_repo_on_syspath()
        from experiments.sensory_lite.vulkan_scene_cache_p17_filters import (
            VulkanSceneBackendP17Filtered,
        )

        return VulkanSceneBackendP17Filtered(
            stage,
            library_path=lib_path,
            spirv_path=spv_path,
            observe=True,
            include_visual_geometry=include_visual_geometry,
        )
    except Exception:
        return None


def _quat_wxyz_to_rot_matrix(q: tuple[float, float, float, float]) -> np.ndarray:
    w, x, y, z = [float(v) for v in q]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _extract_stage_triangles_usd(stage: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract world-space triangle vertices (v0, v1, v2) from all visible USD meshes & cubes."""
    from pxr import Gf, UsdGeom  # type: ignore

    v0_list: list[np.ndarray] = []
    v1_list: list[np.ndarray] = []
    v2_list: list[np.ndarray] = []

    xcache = UsdGeom.XformCache()
    for prim in stage.Traverse():
        if not prim.IsActive():
            continue
        imageable = UsdGeom.Imageable(prim)
        if imageable.ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        xform = xcache.GetLocalToWorldTransform(prim)
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            pts = mesh.GetPointsAttr().Get()
            counts = mesh.GetFaceVertexCountsAttr().Get()
            indices = mesh.GetFaceVertexIndicesAttr().Get()
            if not pts or not counts or not indices:
                continue
            wpts = np.array(
                [[xform.Transform(Gf.Vec3d(p[0], p[1], p[2]))[k] for k in range(3)] for p in pts],
                dtype=np.float32,
            )
            cursor = 0
            for c in counts:
                if c >= 3:
                    i0 = indices[cursor]
                    for k in range(1, c - 1):
                        v0_list.append(wpts[i0])
                        v1_list.append(wpts[indices[cursor + k]])
                        v2_list.append(wpts[indices[cursor + k + 1]])
                cursor += c
        elif prim.IsA(UsdGeom.Cube):
            cube = UsdGeom.Cube(prim)
            half = float(cube.GetSizeAttr().Get() or 2.0) * 0.5
            local_corners = [
                (-half, -half, -half), (half, -half, -half), (half, half, -half), (-half, half, -half),
                (-half, -half, half), (half, -half, half), (half, half, half), (-half, half, half),
            ]
            wc = np.array(
                [[xform.Transform(Gf.Vec3d(*c))[k] for k in range(3)] for c in local_corners],
                dtype=np.float32,
            )
            faces = [
                (0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6),
                (0, 4, 5), (0, 5, 1), (2, 6, 7), (2, 7, 3),
                (1, 5, 6), (1, 6, 2), (0, 3, 7), (0, 7, 4),
            ]
            for a, b, c in faces:
                v0_list.append(wc[a])
                v1_list.append(wc[b])
                v2_list.append(wc[c])

    if not v0_list:
        empty = np.zeros((0, 3), dtype=np.float32)
        return empty, empty, empty
    return (
        np.asarray(v0_list, dtype=np.float32),
        np.asarray(v1_list, dtype=np.float32),
        np.asarray(v2_list, dtype=np.float32),
    )


def raycast_triangles_batch(
    origins: np.ndarray,
    directions: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    min_range: float = 0.05,
    max_range: float = 50.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Moller-Trumbore ray-triangle intersection returning (distances, hit_normals)."""
    n_rays = origins.shape[0]
    dists = np.full((n_rays,), np.inf, dtype=np.float32)
    normals = np.zeros((n_rays, 3), dtype=np.float32)
    if v0.shape[0] == 0 or n_rays == 0:
        return dists, normals

    e1 = v1 - v0  # (T, 3)
    e2 = v2 - v0  # (T, 3)
    tri_n = np.cross(e1, e2)
    tri_n_norm = np.linalg.norm(tri_n, axis=1, keepdims=True)
    tri_n = tri_n / np.maximum(tri_n_norm, 1e-8)

    chunk = 256
    eps = 1e-7
    for start in range(0, v0.shape[0], chunk):
        end = min(v0.shape[0], start + chunk)
        c_v0 = v0[start:end]
        c_e1 = e1[start:end]
        c_e2 = e2[start:end]
        c_n = tri_n[start:end]

        h = np.cross(directions[:, None, :], c_e2[None, :, :])
        a = np.einsum("rcd,cd->rc", h, c_e1)
        valid = np.abs(a) > eps
        inv_a = np.where(valid, 1.0 / np.where(valid, a, 1.0), 0.0)

        s = origins[:, None, :] - c_v0[None, :, :]
        u = inv_a * np.einsum("rcd,rcd->rc", s, h)
        valid &= (u >= 0.0) & (u <= 1.0)

        q = np.cross(s, c_e1[None, :, :])
        v = inv_a * np.einsum("rd,rcd->rc", directions, q)
        valid &= (v >= 0.0) & (u + v <= 1.0)

        t = inv_a * np.einsum("cd,rcd->rc", c_e2, q)
        valid &= (t >= min_range) & (t <= max_range)

        t_masked = np.where(valid, t, np.inf)
        best_idx = np.argmin(t_masked, axis=1)
        best_t = t_masked[np.arange(n_rays), best_idx]
        improved = best_t < dists
        if np.any(improved):
            dists[improved] = best_t[improved]
            normals[improved] = c_n[best_idx[improved]]

    return dists, normals


def _resize_rgba_nearest(rgba: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    src_h, src_w = rgba.shape[:2]
    if src_w == target_w and src_h == target_h:
        return rgba
    ys = np.clip((np.arange(target_h) * src_h) // target_h, 0, src_h - 1)
    xs = np.clip((np.arange(target_w) * src_w) // target_w, 0, src_w - 1)
    return rgba[np.ix_(ys, xs)].copy()


class RadeonCamera:
    """Drop-in AMD Radeon adapter matching `isaacsim.sensors.camera.Camera`."""

    def __init__(
        self,
        prim_path: str,
        name: str = "camera",
        frequency: int | None = None,
        dt: float | None = None,
        resolution: tuple[int, int] = (320, 240),
        position: Any = None,
        orientation: Any = None,
        translation: Any = None,
        max_range: float = 50.0,
    ) -> None:
        self.prim_path = str(prim_path)
        self.name = str(name)
        self.resolution = (int(resolution[0]), int(resolution[1]))
        self._frequency = frequency
        self._dt = dt
        self._max_range = float(max_range)
        pos = translation if translation is not None else position
        self._position = np.array(pos if pos is not None else [0.0, 0.0, 1.0], dtype=np.float64)
        self._orientation = np.array(
            orientation if orientation is not None else [1.0, 0.0, 0.0, 0.0], dtype=np.float64
        )
        self._focal_length_mm = 24.0
        self._horizontal_aperture_mm = 20.955
        self._initialized = False
        self._stage: Any = None
        self._prim: Any = None
        self._distance_enabled = False
        self._override_triangles: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._p17_backend: Any | None = None
        self._p17_stage: Any | None = None
        self._last_storm_rgba: np.ndarray | None = None
        self._last_depth_backend: str = "radeon-cpu-raycast"
        self._last_ray_ms: float = 0.0

    def close(self) -> None:
        if self._p17_backend is not None:
            try:
                self._p17_backend.close()
            except Exception:
                pass
        self._p17_backend = None
        self._p17_stage = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def initialize(self, physics_sim_view: Any = None) -> None:
        del physics_sim_view
        try:
            import omni.usd  # type: ignore
            from pxr import Gf, UsdGeom  # type: ignore

            stage = omni.usd.get_context().get_stage()
            if stage is not None:
                self._stage = stage
                cam = UsdGeom.Camera.Define(stage, self.prim_path)
                cam.CreateFocalLengthAttr(self._focal_length_mm)
                cam.CreateHorizontalApertureAttr(self._horizontal_aperture_mm)
                xf = UsdGeom.Xformable(cam.GetPrim())
                xf.ClearXformOpOrder()
                xf.AddTranslateOp().Set(Gf.Vec3d(*self._position.tolist()))
                w, x, y, z = self._orientation.tolist()
                xf.AddOrientOp().Set(Gf.Quatf(float(w), Gf.Vec3f(float(x), float(y), float(z))))
                self._prim = cam.GetPrim()
        except Exception:
            pass
        self._initialized = True

    def add_distance_to_image_plane_to_frame(self) -> None:
        self._distance_enabled = True

    def set_focal_length(self, value_mm: float) -> None:
        self._focal_length_mm = float(value_mm)
        if self._prim is not None:
            from pxr import UsdGeom  # type: ignore

            UsdGeom.Camera(self._prim).GetFocalLengthAttr().Set(self._focal_length_mm)

    def get_focal_length(self) -> float:
        return self._focal_length_mm

    def get_resolution(self) -> tuple[int, int]:
        return self.resolution

    def set_resolution(self, value: tuple[int, int]) -> None:
        self.resolution = (int(value[0]), int(value[1]))

    def set_world_pose(self, position: Any = None, orientation: Any = None) -> None:
        if position is not None:
            self._position = np.array(position, dtype=np.float64)
        if orientation is not None:
            self._orientation = np.array(orientation, dtype=np.float64)
        if self._prim is not None:
            try:
                from pxr import Gf, UsdGeom  # type: ignore

                xf = UsdGeom.Xformable(self._prim)
                xf.ClearXformOpOrder()
                xf.AddTranslateOp().Set(Gf.Vec3d(*self._position.tolist()))
                w, x, y, z = self._orientation.tolist()
                xf.AddOrientOp().Set(Gf.Quatf(float(w), Gf.Vec3f(float(x), float(y), float(z))))
            except Exception:
                pass

    def get_world_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return self._position.copy(), self._orientation.copy()

    def get_intrinsics_matrix(self) -> np.ndarray:
        w, h = self.resolution
        fx = w * (self._focal_length_mm / max(1e-6, self._horizontal_aperture_mm))
        fy = fx
        cx = w * 0.5
        cy = h * 0.5
        return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    def _ensure_p17(self) -> Any | None:
        if self._override_triangles is not None or self._stage is None:
            return None
        if self._p17_backend is not None and self._p17_stage is self._stage:
            return self._p17_backend
        self.close()
        self._p17_backend = _try_create_p17_backend(self._stage, include_visual_geometry=True)
        self._p17_stage = self._stage if self._p17_backend is not None else None
        return self._p17_backend

    async def capture_storm_rgba_async(self, timeout_s: float = 5.0) -> np.ndarray | None:
        """Capture live Hydra Storm LdrColor RGBA buffer from the active Kit viewport."""
        try:
            from omni.kit.viewport.utility import (  # type: ignore
                capture_viewport_to_buffer,
                get_active_viewport,
            )
            import omni.kit.renderer_capture  # type: ignore

            viewport = get_active_viewport()
            if viewport is None:
                return None
            if self._prim is not None and hasattr(viewport, "camera_path"):
                try:
                    viewport.camera_path = self.prim_path
                except Exception:
                    pass
            captured: dict[str, Any] = {}

            def _on_capture(buffer: Any, buffer_size: int, width: int, height: int, byte_format: Any) -> None:
                try:
                    raw = bytes(
                        omni.kit.renderer_capture.convert_raw_bytes_to_list(
                            buffer, buffer_size, width, height, byte_format
                        )
                    )
                    arr = np.frombuffer(raw, dtype=np.uint8).reshape(int(height), int(width), 4).copy()
                    captured["rgba"] = arr
                except BaseException as exc:
                    captured["error"] = exc

            cap = capture_viewport_to_buffer(viewport, _on_capture, is_hdr=False)
            await asyncio.wait_for(cap.wait_for_result(), timeout=timeout_s)
            if "rgba" not in captured:
                return None
            w, h = self.resolution
            rgba = _resize_rgba_nearest(captured["rgba"], w, h)
            self._last_storm_rgba = rgba
            return rgba
        except Exception:
            return None

    def set_storm_rgba(self, rgba: np.ndarray) -> None:
        """Inject a Hydra Storm captured RGBA array (H, W, 4 uint8)."""
        arr = np.asarray(rgba, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 4:
            raise ValueError(f"Expected (H, W, 4) RGBA array, got {arr.shape}")
        w, h = self.resolution
        self._last_storm_rgba = _resize_rgba_nearest(arr, w, h)

    def _triangles(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._override_triangles is not None:
            return self._override_triangles
        if self._stage is not None:
            return _extract_stage_triangles_usd(self._stage)
        empty = np.zeros((0, 3), dtype=np.float32)
        return empty, empty, empty

    def _render_raycast_depth_and_rgba(self) -> tuple[np.ndarray, np.ndarray, str]:
        w, h = self.resolution
        K = self.get_intrinsics_matrix()
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

        xs = (np.arange(w, dtype=np.float32) + 0.5 - cx) / fx
        ys = -(np.arange(h, dtype=np.float32) + 0.5 - cy) / fy
        gx, gy = np.meshgrid(xs, ys)
        dirs_cam = np.stack([gx, gy, -np.ones_like(gx)], axis=-1).reshape(-1, 3)
        dirs_cam /= np.maximum(np.linalg.norm(dirs_cam, axis=1, keepdims=True), 1e-8)

        rot = _quat_wxyz_to_rot_matrix(tuple(self._orientation.tolist())).astype(np.float32)
        dirs_world = dirs_cam @ rot.T
        origin = self._position.astype(np.float32)
        z_scale = np.abs(dirs_cam[:, 2])

        t0 = time.perf_counter()
        p17 = self._ensure_p17()
        if p17 is not None:
            try:
                origins_arr = np.broadcast_to(origin, dirs_world.shape)
                raw_dists, raw_hits, _ = p17.cast_batch_numpy(
                    origins_arr, dirs_world, max_distance=self._max_range, tmin=0.05
                )
                dists = np.where(raw_hits != 0, raw_dists, np.float32(np.inf)).astype(np.float32)
                depth = (dists * z_scale).reshape(h, w).astype(np.float32)
                self._last_ray_ms = (time.perf_counter() - t0) * 1000.0
                self._last_depth_backend = "vulkan-ray-query-p17"

                if self._last_storm_rgba is not None:
                    rgba = _resize_rgba_nearest(self._last_storm_rgba, w, h)
                    return depth, rgba, "radeon-storm-viewport+vulkan-rayquery-p17"

                # Depth-gradient fallback RGBA when Storm viewport capture wasn't triggered.
                hit_mask = np.isfinite(depth)
                norm_d = np.clip(1.0 - np.where(hit_mask, depth, self._max_range) / max(1.0, self._max_range), 0.15, 1.0)
                rgba = np.zeros((h, w, 4), dtype=np.uint8)
                rgba[..., 0] = np.where(hit_mask, np.clip(norm_d * 210.0, 0, 255), 24).astype(np.uint8)
                rgba[..., 1] = np.where(hit_mask, np.clip(norm_d * 220.0, 0, 255), 30).astype(np.uint8)
                rgba[..., 2] = np.where(hit_mask, np.clip(norm_d * 235.0, 0, 255), 42).astype(np.uint8)
                rgba[..., 3] = 255
                return depth, rgba, "vulkan-ray-query-p17"
            except Exception:
                pass

        origins = np.broadcast_to(origin, dirs_world.shape).copy()
        v0, v1, v2 = self._triangles()
        dists, normals = raycast_triangles_batch(origins, dirs_world, v0, v1, v2, max_range=self._max_range)
        depth = (dists * z_scale).reshape(h, w).astype(np.float32)
        self._last_ray_ms = (time.perf_counter() - t0) * 1000.0
        self._last_depth_backend = "radeon-cpu-raycast"

        if self._last_storm_rgba is not None:
            rgba = _resize_rgba_nearest(self._last_storm_rgba, w, h)
            return depth, rgba, "radeon-storm-viewport+cpu-raycast"

        light_dir = np.array([0.4, 0.5, 0.76], dtype=np.float32)
        ndotl = np.clip(np.abs(np.sum(normals * light_dir[None, :], axis=1)), 0.15, 1.0).reshape(h, w)
        hit = np.isfinite(depth)
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[..., 0] = np.where(hit, np.clip(ndotl * 210.0, 0, 255), 24).astype(np.uint8)
        rgba[..., 1] = np.where(hit, np.clip(ndotl * 220.0, 0, 255), 30).astype(np.uint8)
        rgba[..., 2] = np.where(hit, np.clip(ndotl * 235.0, 0, 255), 42).astype(np.uint8)
        rgba[..., 3] = 255
        return depth, rgba, "radeon-cpu-raycast"

    def get_rgba(self) -> np.ndarray:
        _, rgba, _ = self._render_raycast_depth_and_rgba()
        return rgba

    def get_rgb(self) -> np.ndarray:
        return self.get_rgba()[..., :3].copy()

    def get_depth(self) -> np.ndarray:
        depth, _, _ = self._render_raycast_depth_and_rgba()
        return depth

    def get_distance_to_image_plane(self) -> np.ndarray:
        return self.get_depth()

    def get_current_frame(self) -> dict[str, Any]:
        depth, rgba, backend = self._render_raycast_depth_and_rgba()
        frame: dict[str, Any] = {
            "rgba": rgba,
            "rgb": rgba[..., :3],
            "backend": backend,
            "depth_backend": self._last_depth_backend,
            "ray_time_ms": round(self._last_ray_ms, 3),
        }
        if self._distance_enabled:
            frame["distance_to_image_plane"] = depth
        return frame


class RadeonLidar:
    """Drop-in AMD Radeon 3D rotary LiDAR matching `isaacsim.sensors.rtx.LidarRtx`."""

    def __init__(
        self,
        prim_path: str,
        name: str = "lidar",
        position: Any = None,
        orientation: Any = None,
        translation: Any = None,
        config_file_name: str = "Example_Rotary",
        horizontal_samples: int = 180,
        vertical_channels: int = 16,
        min_elevation_deg: float = -15.0,
        max_elevation_deg: float = 15.0,
        min_range: float = 0.2,
        max_range: float = 30.0,
    ) -> None:
        self.prim_path = str(prim_path)
        self.name = str(name)
        self.config_file_name = str(config_file_name)
        pos = translation if translation is not None else position
        self._position = np.array(pos if pos is not None else [0.0, 0.0, 0.5], dtype=np.float64)
        self._orientation = np.array(
            orientation if orientation is not None else [1.0, 0.0, 0.0, 0.0], dtype=np.float64
        )
        self.horizontal_samples = max(4, int(horizontal_samples))
        self.vertical_channels = max(1, int(vertical_channels))
        self.min_elevation_deg = float(min_elevation_deg)
        self.max_elevation_deg = float(max_elevation_deg)
        self.min_range = float(min_range)
        self.max_range = float(max_range)
        self._stage: Any = None
        self._override_triangles: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._p17_backend: Any | None = None
        self._p17_stage: Any | None = None
        self._initialized = False

    def close(self) -> None:
        if self._p17_backend is not None:
            try:
                self._p17_backend.close()
            except Exception:
                pass
        self._p17_backend = None
        self._p17_stage = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def initialize(self, physics_sim_view: Any = None) -> None:
        del physics_sim_view
        try:
            import omni.usd  # type: ignore
            from pxr import Gf, UsdGeom  # type: ignore

            stage = omni.usd.get_context().get_stage()
            if stage is not None:
                self._stage = stage
                xf = UsdGeom.Xform.Define(stage, self.prim_path)
                xf.ClearXformOpOrder()
                xf.AddTranslateOp().Set(Gf.Vec3d(*self._position.tolist()))
        except Exception:
            pass
        self._initialized = True

    def attach_annotator(self, annotator_name: str) -> None:
        _ = annotator_name

    def _ensure_p17(self) -> Any | None:
        if self._override_triangles is not None or self._stage is None:
            return None
        if self._p17_backend is not None and self._p17_stage is self._stage:
            return self._p17_backend
        self.close()
        self._p17_backend = _try_create_p17_backend(self._stage, include_visual_geometry=True)
        self._p17_stage = self._stage if self._p17_backend is not None else None
        return self._p17_backend

    def get_current_frame(self) -> dict[str, Any]:
        az = np.linspace(-math.pi, math.pi, self.horizontal_samples, endpoint=False, dtype=np.float32)
        if self.vertical_channels == 1:
            el_deg = np.array([0.0], dtype=np.float32)
        else:
            el_deg = np.linspace(
                self.min_elevation_deg, self.max_elevation_deg, self.vertical_channels, dtype=np.float32
            )
        el = np.deg2rad(el_deg)
        az_g, el_g = np.meshgrid(az, el)
        az_f = az_g.reshape(-1)
        el_f = el_g.reshape(-1)
        ce = np.cos(el_f)
        dirs_local = np.stack([ce * np.cos(az_f), ce * np.sin(az_f), np.sin(el_f)], axis=-1)

        rot = _quat_wxyz_to_rot_matrix(tuple(self._orientation.tolist())).astype(np.float32)
        dirs_world = dirs_local @ rot.T
        origin = self._position.astype(np.float32)

        t0 = time.perf_counter()
        backend_name = "radeon-cpu-raycast"
        p17 = self._ensure_p17()
        dists: np.ndarray | None = None

        if p17 is not None:
            try:
                is_identity_rot = bool(np.allclose(rot, np.eye(3, dtype=np.float32), atol=1e-4))
                if is_identity_rot:
                    # Fast GPU-native rotary pattern shader + zero-loop NumPy readback.
                    raw_dists, raw_hits, _ = p17.lidar_scan_gpu_numpy(
                        origin,
                        azimuth_samples=self.horizontal_samples,
                        vertical_angles=el_deg,
                        max_distance=self.max_range,
                        yaw_offset_deg=-180.0,
                        tmin=self.min_range,
                    )
                    dists = np.where(raw_hits != 0, raw_dists, np.float32(np.inf)).astype(np.float32)
                    backend_name = "vulkan-ray-query-p17-gpu-lidar"
                else:
                    origins_arr = np.broadcast_to(origin, dirs_world.shape)
                    raw_dists, raw_hits, _ = p17.cast_batch_numpy(
                        origins_arr, dirs_world, max_distance=self.max_range, tmin=self.min_range
                    )
                    dists = np.where(raw_hits != 0, raw_dists, np.float32(np.inf)).astype(np.float32)
                    backend_name = "vulkan-ray-query-p17"
            except Exception:
                dists = None

        if dists is None:
            origins = np.broadcast_to(origin, dirs_world.shape).copy()
            if self._override_triangles is not None:
                v0, v1, v2 = self._override_triangles
            elif self._stage is not None:
                v0, v1, v2 = _extract_stage_triangles_usd(self._stage)
            else:
                empty = np.zeros((0, 3), dtype=np.float32)
                v0, v1, v2 = empty, empty, empty
            dists, _ = raycast_triangles_batch(
                origins, dirs_world, v0, v1, v2, min_range=self.min_range, max_range=self.max_range
            )
            backend_name = "radeon-cpu-raycast"

        ray_ms = (time.perf_counter() - t0) * 1000.0
        hit = np.isfinite(dists) & (dists >= self.min_range) & (dists <= self.max_range)
        hit_dists = dists[hit]
        hit_pts = dirs_local[hit] * hit_dists[:, None]
        hit_az = az_f[hit]
        hit_el = el_f[hit]
        intensity = np.clip(1.0 - (hit_dists / max(1.0, self.max_range)), 0.05, 1.0).astype(np.float32)
        return {
            "data": hit_pts.astype(np.float32),
            "distance": hit_dists.astype(np.float32),
            "azimuth": hit_az.astype(np.float32),
            "elevation": hit_el.astype(np.float32),
            "intensity": intensity,
            "num_points": int(hit_pts.shape[0]),
            "backend": backend_name,
            "ray_time_ms": round(ray_ms, 3),
        }


class RadeonExperimentalLidar:
    """Drop-in adapter for `isaacsim.sensors.experimental.rtx.Lidar`."""

    def __init__(self, paths: list[str]) -> None:
        self.paths = list(paths)

    @classmethod
    def create(
        cls,
        paths: str | list[str],
        *,
        config: str = "",
        tick_rate: float | None = None,
        translations: Any = None,
        orientations: Any = None,
        attributes: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> "RadeonExperimentalLidar":
        del config, kwargs
        path_list = [paths] if isinstance(paths, str) else list(paths)
        try:
            import omni.usd
            from pxr import Gf, Sdf, UsdGeom

            stage = omni.usd.get_context().get_stage()
            if stage is not None:
                for idx, p in enumerate(path_list):
                    xf = UsdGeom.Xform.Define(stage, p)
                    prim = xf.GetPrim()
                    if translations is not None and idx < len(translations):
                        t = translations[idx]
                        xf.AddTranslateOp().Set(Gf.Vec3d(float(t[0]), float(t[1]), float(t[2])))
                    if orientations is not None and idx < len(orientations):
                        q = orientations[idx]
                        xf.AddOrientOp().Set(Gf.Quatf(float(q[0]), float(q[1]), float(q[2]), float(q[3])))
                    if tick_rate is not None:
                        prim.CreateAttribute("omni:sensor:Core:scanRateBaseHz", Sdf.ValueTypeNames.Float).Set(
                            float(tick_rate)
                        )
                    for k, v in (attributes or {}).items():
                        if isinstance(v, bool):
                            prim.CreateAttribute(k, Sdf.ValueTypeNames.Bool).Set(v)
                        elif isinstance(v, int):
                            prim.CreateAttribute(k, Sdf.ValueTypeNames.Int).Set(v)
                        elif isinstance(v, float):
                            prim.CreateAttribute(k, Sdf.ValueTypeNames.Float).Set(v)
                        else:
                            prim.CreateAttribute(k, Sdf.ValueTypeNames.String).Set(str(v))
        except Exception:
            pass
        return cls(path_list)


class _RadeonSensorMetaFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Non-invasive import hook intercepting only NVIDIA-RTX-dependent sensor modules."""

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        del path, target
        if fullname in _SENSOR_TARGET_MODULES:
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec: Any) -> types.ModuleType:
        mod = types.ModuleType(spec.name)
        mod.__path__ = []  # type: ignore[attr-defined]
        return mod

    def exec_module(self, module: types.ModuleType) -> None:
        if module.__name__ == "isaacsim.sensors.camera":
            setattr(module, "Camera", RadeonCamera)
        elif module.__name__ == "isaacsim.sensors.rtx":
            setattr(module, "LidarRtx", RadeonLidar)
        elif module.__name__ == "isaacsim.sensors.experimental.rtx":
            setattr(module, "Lidar", RadeonExperimentalLidar)
            setattr(module, "LidarRtx", RadeonLidar)
            setattr(module, "Camera", RadeonCamera)


_META_FINDER = _RadeonSensorMetaFinder()


def install_official_sensor_aliases() -> None:
    """Register RadeonCamera and RadeonLidar under official isaacsim.sensors.* import paths.

    Preserves real installed `isaacsim` and `isaacsim.sensors` packages (e.g.
    `isaacsim.sensors.experimental.physics` IMU/Contact sensors) when present.
    """
    if _META_FINDER not in sys.meta_path:
        sys.meta_path.insert(0, _META_FINDER)

    def _ensure_pkg(fullname: str) -> types.ModuleType:
        parts = fullname.split(".")
        cur = ""
        parent = None
        for part in parts:
            cur = f"{cur}.{part}" if cur else part
            if cur in sys.modules:
                mod = sys.modules[cur]
            else:
                mod = None
                if cur not in _SENSOR_TARGET_MODULES:
                    try:
                        mod = importlib.import_module(cur)
                    except Exception:
                        mod = None
                if mod is None:
                    mod = types.ModuleType(cur)
                    mod.__path__ = []  # type: ignore[attr-defined]
                    sys.modules[cur] = mod
                if parent is not None:
                    setattr(parent, part, mod)
            parent = mod
        assert parent is not None
        return parent

    cam_mod = _ensure_pkg("isaacsim.sensors.camera")
    setattr(cam_mod, "Camera", RadeonCamera)
    rtx_mod = _ensure_pkg("isaacsim.sensors.rtx")
    setattr(rtx_mod, "LidarRtx", RadeonLidar)
    exp_rtx_mod = _ensure_pkg("isaacsim.sensors.experimental.rtx")
    setattr(exp_rtx_mod, "Lidar", RadeonExperimentalLidar)
    setattr(exp_rtx_mod, "LidarRtx", RadeonLidar)
    setattr(exp_rtx_mod, "Camera", RadeonCamera)
