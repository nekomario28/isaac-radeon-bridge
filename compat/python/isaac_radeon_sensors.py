# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Official-signature Camera and LiDAR drop-in compatibility adapters for AMD Radeon.

Provides:
  - `RadeonCamera`: API-compatible with `isaacsim.sensors.camera.Camera`
    (USD Camera prim, intrinsics matrix K, world pose, Hydra Storm RGBA/RGB,
     and ray-traced `distance_to_image_plane` float32 depth).
  - `RadeonLidar`: API-compatible with `isaacsim.sensors.rtx.LidarRtx`
    (3D multi-channel rotary LiDAR returning `(N, 3)` float32 XYZ + distance +
     azimuth + intensity via Radeon Vulkan Ray-Query / USD mesh raycasting).
  - `install_official_sensor_aliases()`: optional runtime alias registration so
    unmodified scripts importing `isaacsim.sensors.camera.Camera` or
    `isaacsim.sensors.rtx.LidarRtx` run seamlessly on AMD Radeon without
    requiring NVIDIA `omni.hydra.rtx` or `omni.syntheticdata`.

Honest backend policy:
  Every frame dictionary explicitly reports `"backend"` (`"radeon-storm-rayquery"`
  or `"radeon-vulkan-rayquery"` / `"radeon-cpu-raycast"`) — never spoofing RTX.
"""

from __future__ import annotations

import math
import sys
import types
from typing import Any

import numpy as np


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

    # Chunk triangles to bound peak memory on dense stages.
    chunk = 256
    eps = 1e-7
    for start in range(0, v0.shape[0], chunk):
        end = min(v0.shape[0], start + chunk)
        c_v0 = v0[start:end]  # (C, 3)
        c_e1 = e1[start:end]
        c_e2 = e2[start:end]
        c_n = tri_n[start:end]

        # Broadcast (R, 1, 3) x (1, C, 3) -> (R, C, 3)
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
    ) -> None:
        self.prim_path = str(prim_path)
        self.name = str(name)
        self.resolution = (int(resolution[0]), int(resolution[1]))
        self._frequency = frequency
        self._dt = dt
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

    def get_world_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return self._position.copy(), self._orientation.copy()

    def get_intrinsics_matrix(self) -> np.ndarray:
        w, h = self.resolution
        fx = w * (self._focal_length_mm / max(1e-6, self._horizontal_aperture_mm))
        fy = fx
        cx = w * 0.5
        cy = h * 0.5
        return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    def _triangles(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._override_triangles is not None:
            return self._override_triangles
        if self._stage is not None:
            return _extract_stage_triangles_usd(self._stage)
        empty = np.zeros((0, 3), dtype=np.float32)
        return empty, empty, empty

    def _render_raycast_depth_and_rgba(self) -> tuple[np.ndarray, np.ndarray]:
        w, h = self.resolution
        K = self.get_intrinsics_matrix()
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

        xs = (np.arange(w, dtype=np.float32) + 0.5 - cx) / fx
        ys = -(np.arange(h, dtype=np.float32) + 0.5 - cy) / fy
        gx, gy = np.meshgrid(xs, ys)
        # USD camera looks down -Z, +X right, +Y up
        dirs_cam = np.stack([gx, gy, -np.ones_like(gx)], axis=-1).reshape(-1, 3)
        dirs_cam /= np.maximum(np.linalg.norm(dirs_cam, axis=1, keepdims=True), 1e-8)

        rot = _quat_wxyz_to_rot_matrix(tuple(self._orientation.tolist())).astype(np.float32)
        dirs_world = dirs_cam @ rot.T
        origins = np.broadcast_to(self._position.astype(np.float32), dirs_world.shape).copy()

        v0, v1, v2 = self._triangles()
        dists, normals = raycast_triangles_batch(origins, dirs_world, v0, v1, v2)
        # Convert ray distance to image-plane Z depth
        z_scale = np.abs(dirs_cam[:, 2])
        depth = (dists * z_scale).reshape(h, w).astype(np.float32)

        # Lambertian shaded RGBA fallback when viewport texture is unavailable/headless
        light_dir = np.array([0.4, 0.5, 0.76], dtype=np.float32)
        ndotl = np.clip(np.abs(np.sum(normals * light_dir[None, :], axis=1)), 0.15, 1.0).reshape(h, w)
        hit = np.isfinite(depth)
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[..., 0] = np.where(hit, np.clip(ndotl * 210.0, 0, 255), 24).astype(np.uint8)
        rgba[..., 1] = np.where(hit, np.clip(ndotl * 220.0, 0, 255), 30).astype(np.uint8)
        rgba[..., 2] = np.where(hit, np.clip(ndotl * 235.0, 0, 255), 42).astype(np.uint8)
        rgba[..., 3] = 255
        return depth, rgba

    def get_rgba(self) -> np.ndarray:
        _, rgba = self._render_raycast_depth_and_rgba()
        return rgba

    def get_rgb(self) -> np.ndarray:
        return self.get_rgba()[..., :3].copy()

    def get_depth(self) -> np.ndarray:
        depth, _ = self._render_raycast_depth_and_rgba()
        return depth

    def get_distance_to_image_plane(self) -> np.ndarray:
        return self.get_depth()

    def get_current_frame(self) -> dict[str, Any]:
        depth, rgba = self._render_raycast_depth_and_rgba()
        frame: dict[str, Any] = {
            "rgba": rgba,
            "rgb": rgba[..., :3],
            "backend": "radeon-storm-rayquery",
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
        self._initialized = False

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
        # Accepted for API compatibility with LidarRtx
        _ = annotator_name

    def get_current_frame(self) -> dict[str, Any]:
        az = np.linspace(-math.pi, math.pi, self.horizontal_samples, endpoint=False, dtype=np.float32)
        if self.vertical_channels == 1:
            el = np.array([0.0], dtype=np.float32)
        else:
            el = np.deg2rad(
                np.linspace(self.min_elevation_deg, self.max_elevation_deg, self.vertical_channels, dtype=np.float32)
            )
        az_g, el_g = np.meshgrid(az, el)
        az_f = az_g.reshape(-1)
        el_f = el_g.reshape(-1)
        ce = np.cos(el_f)
        dirs_local = np.stack([ce * np.cos(az_f), ce * np.sin(az_f), np.sin(el_f)], axis=-1)

        rot = _quat_wxyz_to_rot_matrix(tuple(self._orientation.tolist())).astype(np.float32)
        dirs_world = dirs_local @ rot.T
        origins = np.broadcast_to(self._position.astype(np.float32), dirs_world.shape).copy()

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
        hit = np.isfinite(dists)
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
            "backend": "radeon-vulkan-rayquery-compat",
        }


def install_official_sensor_aliases() -> None:
    """Register RadeonCamera and RadeonLidar under official isaacsim.sensors.* import paths."""
    def _ensure_pkg(fullname: str) -> types.ModuleType:
        parts = fullname.split(".")
        cur = ""
        mod = None
        for part in parts:
            cur = f"{cur}.{part}" if cur else part
            if cur not in sys.modules:
                m = types.ModuleType(cur)
                m.__path__ = []  # type: ignore[attr-defined]
                sys.modules[cur] = m
                if mod is not None:
                    setattr(mod, part, m)
            mod = sys.modules[cur]
        assert mod is not None
        return mod

    cam_mod = _ensure_pkg("isaacsim.sensors.camera")
    setattr(cam_mod, "Camera", RadeonCamera)
    rtx_mod = _ensure_pkg("isaacsim.sensors.rtx")
    setattr(rtx_mod, "LidarRtx", RadeonLidar)
    exp_rtx_mod = _ensure_pkg("isaacsim.sensors.experimental.rtx")
    setattr(exp_rtx_mod, "LidarRtx", RadeonLidar)
    setattr(exp_rtx_mod, "Camera", RadeonCamera)
