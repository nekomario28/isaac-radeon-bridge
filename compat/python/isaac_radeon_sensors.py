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
    "isaacsim.sensors.camera.camera",
    "isaacsim.sensors.rtx",
    "isaacsim.sensors.rtx.lidar_rtx",
    "isaacsim.sensors.experimental.rtx",
    "omni.isaac.sensor",
}
_REPLICATOR_TARGET_MODULES = {
    "omni.replicator.core",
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


def _extract_stage_triangles_usd(
    stage: Any,
    *,
    return_prim_paths: bool = False,
) -> tuple[Any, ...]:
    """Extract world-space triangle vertices (v0, v1, v2) from all visible USD meshes & cubes."""
    from pxr import Gf, UsdGeom  # type: ignore

    v0_list: list[np.ndarray] = []
    v1_list: list[np.ndarray] = []
    v2_list: list[np.ndarray] = []
    tri_pid_list: list[int] = []
    prim_paths: list[str] = []

    xcache = UsdGeom.XformCache()
    for prim in stage.Traverse():
        if not prim.IsActive():
            continue
        imageable = UsdGeom.Imageable(prim)
        if imageable.ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        if imageable.ComputePurpose() in (UsdGeom.Tokens.guide, UsdGeom.Tokens.proxy):
            continue
        xform = xcache.GetLocalToWorldTransform(prim)
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            pts = mesh.GetPointsAttr().Get()
            counts = mesh.GetFaceVertexCountsAttr().Get()
            indices = mesh.GetFaceVertexIndicesAttr().Get()
            if not pts or not counts or not indices:
                continue
            pid = len(prim_paths) + 1
            prim_paths.append(str(prim.GetPath()))
            wpts = np.array(
                [[xform.Transform(Gf.Vec3d(p[0], p[1], p[2]))[k] for k in range(3)] for p in pts],
                dtype=np.float32,
            )
            n_pts = int(wpts.shape[0])
            n_idx = len(indices)
            cursor = 0
            for c in counts:
                c_int = int(c)
                if c_int >= 3 and cursor + c_int <= n_idx:
                    i0 = int(indices[cursor])
                    if 0 <= i0 < n_pts:
                        for k in range(1, c_int - 1):
                            i1 = int(indices[cursor + k])
                            i2 = int(indices[cursor + k + 1])
                            if 0 <= i1 < n_pts and 0 <= i2 < n_pts:
                                v0_list.append(wpts[i0])
                                v1_list.append(wpts[i1])
                                v2_list.append(wpts[i2])
                                tri_pid_list.append(pid)
                cursor += max(0, c_int)
        elif prim.IsA(UsdGeom.Cube):
            cube = UsdGeom.Cube(prim)
            half = float(cube.GetSizeAttr().Get() or 2.0) * 0.5
            pid = len(prim_paths) + 1
            prim_paths.append(str(prim.GetPath()))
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
                tri_pid_list.append(pid)

    if not v0_list:
        empty = np.zeros((0, 3), dtype=np.float32)
        if return_prim_paths:
            return empty, empty, empty, np.zeros((0,), dtype=np.int32), []
        return empty, empty, empty
    v0 = np.asarray(v0_list, dtype=np.float32)
    v1 = np.asarray(v1_list, dtype=np.float32)
    v2 = np.asarray(v2_list, dtype=np.float32)
    if return_prim_paths:
        return v0, v1, v2, np.asarray(tri_pid_list, dtype=np.int32), prim_paths
    return v0, v1, v2


def raycast_triangles_batch(
    origins: np.ndarray,
    directions: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    min_range: float = 0.05,
    max_range: float = 50.0,
    tri_prim_ids: np.ndarray | None = None,
) -> tuple[Any, ...]:
    """Vectorized Moller-Trumbore ray-triangle intersection returning (distances, hit_normals[, hit_prim_ids])."""
    n_rays = origins.shape[0]
    dists = np.full((n_rays,), np.inf, dtype=np.float32)
    normals = np.zeros((n_rays, 3), dtype=np.float32)
    hit_pids = np.full((n_rays,), -1, dtype=np.int32)
    if v0.shape[0] == 0 or n_rays == 0:
        if tri_prim_ids is not None:
            return dists, normals, hit_pids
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
        c_pid = tri_prim_ids[start:end] if tri_prim_ids is not None else None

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
            if c_pid is not None:
                hit_pids[improved] = c_pid[best_idx[improved]]

    # Orient hit normals toward incoming ray direction
    hit_mask = np.isfinite(dists)
    if np.any(hit_mask):
        dot = np.sum(normals * directions, axis=1)
        flip = hit_mask & (dot > 0.0)
        normals[flip] = -normals[flip]

    if tri_prim_ids is not None:
        return dists, normals, hit_pids
    return dists, normals


_BBOX_2D_DTYPE = np.dtype([
    ("semanticId", "<u4"),
    ("x_min", "<i4"),
    ("y_min", "<i4"),
    ("x_max", "<i4"),
    ("y_max", "<i4"),
    ("occlusionRatio", "<f4"),
])


def _extract_semantic_label_usd(stage: Any, prim_path: str) -> str:
    """Resolve USD SemanticsAPI / SemanticsLabelsAPI class label walking up ancestors."""
    if stage is None or not prim_path:
        return "unlabeled"
    try:
        prim = stage.GetPrimAtPath(prim_path)
        while prim and prim.IsValid() and str(prim.GetPath()) != "/":
            # 1. Isaac Sim Semantics.SemanticsAPI (`semantic:<instance>:params:semanticData`)
            for attr in prim.GetAttributes():
                name = attr.GetName()
                if name.startswith("semantic:") and name.endswith(":params:semanticData"):
                    val = attr.Get()
                    if val is not None and str(val).strip():
                        return str(val).strip()
                if name.startswith("semantics:labels:"):
                    val = attr.Get()
                    if val:
                        if isinstance(val, str):
                            return val.strip()
                        try:
                            first = str(val[0]).strip()
                            if first:
                                return first
                        except Exception:
                            pass
            cdata = prim.GetCustomData()
            if isinstance(cdata, dict):
                for key in ("semantic_class", "semanticClass", "class"):
                    if cdata.get(key):
                        return str(cdata[key]).strip()
            prim = prim.GetParent()
    except Exception:
        pass
    return "unlabeled"


def _compute_normals_from_hit_points(
    hit_points: np.ndarray,
    prim_ids: np.ndarray,
    dirs_world: np.ndarray,
) -> np.ndarray:
    """Vectorized world-space surface normals from (H, W, 3) ray hits respecting prim boundaries."""
    h, w = prim_ids.shape
    normals = np.zeros((h, w, 3), dtype=np.float32)
    valid = prim_ids > 0
    if not np.any(valid):
        return normals

    dx = np.zeros_like(hit_points)
    dy = np.zeros_like(hit_points)
    has_dx = np.zeros((h, w), dtype=bool)
    has_dy = np.zeros((h, w), dtype=bool)

    if w > 1:
        same_r = valid[:, :-1] & (prim_ids[:, 1:] == prim_ids[:, :-1])
        dx[:, :-1] = np.where(same_r[..., None], hit_points[:, 1:] - hit_points[:, :-1], dx[:, :-1])
        has_dx[:, :-1] |= same_r
        same_l = valid[:, 1:] & (~has_dx[:, 1:]) & (prim_ids[:, :-1] == prim_ids[:, 1:])
        dx[:, 1:] = np.where(same_l[..., None], hit_points[:, 1:] - hit_points[:, :-1], dx[:, 1:])
        has_dx[:, 1:] |= same_l

    if h > 1:
        same_d = valid[:-1, :] & (prim_ids[1:, :] == prim_ids[:-1, :])
        dy[:-1, :] = np.where(same_d[..., None], hit_points[1:, :] - hit_points[:-1, :], dy[:-1, :])
        has_dy[:-1, :] |= same_d
        same_u = valid[1:, :] & (~has_dy[1:, :]) & (prim_ids[:-1, :] == prim_ids[1:, :])
        dy[1:, :] = np.where(same_u[..., None], hit_points[1:, :] - hit_points[:-1, :], dy[1:, :])
        has_dy[1:, :] |= same_u

    raw_n = np.cross(dx, dy)
    norms = np.linalg.norm(raw_n, axis=-1, keepdims=True)
    good = valid & has_dx & has_dy & (norms[..., 0] > 1e-7)
    unit_n = np.where(good[..., None], raw_n / np.maximum(norms, np.float32(1e-8)), np.float32(0.0))

    dirs_hw = dirs_world.reshape(h, w, 3)
    dot = np.sum(unit_n * dirs_hw, axis=-1)
    unit_n = np.where((good & (dot > 0.0))[..., None], -unit_n, unit_n)

    # Fallback for 1-px silhouette/isolated hits: face camera ray
    isolated = valid & (~good)
    normals = np.where(isolated[..., None], -dirs_hw, unit_n).astype(np.float32)
    return normals


def _compute_tight_bboxes_2d(
    inst_ids: np.ndarray,
    inst_to_sem: dict[int, int],
    inst_to_path: dict[int, str],
) -> tuple[np.ndarray, list[str]]:
    """Compute Replicator-compatible bounding_box_2d_tight from per-pixel instance IDs."""
    rows: list[tuple[int, int, int, int, int, float]] = []
    paths: list[str] = []
    unique_ids = np.unique(inst_ids)
    for raw_id in unique_ids:
        iid = int(raw_id)
        if iid <= 0:
            continue
        ys, xs = np.nonzero(inst_ids == iid)
        if xs.size == 0:
            continue
        sem_id = int(inst_to_sem.get(iid, 0))
        rows.append((sem_id, int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()), 0.0))
        paths.append(inst_to_path.get(iid, ""))
    if not rows:
        return np.zeros((0,), dtype=_BBOX_2D_DTYPE), []
    return np.array(rows, dtype=_BBOX_2D_DTYPE), paths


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
        self._explicit_pose = pos is not None or orientation is not None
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
        self._distance_to_camera_enabled = False
        self._normals_enabled = False
        self._semantic_seg_enabled = False
        self._instance_id_seg_enabled = False
        self._instance_seg_enabled = False
        self._bbox_2d_tight_enabled = False
        self._pointcloud_enabled = False
        self._prim_id_enabled = False
        self._override_triangles: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._override_prim_ids: np.ndarray | None = None
        self._override_prim_paths: list[str] | None = None
        self._override_semantic_labels: dict[str, str] = {}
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
                existing = stage.GetPrimAtPath(self.prim_path)
                existed_any = bool(existing and existing.IsValid())
                existed_cam = bool(existed_any and existing.IsA(UsdGeom.Camera))
                if existed_any:
                    self._prim = existing
                    cam = UsdGeom.Camera(existing) if existed_cam else None
                else:
                    cam = UsdGeom.Camera.Define(stage, self.prim_path)
                    self._prim = cam.GetPrim()
                if existed_any and not self._explicit_pose:
                    # Preserve existing prim type (e.g. Xform/OmniLidar/Camera), intrinsics & authored USD pose
                    if cam is not None:
                        fl = cam.GetFocalLengthAttr().Get()
                        hap = cam.GetHorizontalApertureAttr().Get()
                        if fl is not None and float(fl) > 0.0:
                            self._focal_length_mm = float(fl)
                        if hap is not None and float(hap) > 0.0:
                            self._horizontal_aperture_mm = float(hap)
                    m = UsdGeom.XformCache().GetLocalToWorldTransform(self._prim)
                    self._position = np.array([m[3][0], m[3][1], m[3][2]], dtype=np.float64)
                    q = m.ExtractRotationQuat()
                    im = q.GetImaginary()
                    self._orientation = np.array([q.GetReal(), im[0], im[1], im[2]], dtype=np.float64)
                else:
                    if not existed_any and cam is not None:
                        cam.CreateFocalLengthAttr(self._focal_length_mm)
                        cam.CreateHorizontalApertureAttr(self._horizontal_aperture_mm)
                    xf = UsdGeom.Xformable(self._prim)
                    xf.ClearXformOpOrder()
                    xf.AddTranslateOp().Set(Gf.Vec3d(*self._position.tolist()))
                    w, x, y, z = self._orientation.tolist()
                    xf.AddOrientOp().Set(Gf.Quatf(float(w), Gf.Vec3f(float(x), float(y), float(z))))
        except Exception:
            pass
        self._initialized = True

    def add_distance_to_image_plane_to_frame(self) -> None:
        self._distance_enabled = True

    def add_distance_to_camera_to_frame(self) -> None:
        self._distance_to_camera_enabled = True

    def add_normals_to_frame(self) -> None:
        self._normals_enabled = True

    def add_semantic_segmentation_to_frame(self, init_params: dict[str, Any] | None = None) -> None:
        del init_params
        self._semantic_seg_enabled = True

    def add_instance_id_segmentation_to_frame(self, init_params: dict[str, Any] | None = None) -> None:
        del init_params
        self._instance_id_seg_enabled = True

    def add_instance_segmentation_to_frame(self, init_params: dict[str, Any] | None = None) -> None:
        del init_params
        self._instance_seg_enabled = True

    def add_bounding_box_2d_tight_to_frame(self, init_params: dict[str, Any] | None = None) -> None:
        del init_params
        self._bbox_2d_tight_enabled = True

    def add_pointcloud_to_frame(self, init_params: dict[str, Any] | None = None) -> None:
        del init_params
        self._pointcloud_enabled = True

    def add_prim_id_to_frame(self) -> None:
        self._prim_id_enabled = True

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

    async def capture_viewport_rgba_async(self, timeout_s: float = 5.0) -> np.ndarray | None:
        """Alias for live active Hydra viewport (Storm or HdRadeonPathTracer) RGBA capture."""
        return await self.capture_storm_rgba_async(timeout_s=timeout_s)

    def _triangles_with_ids(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
        if self._override_triangles is not None:
            v0, v1, v2 = self._override_triangles
            n_tri = v0.shape[0]
            if self._override_prim_ids is not None and len(self._override_prim_ids) == n_tri:
                pids = np.asarray(self._override_prim_ids, dtype=np.int32)
            else:
                pids = np.ones((n_tri,), dtype=np.int32)
            paths = list(self._override_prim_paths) if self._override_prim_paths is not None else ["/World/OverrideMesh"]
            return v0, v1, v2, pids, paths
        if self._stage is not None:
            return _extract_stage_triangles_usd(self._stage, return_prim_paths=True)
        empty = np.zeros((0, 3), dtype=np.float32)
        return empty, empty, empty, np.zeros((0,), dtype=np.int32), []

    def _render_aovs(self) -> dict[str, Any]:
        w, h = self.resolution
        K = self.get_intrinsics_matrix()
        dist = None
        if self._prim is not None:
            try:
                from isaac_radeon_rtx_sdg import compute_distorted_camera_rays, read_usd_camera_distortion

                dist = read_usd_camera_distortion(self._prim, w, h)
                if dist.get("model_id", 0) in (1, 2):
                    dirs_cam, _ = compute_distorted_camera_rays(w, h, K, dist)
                else:
                    dist = None
            except Exception:
                dist = None
        if dist is None:
            fx = max(abs(float(K[0, 0])), 1e-6)
            fy = max(abs(float(K[1, 1])), 1e-6)
            cx, cy = float(K[0, 2]), float(K[1, 2])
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
        backend_name = "radeon-cpu-raycast"
        dists_euclid: np.ndarray
        normals_hw: np.ndarray
        prim_id_hw: np.ndarray
        id_to_path: dict[int, str] = {}

        used_p17 = False
        if p17 is not None:
            try:
                origins_arr = np.broadcast_to(origin, dirs_world.shape)
                raw_dists, raw_hits, raw_ids = p17.cast_batch_numpy(
                    origins_arr, dirs_world, max_distance=self._max_range, tmin=0.05
                )
                hit_mask_flat = raw_hits != 0
                dists_euclid = np.where(hit_mask_flat, raw_dists, np.float32(np.inf)).astype(np.float32)
                self._last_ray_ms = (time.perf_counter() - t0) * 1000.0
                self._last_depth_backend = "vulkan-ray-query-p17"
                backend_name = (
                    "radeon-storm-viewport+vulkan-rayquery-p17"
                    if self._last_storm_rgba is not None
                    else "vulkan-ray-query-p17"
                )

                # Build compact deterministic 1..M prim IDs + USD path table
                raw_ids_hw = np.where(hit_mask_flat, raw_ids.astype(np.int64), -1).reshape(h, w)
                prim_id_hw = np.full((h, w), -1, dtype=np.int32)
                raw_to_compact: dict[int, int] = {}
                next_cid = 1
                for rpid in np.unique(raw_ids_hw):
                    irpid = int(rpid)
                    if irpid < 0:
                        continue
                    ident = p17.identity_for_id(irpid)
                    ppath = str(ident.get("prim_path") or ident.get("collider_path") or f"/Prim_{irpid}")
                    raw_to_compact[irpid] = next_cid
                    id_to_path[next_cid] = ppath
                    prim_id_hw[raw_ids_hw == irpid] = next_cid
                    next_cid += 1

                hit_pts_hw = (
                    origin[None, :] + np.where(hit_mask_flat, raw_dists, np.float32(0.0))[:, None] * dirs_world
                ).reshape(h, w, 3)
                normals_hw = _compute_normals_from_hit_points(hit_pts_hw, prim_id_hw, dirs_world)
                used_p17 = True
            except Exception:
                used_p17 = False

        if not used_p17:
            origins = np.broadcast_to(origin, dirs_world.shape).copy()
            v0, v1, v2, tri_pids, prim_paths = self._triangles_with_ids()
            dists_euclid, normals_flat, hit_pids_flat = raycast_triangles_batch(
                origins,
                dirs_world,
                v0,
                v1,
                v2,
                max_range=self._max_range,
                tri_prim_ids=tri_pids,
            )
            self._last_ray_ms = (time.perf_counter() - t0) * 1000.0
            self._last_depth_backend = "radeon-cpu-raycast"
            backend_name = (
                "radeon-storm-viewport+cpu-raycast"
                if self._last_storm_rgba is not None
                else "radeon-cpu-raycast"
            )
            normals_hw = normals_flat.reshape(h, w, 3).astype(np.float32)
            prim_id_hw = hit_pids_flat.reshape(h, w).astype(np.int32)
            id_to_path.update({idx: ppath for idx, ppath in enumerate(prim_paths, start=1)})

        depth_plane = (dists_euclid * z_scale).reshape(h, w).astype(np.float32)
        depth_cam = dists_euclid.reshape(h, w).astype(np.float32)

        if self._last_storm_rgba is not None:
            rgba = _resize_rgba_nearest(self._last_storm_rgba, w, h)
        else:
            hit = np.isfinite(depth_plane)
            light_dir = np.array([0.4, 0.5, 0.76], dtype=np.float32)
            ndotl = np.clip(np.abs(np.sum(normals_hw * light_dir[None, None, :], axis=-1)), 0.18, 1.0)
            rgba = np.zeros((h, w, 4), dtype=np.uint8)
            rgba[..., 0] = np.where(hit, np.clip(ndotl * 210.0, 0, 255), 24).astype(np.uint8)
            rgba[..., 1] = np.where(hit, np.clip(ndotl * 220.0, 0, 255), 30).astype(np.uint8)
            rgba[..., 2] = np.where(hit, np.clip(ndotl * 235.0, 0, 255), 42).astype(np.uint8)
            rgba[..., 3] = 255

        # Instance ID segmentation (0 = background, >0 = compact prim ID)
        inst_id_hw = np.where(prim_id_hw > 0, prim_id_hw, 0).astype(np.uint32)
        inst_id_labels: dict[str, str] = {"0": "BACKGROUND"}
        for cid, ppath in id_to_path.items():
            inst_id_labels[str(cid)] = ppath

        # Semantic segmentation (0 = BACKGROUND, 1..K = USD SemanticsAPI/LabelsAPI classes)
        sem_hw = np.zeros((h, w), dtype=np.uint32)
        sem_class_to_id: dict[str, int] = {}
        sem_id_to_labels: dict[str, dict[str, str]] = {"0": {"class": "BACKGROUND"}}
        inst_to_sem: dict[int, int] = {}
        for cid, ppath in id_to_path.items():
            label = self._override_semantic_labels.get(ppath) or _extract_semantic_label_usd(self._stage, ppath)
            if label not in sem_class_to_id:
                sid = len(sem_class_to_id) + 1
                sem_class_to_id[label] = sid
                sem_id_to_labels[str(sid)] = {"class": label}
            sid = sem_class_to_id[label]
            inst_to_sem[cid] = sid
            sem_hw[inst_id_hw == cid] = sid

        # World-space 3D pointcloud of hit pixels
        hit_flat = np.isfinite(dists_euclid)
        if np.any(hit_flat):
            pointcloud = (origin[None, :] + dists_euclid[hit_flat, None] * dirs_world[hit_flat]).astype(np.float32)
        else:
            pointcloud = np.zeros((0, 3), dtype=np.float32)

        bbox_data, bbox_paths = _compute_tight_bboxes_2d(inst_id_hw, inst_to_sem, id_to_path)

        return {
            "rgba": rgba,
            "rgb": rgba[..., :3],
            "distance_to_image_plane": depth_plane,
            "distance_to_camera": depth_cam,
            "normals": normals_hw,
            "prim_id": prim_id_hw,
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
            "semantic_segmentation": {
                "data": sem_hw,
                "info": {"idToLabels": sem_id_to_labels, "backend": backend_name},
            },
            "bounding_box_2d_tight": {
                "data": bbox_data,
                "info": {
                    "idToLabels": sem_id_to_labels,
                    "primPaths": bbox_paths,
                    "backend": backend_name,
                },
            },
            "pointcloud": {
                "data": pointcloud,
                "info": {"backend": backend_name},
            },
            "backend": backend_name,
        }

    def _render_raycast_depth_and_rgba(self) -> tuple[np.ndarray, np.ndarray, str]:
        aovs = self._render_aovs()
        return aovs["distance_to_image_plane"], aovs["rgba"], str(aovs["backend"])

    def get_rgba(self) -> np.ndarray:
        return self._render_aovs()["rgba"]

    def get_rgb(self) -> np.ndarray:
        return self.get_rgba()[..., :3].copy()

    def get_depth(self) -> np.ndarray:
        return self._render_aovs()["distance_to_image_plane"]

    def get_distance_to_image_plane(self) -> np.ndarray:
        return self._render_aovs()["distance_to_image_plane"]

    def get_distance_to_camera(self) -> np.ndarray:
        return self._render_aovs()["distance_to_camera"]

    def get_normals(self) -> np.ndarray:
        return self._render_aovs()["normals"]

    def get_prim_id(self) -> np.ndarray:
        return self._render_aovs()["prim_id"]

    def get_semantic_segmentation(self) -> dict[str, Any]:
        return self._render_aovs()["semantic_segmentation"]

    def get_instance_id_segmentation(self) -> dict[str, Any]:
        return self._render_aovs()["instance_id_segmentation"]

    def get_instance_segmentation(self) -> dict[str, Any]:
        return self._render_aovs()["instance_segmentation"]

    def get_bounding_box_2d_tight(self) -> dict[str, Any]:
        return self._render_aovs()["bounding_box_2d_tight"]

    def get_pointcloud(self) -> np.ndarray:
        return self._render_aovs()["pointcloud"]["data"]

    def get_current_frame(self) -> dict[str, Any]:
        aovs = self._render_aovs()
        frame: dict[str, Any] = {
            "rgba": aovs["rgba"],
            "rgb": aovs["rgb"],
            "backend": aovs["backend"],
            "depth_backend": self._last_depth_backend,
            "ray_time_ms": round(self._last_ray_ms, 3),
        }
        if self._distance_enabled:
            frame["distance_to_image_plane"] = aovs["distance_to_image_plane"]
        if self._distance_to_camera_enabled:
            frame["distance_to_camera"] = aovs["distance_to_camera"]
        if self._normals_enabled:
            frame["normals"] = aovs["normals"]
        if self._prim_id_enabled:
            frame["prim_id"] = aovs["prim_id"]
        if self._semantic_seg_enabled:
            frame["semantic_segmentation"] = aovs["semantic_segmentation"]
        if self._instance_id_seg_enabled:
            frame["instance_id_segmentation"] = aovs["instance_id_segmentation"]
        if self._instance_seg_enabled:
            frame["instance_segmentation"] = aovs["instance_segmentation"]
        if self._bbox_2d_tight_enabled:
            frame["bounding_box_2d_tight"] = aovs["bounding_box_2d_tight"]
        if self._pointcloud_enabled:
            frame["pointcloud"] = aovs["pointcloud"]
        return frame


class RadeonRenderProduct:
    """Drop-in render product descriptor matching `omni.replicator.core.create.render_product`."""

    def __init__(
        self,
        camera: Any,
        resolution: tuple[int, int] = (640, 480),
        *,
        name: str = "",
    ) -> None:
        self.resolution = (max(1, int(resolution[0])), max(1, int(resolution[1])))
        if isinstance(camera, RadeonCamera):
            self.camera = camera
            self.camera_prim_path = camera.prim_path
        elif hasattr(camera, "GetPath"):
            self.camera_prim_path = str(camera.GetPath())
            self.camera = RadeonCamera(prim_path=self.camera_prim_path, resolution=self.resolution)
            self.camera.initialize()
        elif hasattr(camera, "paths") and getattr(camera, "paths"):
            self.camera_prim_path = str(camera.paths[0])
            self.camera = RadeonCamera(prim_path=self.camera_prim_path, resolution=self.resolution)
            self.camera.initialize()
        else:
            self.camera_prim_path = str(camera)
            self.camera = RadeonCamera(prim_path=self.camera_prim_path, resolution=self.resolution)
            self.camera.initialize()
        self.path = name or f"/Render/RadeonRenderProduct_{abs(hash((self.camera_prim_path, self.resolution))) & 0xFFFF:04x}"
        self.hydra_texture = None
        self._ensure_usd_render_product()

    def _ensure_usd_render_product(self) -> None:
        """Define `UsdRender.Product` prim in the stage Session Layer so OgnIsaacCreateRenderProduct & ViewportManager work."""
        if "omni.usd" not in sys.modules:
            return
        try:
            import omni.usd  # type: ignore
            from pxr import Gf, Sdf, Usd, UsdRender  # type: ignore

            stage = omni.usd.get_context().get_stage()
            if stage is None:
                return
            w, h = self.resolution
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                rp = UsdRender.Product.Define(stage, self.path)
                rp.CreateResolutionAttr().Set(Gf.Vec2i(int(w), int(h)))
                if self.camera_prim_path.startswith("/"):
                    rp.CreateCameraRel().SetTargets([Sdf.Path(self.camera_prim_path)])
        except Exception:
            pass

    def _ensure_sdg_gate_nodes(self) -> None:
        """Create standard `/Render/PostProcess/SDGPipeline/*IsaacSimulationGate` nodes when OmniGraph is loaded."""
        if "omni.graph.core" not in sys.modules:
            return
        try:
            import omni.graph.core as og  # type: ignore
            import omni.usd  # type: ignore

            stage = omni.usd.get_context().get_stage()
            if stage is None:
                return
            rp_leaf = str(self.path).rsplit("/", 1)[-1]
            if not rp_leaf:
                return
            graph_path = "/Render/PostProcess/SDGPipeline"
            gate_names = (
                f"{rp_leaf}_LdrColorSDIsaacSimulationGate",
                f"{rp_leaf}_DistanceToImagePlaneSDIsaacSimulationGate",
                f"{rp_leaf}_PostProcessDispatchIsaacSimulationGate",
            )
            missing = [n for n in gate_names if not stage.GetPrimAtPath(f"{graph_path}/{n}").IsValid()]
            if not missing:
                return
            keys = og.Controller.Keys
            graph_spec: Any = graph_path if stage.GetPrimAtPath(graph_path).IsValid() else {
                "graph_path": graph_path,
                "evaluator_name": "push",
                "pipeline_stage": og.GraphPipelineStage.GRAPH_PIPELINE_STAGE_POSTRENDER,
            }
            og.Controller.edit(
                graph_spec,
                {
                    keys.CREATE_NODES: [(n, "isaacsim.core.nodes.IsaacSimulationGate") for n in missing],
                    keys.SET_VALUES: [(f"{n}.inputs:step", 1) for n in missing],
                },
            )
        except Exception:
            pass

    def destroy(self) -> None:
        self.camera.close()


class RadeonAnnotatorRegistry:
    """Drop-in registry matching `omni.replicator.core.AnnotatorRegistry`."""

    _default_annotators: list[str] = []
    _node_annotators: dict[str, dict[str, Any]] = {}
    _upstream: Any = None

    @classmethod
    def get_annotator(cls, annotator_name: str, **kwargs: Any) -> RadeonReplicatorAnnotator:
        if annotator_name in RadeonReplicatorAnnotator.SUPPORTED_TYPES:
            return RadeonReplicatorAnnotator(annotator_name, device=str(kwargs.get("device", "cpu")))
        if cls._upstream is not None and hasattr(cls._upstream, "get_annotator"):
            return cls._upstream.get_annotator(annotator_name, **kwargs)
        return RadeonReplicatorAnnotator(annotator_name, device=str(kwargs.get("device", "cpu")))

    @classmethod
    def get_registered_annotators(cls) -> list[str]:
        names = set(RadeonReplicatorAnnotator.SUPPORTED_TYPES) | set(cls._node_annotators.keys())
        if cls._upstream is not None and hasattr(cls._upstream, "get_registered_annotators"):
            try:
                names.update(cls._upstream.get_registered_annotators())
            except Exception:
                pass
        return sorted(names)

    @classmethod
    def register_annotator_from_node(cls, *args: Any, **kwargs: Any) -> None:
        name = str(kwargs.get("name", args[0] if args else ""))
        if name:
            cls._node_annotators[name] = {"args": args, "kwargs": kwargs}
        if cls._upstream is not None and hasattr(cls._upstream, "register_annotator_from_node"):
            try:
                cls._upstream.register_annotator_from_node(*args, **kwargs)
            except Exception:
                pass

    @classmethod
    def unregister_annotator(cls, name: str) -> None:
        cls._node_annotators.pop(str(name), None)
        if cls._upstream is not None and hasattr(cls._upstream, "unregister_annotator"):
            try:
                cls._upstream.unregister_annotator(name)
            except Exception:
                pass


class _RadeonReplicatorCreateNamespace:
    @staticmethod
    def render_product(
        camera: Any,
        resolution: tuple[int, int] = (640, 480),
        *,
        name: str = "",
        **kwargs: Any,
    ) -> RadeonRenderProduct:
        del kwargs
        return RadeonRenderProduct(camera=camera, resolution=resolution, name=name)


class _RadeonReplicatorStatus:
    STOPPED = "STOPPED"
    STOPPING = "STOPPING"
    STARTED = "STARTED"


class _RadeonReplicatorOrchestratorNamespace:
    _capture_on_play: bool = True
    Status = _RadeonReplicatorStatus

    @classmethod
    def get_status(cls) -> str:
        return cls.Status.STOPPED

    @classmethod
    def stop(cls) -> None:
        return None

    @classmethod
    def set_capture_on_play(cls, value: bool) -> None:
        cls._capture_on_play = bool(value)

    @staticmethod
    def step(rt_subframes: int = 1, delta_time: float | None = None, pause_timeline: bool = False) -> None:
        del rt_subframes, delta_time, pause_timeline
        try:
            import omni.kit.app  # type: ignore

            app = omni.kit.app.get_app()
            if app is not None:
                app.update()
        except Exception:
            pass
        try:
            from isaac_radeon_rtx_sdg import trigger_active_replicator_writers

            trigger_active_replicator_writers()
        except Exception:
            pass

    @staticmethod
    def wait_until_complete() -> None:
        return None


def _convert_annotator_device(val: Any, device: str) -> Any:
    dev = str(device or "cpu").strip().lower()
    if dev == "cpu":
        return val
    if dev.startswith("cuda"):
        def _to_gpu(arr: Any) -> Any:
            if not isinstance(arr, np.ndarray) or arr.dtype.fields is not None:
                return arr
            try:
                import torch  # type: ignore

                if torch.cuda.is_available():
                    return torch.as_tensor(np.ascontiguousarray(arr), device=dev)
            except Exception:
                pass
            try:
                import warp as wp  # type: ignore

                if wp.is_cuda_available():
                    return wp.array(np.ascontiguousarray(arr), device=dev if ":" in dev else "cuda:0")
            except Exception:
                pass
            return arr

        if isinstance(val, dict) and "data" in val:
            out = dict(val)
            out["data"] = _to_gpu(val["data"])
            return out
        return _to_gpu(val)
    return val


class RadeonReplicatorAnnotator:
    """Replicator-compatible AOV annotator backed by Vulkan PathTracer / P17 / Hydra."""

    SUPPORTED_TYPES: frozenset[str] = frozenset({
        "rgb",
        "rgba",
        "LdrColor",
        "distance_to_image_plane",
        "distance_to_camera",
        "depth",
        "normals",
        "prim_id",
        "semantic_segmentation",
        "instance_id_segmentation",
        "instance_segmentation",
        "bounding_box_2d_tight",
        "bounding_box_2d_loose",
        "bounding_box_3d",
        "pointcloud",
        "motion_vectors",
    })

    def __init__(
        self,
        annotator_name: str,
        camera: RadeonCamera | None = None,
        *,
        device: str = "cpu",
    ) -> None:
        if annotator_name not in self.SUPPORTED_TYPES:
            raise ValueError(
                f"Unsupported Radeon annotator {annotator_name!r}; "
                f"supported: {sorted(self.SUPPORTED_TYPES)}"
            )
        self.name = str(annotator_name)
        self._camera: RadeonCamera | None = camera
        self._owns_camera = False
        self._default_device = str(device or "cpu")

    def attach(self, render_products: Any) -> None:
        self.detach()
        target = render_products[0] if isinstance(render_products, (list, tuple)) and render_products else render_products
        if isinstance(target, RadeonRenderProduct):
            self._camera = target.camera
            self._owns_camera = False
        elif isinstance(target, RadeonCamera):
            self._camera = target
            self._owns_camera = False
        elif isinstance(target, str):
            cam = RadeonCamera(prim_path=target)
            cam.initialize()
            self._camera = cam
            self._owns_camera = True
        else:
            raise TypeError(
                f"Expected RadeonRenderProduct, RadeonCamera, or USD camera prim path, got {type(target).__name__}"
            )

    def detach(self) -> None:
        if self._owns_camera and self._camera is not None:
            try:
                self._camera.close()
            except Exception:
                pass
        self._camera = None
        self._owns_camera = False

    def __del__(self) -> None:
        try:
            self.detach()
        except Exception:
            pass

    def get_data(self, device: str | None = None) -> Any:
        if self._camera is None:
            raise RuntimeError(f"RadeonReplicatorAnnotator({self.name!r}) is not attached to a camera")
        eff_device = self._default_device if device is None else str(device)
        # Prefer Vulkan PathTracer AOVs when live USD stage is active and caller did not inject override triangles
        aovs: dict[str, Any] | None = None
        if self._camera._override_triangles is None and self._camera._stage is not None:
            try:
                from isaac_radeon_rtx_sdg import RadeonCameraSensor

                w, h = self._camera.resolution
                aovs = RadeonCameraSensor(self._camera.prim_path, resolution=(h, w))._render_all()
            except Exception:
                aovs = None
        if aovs is None:
            aovs = self._camera._render_aovs()
            if self.name == "bounding_box_2d_loose" and "bounding_box_2d_loose" not in aovs:
                aovs["bounding_box_2d_loose"] = aovs["bounding_box_2d_tight"]
            elif self.name == "bounding_box_3d" and "bounding_box_3d" not in aovs:
                from isaac_radeon_rtx_sdg import BBOX_3D_DTYPE

                aovs["bounding_box_3d"] = {
                    "data": np.zeros((0,), dtype=BBOX_3D_DTYPE),
                    "info": {"idToLabels": {"0": {"class": "BACKGROUND"}}, "primPaths": [], "backend": aovs["backend"]},
                }
            elif self.name == "motion_vectors" and "motion_vectors" not in aovs:
                w, h = self._camera.resolution
                aovs["motion_vectors"] = np.zeros((h, w, 2), dtype=np.float32)

        if self.name in ("rgba", "LdrColor"):
            val = aovs["rgba"]
        elif self.name == "rgb":
            val = aovs["rgb"]
        elif self.name in ("distance_to_image_plane", "depth"):
            val = aovs["distance_to_image_plane"]
        elif self.name == "distance_to_camera":
            val = aovs["distance_to_camera"]
        elif self.name == "normals":
            val = aovs["normals"]
        elif self.name == "prim_id":
            val = aovs["prim_id"]
        else:
            val = aovs[self.name]
        return _convert_annotator_device(val, eff_device)


def create_radeon_annotator(annotator_name: str, camera: RadeonCamera | None = None) -> RadeonReplicatorAnnotator:
    """Factory matching `omni.replicator.core.AnnotatorRegistry.get_annotator(name)`."""
    return RadeonReplicatorAnnotator(annotator_name, camera=camera)


RadeonAnnotatorRegistry._default_annotators = sorted(RadeonReplicatorAnnotator.SUPPORTED_TYPES)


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
        self._explicit_pose = pos is not None or orientation is not None
        self._position = np.array(pos if pos is not None else [0.0, 0.0, 0.5], dtype=np.float64)
        self._orientation = np.array(
            orientation if orientation is not None else [1.0, 0.0, 0.0, 0.0], dtype=np.float64
        )
        self.horizontal_samples = max(4, int(horizontal_samples))
        self.vertical_channels = max(1, int(vertical_channels))
        self.min_elevation_deg = float(min_elevation_deg) if math.isfinite(float(min_elevation_deg)) else -15.0
        self.max_elevation_deg = float(max_elevation_deg) if math.isfinite(float(max_elevation_deg)) else 15.0
        raw_min_r = float(min_range)
        raw_max_r = float(max_range)
        self.min_range = max(0.0, raw_min_r) if math.isfinite(raw_min_r) else 0.2
        self.max_range = max(self.min_range + 1e-3, raw_max_r) if math.isfinite(raw_max_r) else max(self.min_range + 1.0, 30.0)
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
                existing = stage.GetPrimAtPath(self.prim_path)
                if existing and existing.IsValid() and not self._explicit_pose:
                    m = UsdGeom.XformCache().GetLocalToWorldTransform(existing)
                    self._position = np.array([m[3][0], m[3][1], m[3][2]], dtype=np.float64)
                    q = m.ExtractRotationQuat()
                    im = q.GetImaginary()
                    self._orientation = np.array([q.GetReal(), im[0], im[1], im[2]], dtype=np.float64)
                else:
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

    def __init__(self, paths: list[str], *, config: str = "Example_Rotary", prims: list[Any] | None = None) -> None:
        self.paths = list(paths)
        self.config = str(config or "Example_Rotary")
        self.prims = list(prims) if prims is not None else []

    @classmethod
    def create(
        cls,
        path: str | list[str] | None = None,
        *,
        paths: str | list[str] | None = None,
        config: str = "Example_Rotary",
        tick_rate: float | None = None,
        translations: Any = None,
        positions: Any = None,
        orientations: Any = None,
        attributes: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> RadeonExperimentalLidar:
        del kwargs
        raw = path if path is not None else paths
        if raw is None:
            raise ValueError("Lidar.create() requires `path` or `paths`")
        path_list = [raw] if isinstance(raw, str) else list(raw)
        cfg_name = str(config or "Example_Rotary")
        is_2d = "2d" in cfg_name.lower()
        eff_rate = float(tick_rate) if tick_rate is not None else 10.0
        eff_firing = 3600 if is_2d else 18000
        pos_list = translations if translations is not None else positions
        created_prims: list[Any] = []
        try:
            import omni.usd
            from pxr import Gf, Sdf, UsdGeom

            stage = omni.usd.get_context().get_stage()
            if stage is not None:
                for idx, p in enumerate(path_list):
                    xf = UsdGeom.Xform.Define(stage, p)
                    xf.ClearXformOpOrder()
                    prim = xf.GetPrim()
                    if pos_list is not None:
                        t = pos_list[idx] if (hasattr(pos_list, "__len__") and len(pos_list) > 0 and hasattr(pos_list[0], "__len__")) else pos_list
                        if t is not None and len(t) >= 3:
                            xf.AddTranslateOp().Set(Gf.Vec3d(float(t[0]), float(t[1]), float(t[2])))
                    if orientations is not None:
                        q = orientations[idx] if (hasattr(orientations, "__len__") and len(orientations) > 0 and hasattr(orientations[0], "__len__")) else orientations
                        if q is not None and len(q) >= 4:
                            xf.AddOrientOp().Set(Gf.Quatf(float(q[0]), Gf.Vec3f(float(q[1]), float(q[2]), float(q[3]))))
                    prim.CreateAttribute("omni:sensor:Core:scanRateBaseHz", Sdf.ValueTypeNames.Float).Set(eff_rate)
                    prim.CreateAttribute("omni:sensor:Core:nearRangeM", Sdf.ValueTypeNames.Float).Set(0.2)
                    prim.CreateAttribute("omni:sensor:Core:farRangeM", Sdf.ValueTypeNames.Float).Set(100.0)
                    prim.CreateAttribute("omni:sensor:Core:patternFiringRateHz", Sdf.ValueTypeNames.Int).Set(eff_firing)
                    prim.CreateAttribute("omni:sensor:Core:config", Sdf.ValueTypeNames.String).Set(cfg_name)
                    for k, v in (attributes or {}).items():
                        if isinstance(v, bool):
                            prim.CreateAttribute(k, Sdf.ValueTypeNames.Bool).Set(v)
                        elif isinstance(v, int):
                            prim.CreateAttribute(k, Sdf.ValueTypeNames.Int).Set(v)
                        elif isinstance(v, float):
                            prim.CreateAttribute(k, Sdf.ValueTypeNames.Float).Set(v)
                        else:
                            prim.CreateAttribute(k, Sdf.ValueTypeNames.String).Set(str(v))
                    created_prims.append(prim)
        except Exception:
            pass
        return cls(path_list, config=cfg_name, prims=created_prims)


class _ReplicatorOverlayLoader(importlib.abc.Loader):
    """Wrap the real `omni.replicator.core` loader to overlay Radeon Vulkan SDG endpoints on import."""

    def __init__(self, wrapped: Any) -> None:
        self._wrapped = wrapped

    def create_module(self, spec: Any) -> Any:
        fn = getattr(self._wrapped, "create_module", None)
        return fn(spec) if callable(fn) else None

    def exec_module(self, module: types.ModuleType) -> None:
        self._wrapped.exec_module(module)
        try:
            from isaac_radeon_rtx_sdg import patch_loaded_replicator_module

            patch_loaded_replicator_module(module)
        except Exception:
            pass


class _ExperimentalRtxOverlayLoader(importlib.abc.Loader):
    """Wraps real `isaacsim.sensors.experimental.rtx` to preserve registry/config/util exports."""

    def __init__(self, wrapped: Any) -> None:
        self._wrapped = wrapped

    def create_module(self, spec: Any) -> Any:
        fn = getattr(self._wrapped, "create_module", None)
        return fn(spec) if callable(fn) else None

    def exec_module(self, module: types.ModuleType) -> None:
        self._wrapped.exec_module(module)
        try:
            from isaac_radeon_rtx_sdg import patch_loaded_experimental_rtx_module

            patch_loaded_experimental_rtx_module(module)
        except Exception:
            pass


class _RadeonSensorMetaFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Non-invasive import hook intercepting only NVIDIA-RTX-dependent sensor modules."""

    _PARENT_NAMESPACES = frozenset({"omni", "omni.isaac", "omni.replicator"})

    def __init__(self) -> None:
        self._probing_parent = False

    def _find_other_spec(self, fullname: str, path: Any, target: Any) -> Any:
        self._probing_parent = True
        try:
            for finder in sys.meta_path:
                if finder is self:
                    continue
                fn = getattr(finder, "find_spec", None)
                if callable(fn):
                    spec = fn(fullname, path, target)
                    if spec is not None:
                        return spec
            return None
        finally:
            self._probing_parent = False

    def _other_finder_has(self, fullname: str, path: Any, target: Any) -> bool:
        return self._find_other_spec(fullname, path, target) is not None

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname == "isaacsim.sensors.experimental.rtx":
            if not self._probing_parent:
                other = self._find_other_spec(fullname, path, target)
                if other is not None and getattr(other, "loader", None) is not None:
                    other.loader = _ExperimentalRtxOverlayLoader(other.loader)
                    return other
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        if fullname in _SENSOR_TARGET_MODULES:
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        if fullname in _REPLICATOR_TARGET_MODULES and os.environ.get("ISAAC_RADEON_REPLICATOR_COMPAT", "0") == "1":
            if not self._probing_parent:
                other = self._find_other_spec(fullname, path, target)
                if other is not None and getattr(other, "loader", None) is not None:
                    other.loader = _ReplicatorOverlayLoader(other.loader)
                    return other
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        if not self._probing_parent and fullname in self._PARENT_NAMESPACES:
            if not self._other_finder_has(fullname, path, target):
                return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec: Any) -> types.ModuleType:
        mod = types.ModuleType(spec.name)
        mod.__path__ = []  # type: ignore[attr-defined]
        return mod

    def exec_module(self, module: types.ModuleType) -> None:
        if module.__name__ in ("isaacsim.sensors.camera", "isaacsim.sensors.camera.camera"):
            setattr(module, "Camera", RadeonCamera)
            setattr(module, "RadeonRenderProduct", RadeonRenderProduct)
            setattr(module, "RadeonReplicatorAnnotator", RadeonReplicatorAnnotator)
            setattr(module, "create_radeon_annotator", create_radeon_annotator)
        elif module.__name__ in ("isaacsim.sensors.rtx", "isaacsim.sensors.rtx.lidar_rtx"):
            setattr(module, "LidarRtx", RadeonLidar)
        elif module.__name__ == "isaacsim.sensors.experimental.rtx":
            from isaac_radeon_rtx_sdg import patch_loaded_experimental_rtx_module

            patch_loaded_experimental_rtx_module(module)
        elif module.__name__ == "omni.isaac.sensor":
            setattr(module, "Camera", RadeonCamera)
            setattr(module, "LidarRtx", RadeonLidar)
        elif module.__name__ == "omni.replicator.core":
            from isaac_radeon_rtx_sdg import (
                RadeonBasicWriter,
                RadeonDiskBackend,
                _RadeonReplicatorBackendsNamespace,
                _RadeonReplicatorFunctionalNamespace,
                _RadeonReplicatorWritersNamespace,
            )

            setattr(module, "AnnotatorRegistry", RadeonAnnotatorRegistry)
            setattr(module, "create", _RadeonReplicatorCreateNamespace)
            setattr(module, "functional", _RadeonReplicatorFunctionalNamespace)
            setattr(module, "backends", _RadeonReplicatorBackendsNamespace)
            setattr(module, "writers", _RadeonReplicatorWritersNamespace)
            setattr(module, "orchestrator", _RadeonReplicatorOrchestratorNamespace)
            setattr(module, "DiskBackend", RadeonDiskBackend)
            setattr(module, "BasicWriter", RadeonBasicWriter)
            setattr(module, "RadeonRenderProduct", RadeonRenderProduct)
            setattr(module, "RadeonReplicatorAnnotator", RadeonReplicatorAnnotator)
            setattr(module, "RADEON_REPLICATOR_BACKEND", "HdRadeonPathTracer-Vulkan")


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
    setattr(cam_mod, "RadeonRenderProduct", RadeonRenderProduct)
    setattr(cam_mod, "RadeonReplicatorAnnotator", RadeonReplicatorAnnotator)
    setattr(cam_mod, "create_radeon_annotator", create_radeon_annotator)
    cam_sub = _ensure_pkg("isaacsim.sensors.camera.camera")
    setattr(cam_sub, "Camera", RadeonCamera)
    rtx_mod = _ensure_pkg("isaacsim.sensors.rtx")
    setattr(rtx_mod, "LidarRtx", RadeonLidar)
    rtx_sub = _ensure_pkg("isaacsim.sensors.rtx.lidar_rtx")
    setattr(rtx_sub, "LidarRtx", RadeonLidar)
    from isaac_radeon_rtx_sdg import patch_loaded_experimental_rtx_module

    exp_rtx_mod = _ensure_pkg("isaacsim.sensors.experimental.rtx")
    patch_loaded_experimental_rtx_module(exp_rtx_mod)
    legacy_mod = _ensure_pkg("omni.isaac.sensor")
    setattr(legacy_mod, "Camera", RadeonCamera)
    setattr(legacy_mod, "LidarRtx", RadeonLidar)
