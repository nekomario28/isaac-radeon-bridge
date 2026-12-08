# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Runtime ROS 2 publisher backing routed NVIDIA RTX Camera/LiDAR OmniGraph nodes on AMD Radeon.

Reads standard OmniGraph camera/LiDAR helpers (`ROS2CameraHelper`, `ROS2CameraInfoHelper`,
`ROS2RtxLidarHelper` + their connected `IsaacCreateRenderProduct` nodes) directly from the
live USD stage and publishes the exact ROS 2 topics (`Image` rgb8/32FC1, `CameraInfo`,
`LaserScan`, `PointCloud2`) over a dedicated `rclpy.Context` using the hardware Vulkan
Ray-Query P17 backend (`VulkanSceneBackendP17`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import struct
import sys
from typing import Any

import carb
import numpy as np


@dataclass
class _CameraGroup:
    camera_prim: str
    width: int = 640
    height: int = 480
    rgb_topic: str = ""
    rgb_frame: str = ""
    depth_topic: str = ""
    depth_frame: str = ""
    info_topic: str = ""
    info_frame: str = ""
    pcl_topic: str = ""
    pcl_frame: str = ""
    pcl_skip: int = 0
    last_pub_sim_t: float = -1e9
    frame_idx: int = 0
    pub_rgb: Any = None
    pub_depth: Any = None
    pub_info: Any = None
    pub_pcl: Any = None


@dataclass
class _LidarSpec:
    lidar_prim: str
    topic: str = "/scan"
    frame_id: str = "base_scan"
    mode: str = "laser_scan"  # "laser_scan" | "point_cloud"
    near_m: float = 0.12
    far_m: float = 3.5
    scan_hz: float = 5.0
    num_beams: int = 360
    last_pub_sim_t: float = -1e9
    pub: Any = None


def _ensure_repo_paths() -> Path | None:
    repo_root = os.environ.get("ISAAC_RADEON_BRIDGE_ROOT", "").strip()
    candidates = []
    if repo_root:
        candidates.append(Path(repo_root))
    candidates.append(Path(__file__).resolve().parents[3])
    for root in candidates:
        if (root / "experiments" / "sensory_lite").is_dir():
            for p in (root, root / "experiments"):
                if str(p) not in sys.path:
                    sys.path.insert(0, str(p))
            return root
    return None


def _attr_val(prim: Any, name: str, default: Any = None) -> Any:
    try:
        if prim.HasAttribute(name):
            v = prim.GetAttribute(name).Get()
            if v is not None:
                return v
    except Exception:
        pass
    return default


def _rel_first_target(prim: Any, name: str) -> str:
    try:
        if prim.HasRelationship(name):
            targets = prim.GetRelationship(name).GetTargets()
            if targets:
                return str(targets[0])
    except Exception:
        pass
    return ""


def _resolve_render_product_node(stage: Any, helper_prim: Any) -> Any | None:
    try:
        if helper_prim.HasAttribute("inputs:renderProductPath"):
            conns = helper_prim.GetAttribute("inputs:renderProductPath").GetConnections()
            if conns:
                rp_prim = stage.GetPrimAtPath(conns[0].GetPrimPath())
                if rp_prim and rp_prim.IsValid():
                    return rp_prim
    except Exception:
        pass
    # Fallback: sibling IsaacCreateRenderProduct inside the same ActionGraph parent.
    parent = helper_prim.GetParent()
    if parent and parent.IsValid():
        for child in parent.GetAllChildren():
            nt = str(_attr_val(child, "node:type", "") or "")
            if "IsaacCreateRenderProduct" in nt:
                return child
    return None


def _normalize_topic(topic: str, fallback: str) -> str:
    t = str(topic or "").strip()
    if not t:
        return fallback
    return t if t.startswith("/") else f"/{t}"


def discover_og_sensor_specs(stage: Any) -> tuple[list[_CameraGroup], list[_LidarSpec], list[str]]:
    """Scan a USD stage for RTX camera/LiDAR OmniGraph helpers and their RenderProduct specs."""
    cam_groups: dict[tuple[str, int, int], _CameraGroup] = {}
    lidars: list[_LidarSpec] = []
    rtx_node_paths: list[str] = []

    if stage is None:
        return [], [], []

    # Traverse ALL prims (including inactive ones in case session-layer autoroute ran on OPENED).
    from pxr import Usd

    for prim in stage.TraverseAll():
        if not prim.IsValid():
            continue
        nt = str(_attr_val(prim, "node:type", "") or "")
        if not nt:
            continue
        path = str(prim.GetPath())

        if "IsaacCreateRenderProduct" in nt:
            rtx_node_paths.append(path)
            continue

        if "ROS2CameraHelper" in nt or "ROS2CameraInfoHelper" in nt:
            rtx_node_paths.append(path)
            rp = _resolve_render_product_node(stage, prim)
            if rp is None:
                continue
            cam_prim = _rel_first_target(rp, "inputs:cameraPrim") or str(_attr_val(rp, "inputs:cameraPrim", "") or "")
            if not cam_prim:
                continue
            w = int(_attr_val(rp, "inputs:width", 640) or 640)
            h = int(_attr_val(rp, "inputs:height", 480) or 480)
            key = (cam_prim, w, h)
            grp = cam_groups.setdefault(key, _CameraGroup(camera_prim=cam_prim, width=w, height=h))

            frame_id = str(_attr_val(prim, "inputs:frameId", "") or "camera_color_optical_frame").strip()
            raw_topic = str(_attr_val(prim, "inputs:topicName", "") or "").strip()
            if "ROS2CameraInfoHelper" in nt:
                grp.info_topic = _normalize_topic(raw_topic, "/camera_info")
                grp.info_frame = frame_id
            else:
                htype = str(_attr_val(prim, "inputs:type", "rgb") or "rgb").strip().lower()
                if htype == "depth":
                    grp.depth_topic = _normalize_topic(raw_topic, "/depth")
                    grp.depth_frame = frame_id
                elif htype == "depth_pcl":
                    grp.pcl_topic = _normalize_topic(raw_topic, "/depth/points")
                    grp.pcl_frame = frame_id
                    grp.pcl_skip = int(_attr_val(prim, "inputs:frameSkipCount", 0) or 0)
                elif htype == "camera_info":
                    grp.info_topic = _normalize_topic(raw_topic, "/camera_info")
                    grp.info_frame = frame_id
                else:
                    grp.rgb_topic = _normalize_topic(raw_topic, "/rgb")
                    grp.rgb_frame = frame_id
            continue

        if "ROS2RtxLidarHelper" in nt:
            rtx_node_paths.append(path)
            rp = _resolve_render_product_node(stage, prim)
            lidar_prim = ""
            if rp is not None:
                lidar_prim = _rel_first_target(rp, "inputs:cameraPrim") or str(
                    _attr_val(rp, "inputs:cameraPrim", "") or ""
                )
            if not lidar_prim:
                continue
            topic = _normalize_topic(str(_attr_val(prim, "inputs:topicName", "") or ""), "/scan")
            frame_id = str(_attr_val(prim, "inputs:frameId", "") or "base_scan").strip()
            htype = str(_attr_val(prim, "inputs:type", "laser_scan") or "laser_scan").strip().lower()
            mode = "point_cloud" if "point" in htype else "laser_scan"

            near_m, far_m, scan_hz, num_beams = 0.12, 3.5, 5.0, 360
            lp = stage.GetPrimAtPath(lidar_prim)
            if lp and lp.IsValid():
                near_m = float(_attr_val(lp, "omni:sensor:Core:nearRangeM", near_m) or near_m)
                far_m = float(_attr_val(lp, "omni:sensor:Core:farRangeM", far_m) or far_m)
                scan_hz = float(_attr_val(lp, "omni:sensor:Core:scanRateBaseHz", scan_hz) or scan_hz)
                firing_hz = float(_attr_val(lp, "omni:sensor:Core:patternFiringRateHz", 0.0) or 0.0)
                if firing_hz > 0.0 and scan_hz > 0.0:
                    num_beams = max(36, int(round(firing_hz / scan_hz)))
            lidars.append(
                _LidarSpec(
                    lidar_prim=lidar_prim,
                    topic=topic,
                    frame_id=frame_id,
                    mode=mode,
                    near_m=near_m,
                    far_m=far_m,
                    scan_hz=scan_hz,
                    num_beams=num_beams,
                )
            )

    return list(cam_groups.values()), lidars, sorted(set(rtx_node_paths))


def _extract_prim_rgb(stage: Any, prim_path: str) -> tuple[int, int, int]:
    """Read displayColor or bound UsdPreviewSurface diffuseColor for shading RGB hits."""
    try:
        from pxr import UsdShade

        prim = stage.GetPrimAtPath(prim_path)
        if not prim or not prim.IsValid():
            return (175, 180, 190)
        if prim.HasAttribute("primvars:displayColor"):
            cols = prim.GetAttribute("primvars:displayColor").Get()
            if cols and len(cols) > 0:
                c = cols[0]
                return (
                    int(max(0, min(255, round(float(c[0]) * 255)))),
                    int(max(0, min(255, round(float(c[1]) * 255)))),
                    int(max(0, min(255, round(float(c[2]) * 255)))),
                )
        binding = UsdShade.MaterialBindingAPI(prim)
        mat, _ = binding.ComputeBoundMaterial()
        if mat and mat.GetPrim().IsValid():
            for child in mat.GetPrim().GetAllChildren():
                for attr_name in ("inputs:diffuseColor", "inputs:diffuse_color_constant", "inputs:base_color"):
                    if child.HasAttribute(attr_name):
                        c = child.GetAttribute(attr_name).Get()
                        if c is not None and len(c) >= 3:
                            return (
                                int(max(0, min(255, round(float(c[0]) * 255)))),
                                int(max(0, min(255, round(float(c[1]) * 255)))),
                                int(max(0, min(255, round(float(c[2]) * 255)))),
                            )
    except Exception:
        pass
    # Deterministic pastel fallback per prim name so distinct objects remain distinguishable.
    h = abs(hash(prim_path))
    return (110 + (h % 120), 110 + ((h >> 8) % 120), 110 + ((h >> 16) % 120))


class RadeonOgSensorRouter:
    """Publishes ROS 2 sensor topics for routed OmniGraph Camera/LiDAR nodes on AMD Radeon."""

    def __init__(self) -> None:
        self._active = False
        self._cameras: list[_CameraGroup] = []
        self._lidars: list[_LidarSpec] = []
        self._rcl_ctx: Any = None
        self._node: Any = None
        self._p17: Any = None
        self._color_lut: np.ndarray | None = None
        self._last_sync_sim_t: float = -1e9
        self._stage_ref: Any = None
        self._ray_cache: dict[tuple[str, int, int], tuple[np.ndarray, np.ndarray, float, float, float, float]] = {}

    def start_for_stage(self, stage: Any) -> bool:
        self.stop()
        if stage is None:
            return False
        cameras, lidars, rtx_nodes = discover_og_sensor_specs(stage)
        if not cameras and not lidars:
            return False

        # Deactivate RTX OmniGraph nodes in Session Layer so they don't error during playback.
        try:
            from pxr import Usd

            sess = stage.GetSessionLayer()
            with Usd.EditContext(stage, sess):
                for p in rtx_nodes:
                    prim = stage.GetPrimAtPath(p)
                    if prim and prim.IsValid() and prim.IsActive():
                        prim.SetActive(False)
        except Exception:
            pass

        # Create an isolated rclpy Context so user scripts calling rclpy.init()/shutdown() never collide.
        try:
            import rclpy
            import rclpy.context
            from sensor_msgs.msg import CameraInfo, Image, LaserScan, PointCloud2

            self._rcl_ctx = rclpy.context.Context()
            self._rcl_ctx.init(args=[])
            self._node = rclpy.create_node("isaac_radeon_og_sensor_router", context=self._rcl_ctx)
        except Exception as exc:
            carb.log_warn(f"[isaac.radeon.stage.autoroute] rclpy unavailable for sensor routing: {exc}")
            self.stop()
            return False

        for cam in cameras:
            if cam.rgb_topic:
                cam.pub_rgb = self._node.create_publisher(Image, cam.rgb_topic, 10)
            if cam.depth_topic:
                cam.pub_depth = self._node.create_publisher(Image, cam.depth_topic, 10)
            if cam.info_topic:
                cam.pub_info = self._node.create_publisher(CameraInfo, cam.info_topic, 10)
            if cam.pcl_topic:
                cam.pub_pcl = self._node.create_publisher(PointCloud2, cam.pcl_topic, 10)

        for lid in lidars:
            msg_cls = PointCloud2 if lid.mode == "point_cloud" else LaserScan
            lid.pub = self._node.create_publisher(msg_cls, lid.topic, 10)

        # Initialize hardware Vulkan Ray-Query P17 scene cache on this USD stage.
        _ensure_repo_paths()
        try:
            from sensory_lite.vulkan_scene_cache_p17 import VulkanSceneBackendP17

            self._p17 = VulkanSceneBackendP17(stage)
            self._p17.sync()
            self._rebuild_color_lut(stage)
        except Exception as exc:
            carb.log_warn(f"[isaac.radeon.stage.autoroute] Vulkan P17 init failed: {exc}")
            self.stop()
            return False

        self._cameras = cameras
        self._lidars = lidars
        self._stage_ref = stage
        self._last_sync_sim_t = -1e9
        self._ray_cache.clear()
        self._active = True
        carb.log_info(
            f"[isaac.radeon.stage.autoroute] active Vulkan Ray-Query ROS 2 router: "
            f"{len(cameras)} camera(s), {len(lidars)} lidar(s)"
        )
        return True

    def stop(self) -> None:
        self._active = False
        self._cameras = []
        self._lidars = []
        self._ray_cache.clear()
        self._stage_ref = None
        self._color_lut = None
        if self._p17 is not None:
            try:
                self._p17.close()
            except Exception:
                pass
            self._p17 = None
        if self._node is not None:
            try:
                self._node.destroy_node()
            except Exception:
                pass
            self._node = None
        if self._rcl_ctx is not None:
            try:
                self._rcl_ctx.try_shutdown()
            except Exception:
                pass
            self._rcl_ctx = None

    def _rebuild_color_lut(self, stage: Any) -> None:
        if self._p17 is None:
            return
        max_id = 0
        id_map = getattr(self._p17, "_id_to_meta", {})
        if id_map:
            max_id = max(int(k) for k in id_map.keys())
        lut = np.full((max_id + 2, 3), 180, dtype=np.uint8)
        for pid, meta in id_map.items():
            ppath = str(meta.get("prim_path", "")) if isinstance(meta, dict) else str(meta)
            lut[int(pid)] = _extract_prim_rgb(stage, ppath)
        self._color_lut = lut

    def _camera_rays_and_intrinsics(
        self, stage: Any, cam: _CameraGroup, render_w: int, render_h: int
    ) -> tuple[np.ndarray, np.ndarray, float, float, float, float]:
        key = (cam.camera_prim, render_w, render_h)
        if key in self._ray_cache:
            return self._ray_cache[key]

        focal = 15.1
        h_ap = 20.955
        v_ap = h_ap * (cam.height / max(1, cam.width))
        prim = stage.GetPrimAtPath(cam.camera_prim)
        if prim and prim.IsValid():
            focal = float(_attr_val(prim, "focalLength", focal) or focal)
            h_ap = float(_attr_val(prim, "horizontalAperture", h_ap) or h_ap)
            v_ap = float(_attr_val(prim, "verticalAperture", v_ap) or (h_ap * cam.height / max(1, cam.width)))

        fx = cam.width * focal / max(1e-6, h_ap)
        fy = cam.height * focal / max(1e-6, v_ap)
        cx = cam.width * 0.5
        cy = cam.height * 0.5

        r_fx = render_w * focal / max(1e-6, h_ap)
        r_fy = render_h * focal / max(1e-6, v_ap)
        r_cx = render_w * 0.5
        r_cy = render_h * 0.5

        xs = (np.arange(render_w, dtype=np.float32) + 0.5 - r_cx) / r_fx
        ys = -(np.arange(render_h, dtype=np.float32) + 0.5 - r_cy) / r_fy
        gx, gy = np.meshgrid(xs, ys)
        dirs_cam = np.stack([gx, gy, -np.ones_like(gx)], axis=-1).reshape(-1, 3)
        norms = np.linalg.norm(dirs_cam, axis=1, keepdims=True)
        dirs_cam = (dirs_cam / np.maximum(norms, np.float32(1e-8))).astype(np.float32)
        z_scale = np.abs(dirs_cam[:, 2]).astype(np.float32)

        val = (dirs_cam, z_scale, fx, fy, cx, cy)
        self._ray_cache[key] = val
        return val

    def step(self, stage: Any, sim_time_s: float) -> None:
        if not self._active or stage is None or self._p17 is None or self._node is None:
            return

        from builtin_interfaces.msg import Time
        from pxr import UsdGeom

        # Sync moving transforms periodically (at ~15 Hz sim time) so TLAS tracks robot/objects.
        if sim_time_s - self._last_sync_sim_t >= (1.0 / 15.0) or sim_time_s < self._last_sync_sim_t:
            self._p17.sync()
            self._last_sync_sim_t = sim_time_s

        sec = int(math.floor(max(0.0, sim_time_s)))
        nanosec = int(round((max(0.0, sim_time_s) - sec) * 1e9))
        if nanosec >= 1_000_000_000:
            sec += 1
            nanosec -= 1_000_000_000
        stamp = Time(sec=sec, nanosec=nanosec)

        xf_cache = UsdGeom.XformCache()

        for cam in self._cameras:
            # Publish cameras at ~20 Hz sim time (every ~50 ms sim time) for crisp rate >10 Hz & fast FPS.
            if cam.last_pub_sim_t >= 0 and (sim_time_s - cam.last_pub_sim_t) < (1.0 / 20.0 - 1e-4):
                continue
            cam.last_pub_sim_t = sim_time_s
            self._publish_camera(stage, xf_cache, cam, stamp)

        for lid in self._lidars:
            period = 1.0 / max(0.5, lid.scan_hz)
            if lid.last_pub_sim_t >= 0 and (sim_time_s - lid.last_pub_sim_t) < (period - 1e-4):
                continue
            lid.last_pub_sim_t = sim_time_s
            self._publish_lidar(stage, xf_cache, lid, stamp)

    def _publish_camera(self, stage: Any, xf_cache: Any, cam: _CameraGroup, stamp: Any) -> None:
        from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField

        prim = stage.GetPrimAtPath(cam.camera_prim)
        if not prim or not prim.IsValid():
            return

        mat = xf_cache.GetLocalToWorldTransform(prim)
        t = mat.ExtractTranslation()
        origin = np.array([float(t[0]), float(t[1]), float(t[2])], dtype=np.float32)
        # USD Gf.Matrix4d is row-vector: local_dir * mat_3x3 -> world_dir.
        rot_row = np.array(
            [
                [float(mat[0][0]), float(mat[0][1]), float(mat[0][2])],
                [float(mat[1][0]), float(mat[1][1]), float(mat[1][2])],
                [float(mat[2][0]), float(mat[2][1]), float(mat[2][2])],
            ],
            dtype=np.float32,
        )
        # Normalize rows in case of prim scale.
        row_norms = np.linalg.norm(rot_row, axis=1, keepdims=True)
        rot_row = rot_row / np.maximum(row_norms, np.float32(1e-8))

        # Cast at half-res (320x240) when full res > 320x240 and upsample 2x for ~1.5 ms GPU raycast.
        ds = 2 if (cam.width >= 640 and cam.height >= 480 and cam.width % 2 == 0 and cam.height % 2 == 0) else 1
        rw, rh = cam.width // ds, cam.height // ds
        dirs_cam, z_scale, fx, fy, cx, cy = self._camera_rays_and_intrinsics(stage, cam, rw, rh)
        dirs_world = dirs_cam @ rot_row
        origins = np.broadcast_to(origin, dirs_world.shape)

        raw_dists, raw_hits, raw_ids = self._p17.cast_batch_numpy(
            origins, dirs_world, max_distance=20.0, tmin=0.05, sync_scene=False
        )
        hit_mask = raw_hits != 0
        depth_r = np.where(hit_mask, raw_dists * z_scale, np.float32(np.nan)).reshape(rh, rw)

        if ds == 2:
            depth = np.repeat(np.repeat(depth_r, 2, axis=0), 2, axis=1).astype(np.float32, copy=False)
        else:
            depth = depth_r.astype(np.float32, copy=False)

        if cam.pub_info is not None:
            info = CameraInfo()
            info.header.stamp = stamp
            info.header.frame_id = cam.info_frame or cam.rgb_frame
            info.width = cam.width
            info.height = cam.height
            info.distortion_model = "plumb_bob"
            info.d = [0.0, 0.0, 0.0, 0.0, 0.0]
            info.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
            info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
            info.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
            cam.pub_info.publish(info)

        if cam.pub_depth is not None:
            dmsg = Image()
            dmsg.header.stamp = stamp
            dmsg.header.frame_id = cam.depth_frame or cam.rgb_frame
            dmsg.height = cam.height
            dmsg.width = cam.width
            dmsg.encoding = "32FC1"
            dmsg.is_bigendian = 0
            dmsg.step = cam.width * 4
            dmsg.data = depth.tobytes()
            cam.pub_depth.publish(dmsg)

        if cam.pub_rgb is not None:
            lut = self._color_lut
            if lut is not None and lut.shape[0] > 0:
                safe_ids = np.minimum(raw_ids, np.uint32(lut.shape[0] - 1))
                base_col = lut[safe_ids].astype(np.float32)
            else:
                base_col = np.full((rw * rh, 3), 185.0, dtype=np.float32)
            shade = np.clip(1.05 - np.where(hit_mask, raw_dists, 20.0) / 10.0, 0.28, 1.0)[:, None]
            rgb_r = np.where(hit_mask[:, None], np.clip(base_col * shade, 0, 255), np.array([32, 38, 48])).astype(
                np.uint8
            ).reshape(rh, rw, 3)
            if ds == 2:
                rgb = np.repeat(np.repeat(rgb_r, 2, axis=0), 2, axis=1)
            else:
                rgb = rgb_r
            rmsg = Image()
            rmsg.header.stamp = stamp
            rmsg.header.frame_id = cam.rgb_frame
            rmsg.height = cam.height
            rmsg.width = cam.width
            rmsg.encoding = "rgb8"
            rmsg.is_bigendian = 0
            rmsg.step = cam.width * 3
            rmsg.data = np.ascontiguousarray(rgb).tobytes()
            cam.pub_rgb.publish(rmsg)

        if cam.pub_pcl is not None:
            cam.frame_idx += 1
            if cam.pcl_skip <= 0 or (cam.frame_idx % (cam.pcl_skip + 1)) == 0:
                valid = hit_mask & np.isfinite(raw_dists) & (raw_dists > 0.05) & (raw_dists < 8.0)
                if np.any(valid):
                    # ROS optical frame: +X right, +Y down, +Z forward (USD cam is +X right, +Y up, -Z forward).
                    pts_usd = dirs_cam[valid] * raw_dists[valid, None]
                    pts_opt = np.stack([pts_usd[:, 0], -pts_usd[:, 1], -pts_usd[:, 2]], axis=-1).astype(np.float32)
                    pmsg = PointCloud2()
                    pmsg.header.stamp = stamp
                    pmsg.header.frame_id = cam.pcl_frame or cam.rgb_frame
                    pmsg.height = 1
                    pmsg.width = int(pts_opt.shape[0])
                    pmsg.is_dense = True
                    pmsg.is_bigendian = False
                    pmsg.fields = [
                        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
                        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
                        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
                    ]
                    pmsg.point_step = 12
                    pmsg.row_step = 12 * pmsg.width
                    pmsg.data = np.ascontiguousarray(pts_opt).tobytes()
                    cam.pub_pcl.publish(pmsg)

    def _publish_lidar(self, stage: Any, xf_cache: Any, lid: _LidarSpec, stamp: Any) -> None:
        from sensor_msgs.msg import LaserScan

        prim = stage.GetPrimAtPath(lid.lidar_prim)
        if not prim or not prim.IsValid() or lid.pub is None:
            return

        mat = xf_cache.GetLocalToWorldTransform(prim)
        t = mat.ExtractTranslation()
        origin = np.array([float(t[0]), float(t[1]), float(t[2])], dtype=np.float32)
        rot_row = np.array(
            [
                [float(mat[0][0]), float(mat[0][1]), float(mat[0][2])],
                [float(mat[1][0]), float(mat[1][1]), float(mat[1][2])],
                [float(mat[2][0]), float(mat[2][1]), float(mat[2][2])],
            ],
            dtype=np.float32,
        )
        row_norms = np.linalg.norm(rot_row, axis=1, keepdims=True)
        rot_row = rot_row / np.maximum(row_norms, np.float32(1e-8))

        n = lid.num_beams
        angle_min = -math.pi
        angle_inc = (2.0 * math.pi) / n
        angles = angle_min + np.arange(n, dtype=np.float32) * angle_inc
        dirs_local = np.stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)], axis=-1)
        dirs_world = dirs_local @ rot_row
        origins = np.broadcast_to(origin, dirs_world.shape)

        raw_dists, raw_hits, _ = self._p17.cast_batch_numpy(
            origins, dirs_world, max_distance=lid.far_m, tmin=lid.near_m, sync_scene=False
        )
        valid = (raw_hits != 0) & (raw_dists >= lid.near_m) & (raw_dists <= lid.far_m)
        ranges = np.where(valid, raw_dists, np.float32(np.inf))

        if lid.mode == "laser_scan":
            msg = LaserScan()
            msg.header.stamp = stamp
            msg.header.frame_id = lid.frame_id
            msg.angle_min = float(angle_min)
            msg.angle_max = float(angle_min + (n - 1) * angle_inc)
            msg.angle_increment = float(angle_inc)
            msg.time_increment = 0.0
            msg.scan_time = float(1.0 / max(0.5, lid.scan_hz))
            msg.range_min = float(lid.near_m)
            msg.range_max = float(lid.far_m)
            msg.ranges = [float(x) for x in ranges]
            lid.pub.publish(msg)
