#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Live RX 7800 XT verification of GPU-accelerated drop-in Camera & LidarRtx adapters.

Run with:
  ISAAC_RADEON_SENSOR_COMPAT=1 ./python.sh scripts/probe-gpu-sensor-adapters.py
"""

from __future__ import annotations

import json
import math
import numpy as np

from isaacsim import SimulationApp


def main() -> int:
    app = SimulationApp({"headless": True})
    try:
        import omni.usd
        from pxr import Gf, UsdGeom

        # Official unmodified import paths intercepted by sitecustomize when
        # ISAAC_RADEON_SENSOR_COMPAT=1 — without breaking real physics sensors.
        from isaacsim.sensors.camera import Camera
        from isaacsim.sensors.rtx import LidarRtx

        ctx = omni.usd.get_context()
        ctx.new_stage()
        stage = ctx.get_stage()
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

        # Ground slab at z = -0.5 (top surface at z = 0.0)
        ground = UsdGeom.Cube.Define(stage, "/World/Ground")
        ground.CreateSizeAttr(1.0)
        xf_g = UsdGeom.Xformable(ground.GetPrim())
        xf_g.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -0.5))
        xf_g.AddScaleOp().Set(Gf.Vec3f(20.0, 20.0, 1.0))

        # Side obstacle for 3D rotary LiDAR (+X): center (4.0, 0, 1.0), size 1.0 -> face at x = 3.5 m
        pillar = UsdGeom.Cube.Define(stage, "/World/LidarPillar")
        pillar.CreateSizeAttr(1.0)
        xf_p = UsdGeom.Xformable(pillar.GetPrim())
        xf_p.AddTranslateOp().Set(Gf.Vec3d(4.0, 0.0, 1.0))
        xf_p.AddScaleOp().Set(Gf.Vec3f(1.0, 2.0, 3.0))

        for _ in range(3):
            app.update()

        # Camera at z = 2.5 m looking down -Z toward ground top surface (z = 0.0 -> depth = 2.500 m)
        cam = Camera(
            prim_path="/World/RadeonCam",
            resolution=(64, 48),
            position=[0.0, 0.0, 2.5],
            orientation=[1.0, 0.0, 0.0, 0.0],
        )
        cam.initialize()
        cam.add_distance_to_image_plane_to_frame()
        # Warmup + measured frame
        _ = cam.get_current_frame()
        cam_frame = cam.get_current_frame()

        depth = cam_frame["distance_to_image_plane"]
        finite_depth = depth[np.isfinite(depth)]
        center_depth = float(depth[24, 32])

        lidar = LidarRtx(
            prim_path="/World/RadeonLidar",
            position=[0.0, 0.0, 0.5],
            horizontal_samples=360,
            vertical_channels=16,
            min_elevation_deg=-15.0,
            max_elevation_deg=15.0,
            min_range=0.2,
            max_range=25.0,
        )
        lidar.initialize()
        _ = lidar.get_current_frame()
        lidar_frame = lidar.get_current_frame()

        pts = lidar_frame["data"]
        # Check points hitting the +X pillar face near x = 3.5 m
        pillar_hits = pts[(pts[:, 0] > 3.2) & (pts[:, 0] < 3.8) & (np.abs(pts[:, 1]) < 1.1)]
        pillar_mean_x = float(np.mean(pillar_hits[:, 0])) if pillar_hits.shape[0] > 0 else float("nan")

        cam.close()
        lidar.close()

        result = {
            "camera_class": type(cam).__name__,
            "camera_backend": cam_frame["backend"],
            "camera_depth_backend": cam_frame["depth_backend"],
            "camera_ray_time_ms": cam_frame["ray_time_ms"],
            "camera_finite_pixels": int(finite_depth.size),
            "camera_center_depth_m": round(center_depth, 4),
            "camera_depth_ok": bool(math.isfinite(center_depth) and abs(center_depth - 2.5) < 0.05),
            "lidar_class": type(lidar).__name__,
            "lidar_backend": lidar_frame["backend"],
            "lidar_ray_time_ms": lidar_frame["ray_time_ms"],
            "lidar_num_points": int(lidar_frame["num_points"]),
            "lidar_pillar_hits": int(pillar_hits.shape[0]),
            "lidar_pillar_mean_x_m": round(pillar_mean_x, 4) if math.isfinite(pillar_mean_x) else None,
            "lidar_geometry_ok": bool(
                pillar_hits.shape[0] >= 20 and math.isfinite(pillar_mean_x) and abs(pillar_mean_x - 3.5) < 0.05
            ),
            "gpu_vulkan_rayquery_used": bool(
                cam_frame["depth_backend"] == "vulkan-ray-query-p17"
                and lidar_frame["backend"] == "vulkan-ray-query-p17-gpu-lidar"
            ),
        }
        result["all_pass"] = bool(
            result["camera_depth_ok"]
            and result["lidar_geometry_ok"]
            and result["gpu_vulkan_rayquery_used"]
        )
        print("RADEON_GPU_SENSOR_ADAPTERS=" + json.dumps(result, sort_keys=True), flush=True)
        return 0 if result["all_pass"] else 1
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
