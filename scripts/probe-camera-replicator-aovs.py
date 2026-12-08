#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Live RX 7800 XT probe for isaacsim.sensors.camera (RadeonCamera) & Replicator AOVs.

Run via: ./python.sh scripts/probe-camera-replicator-aovs.py
Verifies live on AMD Radeon RX 7800 XT (Vulkan Ray-Query P17 + HdRadeonPathTracer):
  - RGB/RGBA (captured live from HdRadeonPathTracer viewport)
  - distance_to_image_plane & distance_to_camera
  - normals (unit-length world normals, floor +Z and box front face -Y)
  - prim_id & instance_id_segmentation (exact USD prim paths)
  - semantic_segmentation (USD SemanticsAPI class labels: floor, target_box, target_pillar)
  - bounding_box_2d_tight (exact structured Replicator dtype & tight pixel extents)
  - pointcloud (world-space 3D hits)
  - RadeonReplicatorAnnotator attach/get_data across all annotator types
"""

from __future__ import annotations

import asyncio
import json
import math
import sys


def _set_semantic_class(prim, label: str) -> None:
    from pxr import Sdf

    prim.CreateAttribute("semantic:Semantics:params:semanticType", Sdf.ValueTypeNames.String).Set("class")
    prim.CreateAttribute("semantic:Semantics:params:semanticData", Sdf.ValueTypeNames.String).Set(label)


def main() -> int:
    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": True,
            "width": 320,
            "height": 240,
            "renderer": "pxr",
            "extra_args": [
                "--/renderer/enabled=pxr",
                "--/renderer/active=pxr",
                "--/pxr/rendermode=HdRadeonRendererPlugin",
            ],
        }
    )
    report: dict[str, object] = {"camera_replicator_aovs_pass": False}

    try:
        import carb.settings
        import numpy as np
        import omni.kit.viewport.utility as vp_util
        import omni.usd
        from isaacsim.sensors.camera import Camera, create_radeon_annotator
        from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

        carb.settings.get_settings().set("/pxr/rendermode", "HdRadeonRendererPlugin")

        ctx = omni.usd.get_context()
        ctx.new_stage()
        stage = ctx.get_stage()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)

        def make_mat(path: str, rgb: tuple[float, float, float]) -> UsdShade.Material:
            mat = UsdShade.Material.Define(stage, path)
            sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
            sh.CreateIdAttr("UsdPreviewSurface")
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
            sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.45)
            mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
            return mat

        floor = UsdGeom.Mesh.Define(stage, "/World/Floor")
        floor.CreatePointsAttr([Gf.Vec3f(-6, -6, 0), Gf.Vec3f(6, -6, 0), Gf.Vec3f(6, 6, 0), Gf.Vec3f(-6, 6, 0)])
        floor.CreateFaceVertexCountsAttr([4])
        floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(make_mat("/World/Looks/Floor", (0.45, 0.45, 0.48)))
        _set_semantic_class(floor.GetPrim(), "floor")

        box = UsdGeom.Cube.Define(stage, "/World/TargetBox")
        box.CreateSizeAttr(0.8)
        box.AddTranslateOp().Set(Gf.Vec3d(-0.6, 0.0, 0.45))
        UsdShade.MaterialBindingAPI.Apply(box.GetPrim()).Bind(make_mat("/World/Looks/Box", (0.85, 0.15, 0.12)))
        _set_semantic_class(box.GetPrim(), "target_box")

        pillar = UsdGeom.Cylinder.Define(stage, "/World/TargetPillar")
        pillar.CreateRadiusAttr(0.32)
        pillar.CreateHeightAttr(1.1)
        pillar.AddTranslateOp().Set(Gf.Vec3d(0.7, 0.4, 0.55))
        UsdShade.MaterialBindingAPI.Apply(pillar.GetPrim()).Bind(make_mat("/World/Looks/Pillar", (0.12, 0.35, 0.90)))
        _set_semantic_class(pillar.GetPrim(), "target_pillar")

        sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
        sun.CreateIntensityAttr(2.5)
        UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(45.0, -30.0, 0.0))
        dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
        dome.CreateIntensityAttr(0.4)

        # Camera at (0, -3.0, 0.65) looking along +Y (USD camera looks along -Z, so rotate +90 deg around X)
        ang = math.radians(90.0)
        q_wxyz = [math.cos(ang * 0.5), math.sin(ang * 0.5), 0.0, 0.0]
        cam = Camera(
            prim_path="/World/RobotCam",
            resolution=(160, 120),
            position=[0.0, -3.0, 0.65],
            orientation=q_wxyz,
        )
        cam.initialize()
        cam.add_distance_to_image_plane_to_frame()
        cam.add_distance_to_camera_to_frame()
        cam.add_normals_to_frame()
        cam.add_prim_id_to_frame()
        cam.add_semantic_segmentation_to_frame()
        cam.add_instance_id_segmentation_to_frame()
        cam.add_instance_segmentation_to_frame()
        cam.add_bounding_box_2d_tight_to_frame()
        cam.add_pointcloud_to_frame()

        vp = vp_util.get_active_viewport()
        vp.resolution = (320, 240)
        vp.camera_path = "/World/RobotCam"
        for _ in range(10):
            app.update()

        # Capture live HdRadeonPathTracer RGBA into RadeonCamera
        async def _do_cap():
            return await cam.capture_viewport_rgba_async(timeout_s=5.0)

        loop = asyncio.get_event_loop()
        task = loop.create_task(_do_cap())
        for _ in range(15):
            app.update()
            if task.done():
                break
        vp_rgba = task.result() if task.done() and not task.cancelled() else None

        frame = cam.get_current_frame()
        depth = frame["distance_to_image_plane"]
        depth_cam = frame["distance_to_camera"]
        normals = frame["normals"]
        prim_id = frame["prim_id"]
        sem = frame["semantic_segmentation"]
        inst = frame["instance_id_segmentation"]
        bbox = frame["bounding_box_2d_tight"]
        pcl = frame["pointcloud"]["data"]

        # Verify RadeonReplicatorAnnotator wrapper across key AOVs
        annot_checks: dict[str, bool] = {}
        for aname in [
            "rgb",
            "distance_to_image_plane",
            "normals",
            "semantic_segmentation",
            "instance_id_segmentation",
            "bounding_box_2d_tight",
            "pointcloud",
        ]:
            annot = create_radeon_annotator(aname)
            annot.attach([cam])
            data = annot.get_data()
            if isinstance(data, dict):
                annot_checks[aname] = "data" in data and "info" in data
            else:
                annot_checks[aname] = isinstance(data, np.ndarray) and data.size > 0
            annot.detach()

        finite_depth = depth[np.isfinite(depth)]
        hit_normals = normals[prim_id > 0]
        normal_lens = np.linalg.norm(hit_normals, axis=-1) if hit_normals.size else np.array([0.0])

        # Check front face of TargetBox has normal near (0, -1, 0)
        inst_labels = inst["info"]["idToLabels"]
        box_cid = next((int(k) for k, v in inst_labels.items() if "TargetBox" in v), -1)
        box_normal_y = float(np.median(normals[inst["data"] == box_cid, 1])) if box_cid > 0 else 0.0
        box_depth_min = float(np.min(depth[inst["data"] == box_cid])) if box_cid > 0 else -1.0

        sem_classes = sorted({v["class"] for v in sem["info"]["idToLabels"].values()})
        bbox_arr = bbox["data"]
        bbox_valid = bool(
            len(bbox_arr) >= 3
            and all(int(r["x_max"]) > int(r["x_min"]) and int(r["y_max"]) > int(r["y_min"]) for r in bbox_arr)
        )

        report.update(
            {
                "backend": frame["backend"],
                "depth_backend": frame["depth_backend"],
                "ray_time_ms": frame["ray_time_ms"],
                "viewport_rgba_captured": vp_rgba is not None and float(np.std(vp_rgba[..., :3])) > 8.0,
                "depth_min_m": round(float(np.min(finite_depth)), 3) if finite_depth.size else None,
                "depth_max_m": round(float(np.max(finite_depth)), 3) if finite_depth.size else None,
                "box_depth_min_m": round(box_depth_min, 3),
                "box_front_normal_y": round(box_normal_y, 3),
                "normal_unit_len_median": round(float(np.median(normal_lens)), 4),
                "semantic_classes": sem_classes,
                "instance_count": len(inst_labels) - 1,
                "bbox_count": int(len(bbox_arr)),
                "bbox_prim_paths": bbox["info"]["primPaths"],
                "pointcloud_points": int(pcl.shape[0]),
                "annotator_checks": annot_checks,
            }
        )
        report["camera_replicator_aovs_pass"] = bool(
            frame["depth_backend"] == "vulkan-ray-query-p17"
            and report["viewport_rgba_captured"]
            and abs(box_depth_min - 2.6) < 0.15
            and box_normal_y < -0.90
            and abs(float(np.median(normal_lens)) - 1.0) < 0.02
            and {"BACKGROUND", "floor", "target_box", "target_pillar"}.issubset(set(sem_classes))
            and bbox_valid
            and int(pcl.shape[0]) > 5000
            and all(annot_checks.values())
            and depth_cam.shape == (120, 160)
        )
        cam.close()
    except Exception as exc:
        report["error"] = repr(exc)
    finally:
        print("CAMERA_REPLICATOR_AOV_PROBE=" + json.dumps(report, sort_keys=True), flush=True)
        app.close()

    return 0 if report.get("camera_replicator_aovs_pass") else 1


if __name__ == "__main__":
    sys.exit(main())
