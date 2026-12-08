#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Kit startup hook invoked by `./isaac-sim.sh --open <scene.usd>` or `--urdf <robot.urdf>`.

Runs inside Kit's async loop:
  - `--open`: opens the target USD, auto-routes any NVIDIA RTX-only OmniGraph sensor
    nodes to `isaac.radeon.ros2.cpu` (Vulkan Ray-Query + Hydra Storm), optionally
    enables UsdLux.ShadowAPI, and prints `ISAAC_RADEON_SEAMLESS_OPEN={...}`.
  - `--urdf`: creates a studio stage with ground plane + dynamic-shadow directional
    light, imports the URDF via official `isaacsim.asset.importer.urdf`, optionally
    starts `isaac.radeon.ros2.cpu`, and prints `ISAAC_RADEON_SEAMLESS_URDF={...}`.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile

REPO = Path(__file__).resolve().parents[1]
COMPAT_PY = REPO / "compat" / "python"
if str(COMPAT_PY) not in sys.path:
    sys.path.insert(0, str(COMPAT_PY))


async def _run_seamless() -> None:
    import carb
    import omni.kit.app
    import omni.usd
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics

    from usd_rtx_router import route_stage_in_place

    app = omni.kit.app.get_app()
    for _ in range(3):
        await app.next_update_async()

    open_usd = os.environ.get("ISAAC_RADEON_OPEN_USD", "").strip()
    import_urdf = os.environ.get("ISAAC_RADEON_IMPORT_URDF", "").strip()
    auto_ros2 = os.environ.get("ISAAC_RADEON_SEAMLESS_ROS2", "0") == "1"
    auto_shadows = os.environ.get("ISAAC_RADEON_SEAMLESS_SHADOWS", "1") != "0"

    ctx = omni.usd.get_context()
    ext_mgr = app.get_extension_manager()

    if open_usd:
        usd_path = str(Path(open_usd).resolve())
        opened, err = await ctx.open_stage_async(usd_path)
        if not opened:
            carb.log_error(f"Seamless open failed for {usd_path}: {err}")
            print("ISAAC_RADEON_SEAMLESS_OPEN=" + json.dumps({"ok": False, "path": usd_path, "error": str(err)}), flush=True)
            return

        for _ in range(3):
            await app.next_update_async()

        stage = ctx.get_stage()
        routed = route_stage_in_place(
            stage,
            disable_rtx_nodes=True,
            enable_shadows=auto_shadows,
            source_path=usd_path,
        )
        cfg_file = Path(tempfile.gettempdir()) / f"isaac-radeon-bridge-{os.getpid()}.yaml"
        cfg_file.write_text(routed["bridge_config_yaml"], encoding="utf-8")

        ros2_bridge_enabled = False
        if auto_ros2 or routed["disabled_rtx_nodes"]:
            os.environ["ISAAC_RADEON_ROS2_CONFIG"] = str(cfg_file)
            if not ext_mgr.is_extension_enabled("isaac.radeon.ros2.cpu"):
                ext_mgr.set_extension_enabled_immediate("isaac.radeon.ros2.cpu", True)
            ros2_bridge_enabled = bool(ext_mgr.is_extension_enabled("isaac.radeon.ros2.cpu"))

        summary = {
            "ok": True,
            "path": usd_path,
            "total_prims": routed["report"]["total_prims"],
            "native_ros2_node_count": len(routed["report"]["native_ros2_nodes"]),
            "disabled_rtx_nodes": routed["disabled_rtx_nodes"],
            "shadow_enabled_lights": routed["shadow_enabled_lights"],
            "recommended_topics": routed["report"]["recommended_topics"],
            "bridge_config_path": str(cfg_file),
            "ros2_bridge_enabled": ros2_bridge_enabled,
        }
        print("ISAAC_RADEON_SEAMLESS_OPEN=" + json.dumps(summary, sort_keys=True), flush=True)
        if os.environ.get("ISAAC_RADEON_SEAMLESS_QUIT", "0") == "1":
            if hasattr(app, "post_uncancellable_quit"):
                app.post_uncancellable_quit(0)
            else:
                app.post_quit(0)
        return

    if import_urdf:
        urdf_path = str(Path(import_urdf).resolve())
        created, err = await ctx.new_stage_async()
        if not created:
            print("ISAAC_RADEON_SEAMLESS_URDF=" + json.dumps({"ok": False, "path": urdf_path, "error": str(err)}), flush=True)
            return

        stage = ctx.get_stage()
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

        # Physics scene + ground plane + studio lighting with dynamic shadows.
        scene = UsdPhysics.Scene.Define(stage, Sdf.Path("/World/PhysicsScene"))
        scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
        scene.CreateGravityMagnitudeAttr().Set(9.81)

        ground = UsdGeom.Cube.Define(stage, "/World/GroundPlane")
        ground.CreateSizeAttr(1.0)
        gxf = UsdGeom.Xformable(ground.GetPrim())
        gxf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -0.5))
        gxf.AddScaleOp().Set(Gf.Vec3f(40.0, 40.0, 1.0))
        UsdPhysics.CollisionAPI.Apply(ground.GetPrim())

        sun = UsdLux.DistantLight.Define(stage, "/World/SunLight")
        sun.CreateIntensityAttr(2500.0)
        sun_xf = UsdGeom.Xformable(sun.GetPrim())
        sun_xf.AddRotateXYZOp().Set(Gf.Vec3f(45.0, -30.0, 0.0))
        if auto_shadows:
            UsdLux.ShadowAPI.Apply(sun.GetPrim()).CreateShadowEnableAttr(True)

        dome = UsdLux.DomeLight.Define(stage, "/World/SkyDome")
        dome.CreateIntensityAttr(400.0)

        from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig

        stem = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in Path(urdf_path).stem) or "Robot"
        if stem[0].isdigit():
            stem = f"Robot_{stem}"
        usd_out_dir = Path(tempfile.gettempdir()) / f"isaac-radeon-urdf-{stem}-{os.getpid()}"
        importer = URDFImporter(
            URDFImporterConfig(
                urdf_path=urdf_path,
                usd_path=str(usd_out_dir),
                collision_from_visuals=False,
                merge_mesh=False,
            )
        )
        imported_usd = Path(importer.import_urdf())
        robot_prim_path = f"/World/{stem}"
        robot_prim_obj = stage.DefinePrim(robot_prim_path, "Xform")
        robot_prim_obj.GetReferences().AddReference(str(imported_usd))
        ok = imported_usd.is_file()
        robot_prim = robot_prim_path if ok else ""
        for _ in range(3):
            await app.next_update_async()

        ros2_bridge_enabled = False
        if auto_ros2:
            if not ext_mgr.is_extension_enabled("isaac.radeon.ros2.cpu"):
                ext_mgr.set_extension_enabled_immediate("isaac.radeon.ros2.cpu", True)
            ros2_bridge_enabled = bool(ext_mgr.is_extension_enabled("isaac.radeon.ros2.cpu"))

        summary = {
            "ok": bool(ok and robot_prim),
            "urdf_path": urdf_path,
            "imported_usd": str(imported_usd),
            "robot_prim": str(robot_prim or ""),
            "ros2_bridge_enabled": ros2_bridge_enabled,
        }
        print("ISAAC_RADEON_SEAMLESS_URDF=" + json.dumps(summary, sort_keys=True), flush=True)
        if os.environ.get("ISAAC_RADEON_SEAMLESS_QUIT", "0") == "1":
            if hasattr(app, "post_uncancellable_quit"):
                app.post_uncancellable_quit(0)
            else:
                app.post_quit(0)


asyncio.ensure_future(_run_seamless())
