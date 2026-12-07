#!/usr/bin/env python3
import asyncio
import json
import os
import time
from pathlib import Path

import carb
import omni.kit.app
import omni.ui
import omni.usd


async def wait_ready(app, timeout_s=60.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if app.is_app_ready():
            return True
        await app.next_update_async()
    return bool(app.is_app_ready())


async def frames(app, count):
    for _ in range(count):
        await app.next_update_async()


def write_probe_urdf(path: Path):
    path.write_text(
        """<?xml version="1.0"?>
<robot name="radeon_daily_probe">
  <link name="base_link">
    <inertial><origin xyz="0 0 0"/><mass value="1"/><inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>
    <visual><geometry><box size="0.2 0.2 0.2"/></geometry></visual>
    <collision><geometry><box size="0.2 0.2 0.2"/></geometry></collision>
  </link>
  <link name="tip_link">
    <inertial><origin xyz="0 0 0"/><mass value="0.2"/><inertia ixx="0.001" ixy="0" ixz="0" iyy="0.001" iyz="0" izz="0.001"/></inertial>
    <visual><geometry><box size="0.1 0.1 0.3"/></geometry></visual>
    <collision><geometry><box size="0.1 0.1 0.3"/></geometry></collision>
  </link>
  <joint name="joint1" type="revolute">
    <parent link="base_link"/><child link="tip_link"/>
    <origin xyz="0 0 0.25"/><axis xyz="0 1 0"/>
    <limit lower="-1.0" upper="1.0" effort="10" velocity="2"/>
  </joint>
</robot>
""",
        encoding="utf-8",
    )


async def main():
    app = omni.kit.app.get_app()
    manager = app.get_extension_manager()
    settings = carb.settings.get_settings()
    out = {
        "app_ready": False,
        "rx7800xt_expected_pin": os.environ.get("MESA_VK_DEVICE_SELECT") == "1002:747e!",
        "renderer_is_pxr": False,
        "storm_selected": False,
        "startup_error_dialogs_suppressed": False,
        "ui_windows": {},
        "ui_ready": False,
        "urdf_ui_enabled": False,
        "urdf_imported": False,
        "simulation_context_ready": False,
        "simulation_context_stepped": False,
        "physics_stepped": False,
        "daily_use_ready": False,
    }
    simulation_manager = None

    try:
        out["app_ready"] = await wait_ready(app)
        renderer_enabled = str(settings.get("/renderer/enabled") or "")
        render_mode = str(settings.get("/pxr/rendermode") or "")
        out["renderer_enabled"] = renderer_enabled
        out["pxr_rendermode"] = render_mode
        out["renderer_is_pxr"] = renderer_enabled.lower() == "pxr"
        out["storm_selected"] = render_mode == "HdStormRendererPlugin"
        out["startup_error_dialogs_suppressed"] = bool(
            settings.get("/exts/omni.gpu_foundation/startup/skipErrorDialogs")
        )

        for name in ("Stage", "Property", "Content", "Console"):
            out["ui_windows"][name] = omni.ui.Workspace.get_window(name) is not None
        out["ui_ready"] = all(out["ui_windows"].values())

        out["urdf_ui_enabled"] = bool(manager.is_extension_enabled("isaacsim.asset.importer.urdf.ui"))
        from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig

        result_dir = Path(os.environ.get("ISAAC_RADEON_DAILY_RESULT_DIR", "results/daily-use")).resolve()
        result_dir.mkdir(parents=True, exist_ok=True)
        urdf_path = result_dir / "radeon-daily-probe.urdf"
        usd_dir = result_dir / "radeon-daily-probe-usd"
        write_probe_urdf(urdf_path)
        importer = URDFImporter(
            URDFImporterConfig(
                urdf_path=str(urdf_path),
                usd_path=str(usd_dir),
                collision_from_visuals=False,
                merge_mesh=False,
            )
        )
        imported_path = Path(importer.import_urdf())
        out["urdf_path"] = str(urdf_path)
        out["imported_usd"] = str(imported_path)
        out["urdf_imported"] = imported_path.is_file()

        ctx = omni.usd.get_context()
        created, err = await ctx.new_stage_async()
        if not created:
            raise RuntimeError(f"failed to create physics stage: {err}")
        stage = ctx.get_stage()
        if stage is None:
            raise RuntimeError("physics stage unavailable")

        from pxr import Gf, Usd, UsdGeom, UsdPhysics
        from isaacsim.core.simulation_manager import SimulationManager

        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        physics_path = "/World/PhysicsScene"
        scene = UsdPhysics.Scene.Define(stage, physics_path)
        scene.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
        scene.CreateGravityMagnitudeAttr(9.81)
        cube = UsdGeom.Cube.Define(stage, "/World/FallingCube")
        cube.CreateSizeAttr(0.2)
        cube.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 1.5))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
        before_z = float(
            UsdGeom.Xformable(cube).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()[2]
        )

        simulation_manager = SimulationManager
        SimulationManager.setup_simulation(dt=1.0 / 60.0, device="cpu")
        SimulationManager.initialize_physics()
        out["simulation_context_ready"] = str(SimulationManager.get_physics_sim_device()).lower() == "cpu"
        step_start = int(SimulationManager.get_num_physics_steps())
        SimulationManager.step(steps=90, update_fabric=False)
        step_end = int(SimulationManager.get_num_physics_steps())
        out["simulation_steps"] = step_end - step_start
        out["simulation_context_stepped"] = step_end > step_start
        await frames(app, 3)
        after_z = float(
            UsdGeom.Xformable(cube).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()[2]
        )
        out["physics_before_z"] = before_z
        out["physics_after_z"] = after_z
        out["physics_delta_z"] = after_z - before_z
        out["physics_stepped"] = after_z < before_z - 0.05

        out["daily_use_ready"] = all(
            (
                out["app_ready"],
                out["rx7800xt_expected_pin"],
                out["renderer_is_pxr"],
                out["storm_selected"],
                out["startup_error_dialogs_suppressed"],
                out["ui_ready"],
                out["urdf_ui_enabled"],
                out["urdf_imported"],
                out["simulation_context_ready"],
                out["simulation_context_stepped"],
                out["physics_stepped"],
            )
        )
    except Exception as exc:
        out["exception"] = f"{type(exc).__name__}: {exc}"
    finally:
        if simulation_manager is not None:
            try:
                simulation_manager.invalidate_physics()
            except Exception as exc:
                out["simulation_stop_error"] = f"{type(exc).__name__}: {exc}"
        print("RADEON_DAILY_USE_PROBE=" + json.dumps(out, sort_keys=True))
        app.post_uncancellable_quit(0 if out["daily_use_ready"] else 3)


asyncio.ensure_future(main())
