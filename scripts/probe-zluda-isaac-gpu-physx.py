#!/usr/bin/env python3
"""In-Kit live GPU-PhysX + ZLUDA simulation oracle on AMD Radeon.

Launched via `scripts/run-isaac-radeon.sh --exec scripts/probe-zluda-isaac-gpu-physx.py`.
Creates a minimal USD stage with a ground plane and a dynamic rigid cube under
GPU PhysX dynamics, steps the simulation for 45 frames, and verifies that the
cube accelerates under gravity and settles near the ground plane without crash.
"""

from __future__ import annotations

import asyncio
import json
import traceback

import carb.settings
import omni.kit.app
import omni.physx
import omni.usd
from pxr import Gf, PhysicsSchemaTools, PhysxSchema, UsdGeom, UsdPhysics


async def main() -> None:
    report = {
        "stage_created": False,
        "gpu_dynamics_requested": True,
        "gpu_dynamics_setting": None,
        "initial_z": None,
        "final_z": None,
        "steps_executed": 0,
        "cube_fell": False,
        "cube_landed_above_floor": False,
        "gpu_physx_pass": False,
    }
    try:
        app = omni.kit.app.get_app()
        settings = carb.settings.get_settings()
        settings.set("/physics/suppressReadback", False)
        settings.set("/physics/cudaDevice", 0)
        settings.set("/persistent/physics/useGpu", True)
        report["gpu_dynamics_setting"] = bool(settings.get("/persistent/physics/useGpu"))

        usd_ctx = omni.usd.get_context()
        await usd_ctx.new_stage_async()
        stage = usd_ctx.get_stage()
        report["stage_created"] = stage is not None
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)

        scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
        scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
        scene.CreateGravityMagnitudeAttr().Set(9.81)
        physx_scene = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
        physx_scene.CreateEnableGPUDynamicsAttr(True)
        physx_scene.CreateBroadphaseTypeAttr("GPU")
        physx_scene.CreateSolverTypeAttr("TGS")

        PhysicsSchemaTools.addGroundPlane(
            stage, "/World/GroundPlane", "Z", 50.0, Gf.Vec3f(0.0, 0.0, 0.0), Gf.Vec3f(0.5)
        )

        cube = UsdGeom.Cube.Define(stage, "/World/DropCube")
        cube.CreateSizeAttr(0.5)
        xform = UsdGeom.Xformable(cube)
        translate_op = xform.AddTranslateOp()
        translate_op.Set(Gf.Vec3d(0.0, 0.0, 2.0))
        UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())

        for _ in range(3):
            await app.next_update_async()

        def read_z() -> float:
            mat = UsdGeom.Xformable(cube).ComputeLocalToWorldTransform(0.0)
            return float(mat.ExtractTranslation()[2])

        report["initial_z"] = read_z()

        iface = omni.physx.get_physx_interface()
        iface.start_simulation()
        steps = 45
        for _ in range(steps):
            iface.update_simulation(1.0 / 60.0, 0.0)
            iface.update_transformations(False, True, True, False)
            await app.next_update_async()
        report["steps_executed"] = steps
        report["final_z"] = read_z()
        iface.reset_simulation()

        report["cube_fell"] = report["final_z"] < (report["initial_z"] - 0.5)
        report["cube_landed_above_floor"] = -0.1 <= report["final_z"] <= 1.2
        report["gpu_physx_pass"] = bool(
            report["stage_created"]
            and report["cube_fell"]
            and report["cube_landed_above_floor"]
        )
    except Exception as exc:
        report["error"] = repr(exc)
        report["traceback"] = traceback.format_exc()

    print("RADEON_ZLUDA_GPU_PHYSX_PROBE=" + json.dumps(report, sort_keys=True))
    omni.kit.app.get_app().post_uncancellable_quit(0 if report["gpu_physx_pass"] else 7)


asyncio.ensure_future(main())
