#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Live RX 7800 XT GPU PhysX + omni.physx.tensors (ArticulationView + RigidContactView) probe.

Run via: ./python.sh scripts/probe-zluda-physx-tensors.py
Exercises libomni.physx.tensors.plugin.so CUDA kernels (sm_86 PTX under patched ZLUDA)
end-to-end on GPU PhysX with Warp GPU tensor views:
  1. ArticulationView: set_dof_position_targets -> get_dof_positions tracks target angle
  2. RigidBodyView / RigidContactView: dynamic cube falls & hits floor, non-zero contact force
"""

from __future__ import annotations

import json
import math
import sys


def main() -> int:
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
    report: dict[str, object] = {
        "backend": "warp",
        "use_gpu_pipeline": True,
        "articulation_count": 0,
        "dof_count": 0,
        "initial_dof_pos": None,
        "final_dof_pos": None,
        "target_dof_pos": 0.75,
        "dof_tracked": False,
        "cube_initial_z": None,
        "cube_final_z": None,
        "max_contact_force_z": 0.0,
        "contact_detected": False,
        "physx_tensors_gpu_pass": False,
    }

    try:
        import carb.settings
        import omni.physics.tensors
        import omni.physx
        import omni.usd
        import warp as wp
        from pxr import Gf, PhysicsSchemaTools, PhysxSchema, UsdGeom, UsdPhysics, UsdUtils

        settings = carb.settings.get_settings()
        settings.set("/physics/suppressReadback", True)
        settings.set("/physics/cudaDevice", 0)
        settings.set("/persistent/physics/useGpu", True)

        usd_ctx = omni.usd.get_context()
        usd_ctx.new_stage()
        stage = usd_ctx.get_stage()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)

        # Physics scene with GPU dynamics enabled
        scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
        scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
        scene.CreateGravityMagnitudeAttr().Set(9.81)
        physx_scene = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
        physx_scene.CreateEnableGPUDynamicsAttr().Set(True)
        physx_scene.CreateBroadphaseTypeAttr().Set("GPU")

        # Ground plane
        PhysicsSchemaTools.addGroundPlane(
            stage, "/World/GroundPlane", "Z", 50.0, Gf.Vec3f(0.0, 0.0, 0.0), Gf.Vec3f(0.5)
        )

        # 1. Single-DOF articulated arm (/World/Arm)
        arm_root = UsdGeom.Xform.Define(stage, "/World/Arm")
        UsdPhysics.ArticulationRootAPI.Apply(arm_root.GetPrim())

        base = UsdGeom.Cube.Define(stage, "/World/Arm/Base")
        base.CreateSizeAttr(0.4)
        base.AddTranslateOp().Set(Gf.Vec3d(-1.5, 0.0, 0.5))
        UsdPhysics.RigidBodyAPI.Apply(base.GetPrim())
        UsdPhysics.CollisionAPI.Apply(base.GetPrim())
        UsdPhysics.MassAPI.Apply(base.GetPrim()).CreateMassAttr(5.0)

        # Fix base to world
        fixed = UsdPhysics.FixedJoint.Define(stage, "/World/Arm/FixedBase")
        fixed.CreateBody1Rel().SetTargets(["/World/Arm/Base"])
        fixed.CreateLocalPos0Attr().Set(Gf.Vec3f(-1.5, 0.0, 0.5))
        fixed.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))

        link = UsdGeom.Cube.Define(stage, "/World/Arm/Link")
        link.CreateSizeAttr(0.2)
        link.AddTranslateOp().Set(Gf.Vec3d(-1.5, 0.0, 0.9))
        UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
        UsdPhysics.CollisionAPI.Apply(link.GetPrim())
        UsdPhysics.MassAPI.Apply(link.GetPrim()).CreateMassAttr(1.0)

        rev = UsdPhysics.RevoluteJoint.Define(stage, "/World/Arm/Joint0")
        rev.CreateAxisAttr("Y")
        rev.CreateBody0Rel().SetTargets(["/World/Arm/Base"])
        rev.CreateBody1Rel().SetTargets(["/World/Arm/Link"])
        rev.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.25))
        rev.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, -0.15))
        drive = UsdPhysics.DriveAPI.Apply(rev.GetPrim(), "angular")
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(800.0)
        drive.CreateDampingAttr(80.0)
        drive.CreateMaxForceAttr(500.0)
        drive.CreateTargetPositionAttr(0.0)

        # 2. Dynamic rigid cube with ContactReportAPI (/World/DropCube)
        cube = UsdGeom.Cube.Define(stage, "/World/DropCube")
        cube.CreateSizeAttr(0.5)
        cube.AddTranslateOp().Set(Gf.Vec3d(1.5, 0.0, 0.9))
        UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        UsdPhysics.MassAPI.Apply(cube.GetPrim()).CreateMassAttr(2.0)
        cr = PhysxSchema.PhysxContactReportAPI.Apply(cube.GetPrim())
        cr.CreateThresholdAttr(0.0)

        for _ in range(2):
            app.update()

        stage_id = UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
        physx_sim = omni.physx.get_physx_simulation_interface()
        physx_sim.attach_stage(stage_id)
        physx_sim.simulate(1.0 / 60.0, 0.0)
        physx_sim.fetch_results()

        sim_view = omni.physics.tensors.create_simulation_view("warp")
        sim_view.set_subspace_roots("/World")

        arti_view = sim_view.create_articulation_view("/World/Arm")
        rb_view = sim_view.create_rigid_body_view("/World/DropCube")
        contact_view = sim_view.create_rigid_contact_view(
            "/World/DropCube", filter_patterns=[], max_contact_data_count=16
        )

        report["articulation_count"] = int(arti_view.count)
        report["dof_count"] = int(arti_view.max_dofs)

        wp.init()
        device = "cuda:0"
        dof_tgt = wp.array([[0.75]], dtype=wp.float32, device=device)
        indices = wp.array([0], dtype=wp.int32, device=device)

        init_q_arr = arti_view.get_dof_positions()
        init_tf_arr = rb_view.get_transforms()
        wp.synchronize()
        report["initial_dof_pos"] = float(init_q_arr.numpy()[0, 0])
        report["cube_initial_z"] = float(init_tf_arr.numpy()[0, 2])
        report["tensor_device"] = str(init_q_arr.device)

        # Apply GPU tensor position target and step simulation
        arti_view.set_dof_position_targets(dof_tgt, indices)
        max_fz = 0.0
        for step in range(60):
            physx_sim.simulate(1.0 / 60.0, (step + 1) / 60.0)
            physx_sim.fetch_results()
            net_forces = contact_view.get_net_contact_forces(dt=1.0 / 60.0)
            wp.synchronize()
            fz = float(abs(net_forces.numpy()[0, 2]))
            if fz > max_fz:
                max_fz = fz

        final_q_arr = arti_view.get_dof_positions()
        final_tf_arr = rb_view.get_transforms()
        wp.synchronize()

        final_q = float(final_q_arr.numpy()[0, 0])
        final_z = float(final_tf_arr.numpy()[0, 2])
        report["final_dof_pos"] = final_q
        report["cube_final_z"] = final_z
        report["max_contact_force_z"] = max_fz
        report["dof_tracked"] = math.isfinite(final_q) and abs(final_q - 0.75) < 0.15
        report["contact_detected"] = math.isfinite(max_fz) and max_fz > 5.0 and (0.20 <= final_z <= 0.35)
        report["physx_tensors_gpu_pass"] = bool(report["dof_tracked"] and report["contact_detected"])

        physx_sim.detach_stage()
    except Exception as exc:
        report["error"] = repr(exc)
    finally:
        print("RADEON_ZLUDA_PHYSX_TENSORS_PROBE=" + json.dumps(report, sort_keys=True), flush=True)
        app.close()

    return 0 if report.get("physx_tensors_gpu_pass") else 1


if __name__ == "__main__":
    sys.exit(main())
