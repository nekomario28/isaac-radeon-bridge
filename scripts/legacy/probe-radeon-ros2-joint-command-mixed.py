#!/usr/bin/env python3
import asyncio
import importlib.util
import json
from pathlib import Path

import omni.kit.app
import omni.timeline
import omni.usd


TARGET_POSITION_B = 0.35
TARGET_VELOCITY_A = 0.30
TARGET_VELOCITY_C = -0.25


async def frames(app, count: int) -> None:
    for _ in range(count):
        await app.next_update_async()


def add_body(stage, path: str, x: float):
    from pxr import Gf, UsdGeom, UsdPhysics

    body = UsdGeom.Cube.Define(stage, path)
    body.CreateSizeAttr(0.4)
    body.AddTranslateOp().Set(Gf.Vec3d(x, 0.0, 0.0))
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    UsdPhysics.CollisionAPI.Apply(body.GetPrim())
    UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(1.0)
    return body


def add_revolute(stage, name: str, body0, body1, stiffness: float, damping: float):
    from pxr import Gf, UsdPhysics

    joint = UsdPhysics.RevoluteJoint.Define(stage, f"/World/Robot/{name}")
    joint.CreateBody0Rel().SetTargets([body0.GetPath()])
    joint.CreateBody1Rel().SetTargets([body1.GetPath()])
    joint.CreateAxisAttr(UsdPhysics.Tokens.y)
    joint.CreateLocalPos0Attr(Gf.Vec3f(0.2, 0.0, 0.0))
    joint.CreateLocalPos1Attr(Gf.Vec3f(-0.2, 0.0, 0.0))
    joint.CreateLowerLimitAttr(-360.0)
    joint.CreateUpperLimitAttr(360.0)
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
    drive.CreateTypeAttr("force")
    drive.CreateTargetPositionAttr(0.0)
    drive.CreateTargetVelocityAttr(0.0)
    drive.CreateStiffnessAttr(stiffness)
    drive.CreateDampingAttr(damping)
    drive.CreateMaxForceAttr(10000.0)
    return joint


async def main():
    app = omni.kit.app.get_app()
    timeline = omni.timeline.get_timeline_interface()
    out = {
        "scene_authored": False,
        "timeline_played": False,
        "joint_reading_valid": False,
        "command_applied": False,
        "target_position_b": TARGET_POSITION_B,
        "target_velocity_a": TARGET_VELOCITY_A,
        "target_velocity_c": TARGET_VELOCITY_C,
    }
    try:
        from pxr import Gf, UsdGeom, UsdPhysics

        created, err = await omni.usd.get_context().new_stage_async()
        if not created:
            raise RuntimeError(f"new_stage_async failed: {err}")
        stage = omni.usd.get_context().get_stage()
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
        scene.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
        scene.CreateGravityMagnitudeAttr(0.0)

        root = UsdGeom.Xform.Define(stage, "/World/Robot")
        UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
        base = add_body(stage, "/World/Robot/Base", 0.0)
        link_a = add_body(stage, "/World/Robot/LinkA", 0.4)
        link_b = add_body(stage, "/World/Robot/LinkB", 0.8)
        link_c = add_body(stage, "/World/Robot/LinkC", 1.2)

        fixed = UsdPhysics.FixedJoint.Define(stage, "/World/Robot/WorldFixed")
        fixed.CreateBody1Rel().SetTargets([base.GetPath()])

        add_revolute(stage, "JointA", base, link_a, 0.0, 80.0)
        add_revolute(stage, "JointB", link_a, link_b, 5000.0, 500.0)
        add_revolute(stage, "JointC", link_b, link_c, 0.0, 80.0)
        out["scene_authored"] = True

        timeline.play()
        out["timeline_played"] = True
        await frames(app, 240)

        from isaacsim.sensors.experimental.physics import JointStateSensor

        reading = JointStateSensor("/World/Robot").get_sensor_reading()
        out["joint_reading_valid"] = bool(reading.is_valid)
        compat_path = Path(__file__).resolve().parents[1] / "jointstate_binding_compat.py"
        compat_spec = importlib.util.spec_from_file_location("mixed_jointstate_binding_compat", compat_path)
        if compat_spec is None or compat_spec.loader is None:
            raise RuntimeError("failed to load JointState binding compatibility helper")
        compat_module = importlib.util.module_from_spec(compat_spec)
        compat_spec.loader.exec_module(compat_module)
        provider_plugin = (
            Path(__file__).resolve().parents[2]
            / "extensions/isaac.radeon.primdata.cpu/bin/libisaac.radeon.primdata.cpu.plugin.so"
        )
        snapshot, binding_mode, _ = compat_module.JointStateBindingCompat(provider_plugin).snapshot(
            reading, "/World/Robot"
        )
        out["joint_binding_mode"] = binding_mode
        names = list(snapshot["dof_names"])
        positions = list(snapshot["positions"])
        velocities = list(snapshot["velocities"])
        out["joint_names"] = names
        out["joint_positions"] = positions
        out["joint_velocities"] = velocities
        values = {
            name: {"position": positions[i], "velocity": velocities[i]}
            for i, name in enumerate(names)
            if i < len(positions) and i < len(velocities)
        }
        out["by_name"] = values
        out["command_applied"] = bool(
            "JointA" in values
            and "JointB" in values
            and "JointC" in values
            and abs(values["JointB"]["position"] - TARGET_POSITION_B) <= 0.06
            and abs(values["JointA"]["velocity"] - TARGET_VELOCITY_A) <= 0.06
            and abs(values["JointC"]["velocity"] - TARGET_VELOCITY_C) <= 0.06
        )
    except BaseException as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            timeline.stop()
        except Exception:
            pass

    out["probe_ready"] = bool(
        out["scene_authored"]
        and out["timeline_played"]
        and out["joint_reading_valid"]
        and set(out.get("joint_names", [])) == {"JointA", "JointB", "JointC"}
        and out["command_applied"]
    )
    print("RADEON_ROS2_JOINT_COMMAND_MIXED_PROBE=" + json.dumps(out, sort_keys=True), flush=True)
    app.post_uncancellable_quit(0 if out["probe_ready"] else 9)


asyncio.ensure_future(main())
