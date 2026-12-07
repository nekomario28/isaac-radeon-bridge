#!/usr/bin/env python3
import asyncio
import json

import omni.kit.app
import omni.timeline
import omni.usd


async def frames(app, count: int) -> None:
    for _ in range(count):
        await app.next_update_async()


async def main():
    app = omni.kit.app.get_app()
    timeline = omni.timeline.get_timeline_interface()
    out = {"scene_authored": False, "timeline_played": False, "joint_moved": False}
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

        base = UsdGeom.Cube.Define(stage, "/World/Robot/Base")
        base.CreateSizeAttr(0.4)
        UsdPhysics.RigidBodyAPI.Apply(base.GetPrim())
        UsdPhysics.CollisionAPI.Apply(base.GetPrim())
        UsdPhysics.MassAPI.Apply(base.GetPrim()).CreateMassAttr(1.0)

        link = UsdGeom.Cube.Define(stage, "/World/Robot/Link")
        link.CreateSizeAttr(0.4)
        link.AddTranslateOp().Set(Gf.Vec3d(0.4, 0.0, 0.0))
        UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
        UsdPhysics.CollisionAPI.Apply(link.GetPrim())
        UsdPhysics.MassAPI.Apply(link.GetPrim()).CreateMassAttr(1.0)

        joint = UsdPhysics.RevoluteJoint.Define(stage, "/World/Robot/RevoluteJoint")
        joint.CreateBody0Rel().SetTargets([base.GetPath()])
        joint.CreateBody1Rel().SetTargets([link.GetPath()])
        joint.CreateAxisAttr(UsdPhysics.Tokens.y)
        joint.CreateLocalPos0Attr(Gf.Vec3f(0.2, 0.0, 0.0))
        joint.CreateLocalPos1Attr(Gf.Vec3f(-0.2, 0.0, 0.0))
        joint.CreateLowerLimitAttr(-90.0)
        joint.CreateUpperLimitAttr(90.0)
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
        drive.CreateTypeAttr("force")
        drive.CreateTargetPositionAttr(30.0)
        drive.CreateStiffnessAttr(5000.0)
        drive.CreateDampingAttr(500.0)
        drive.CreateMaxForceAttr(10000.0)
        out["scene_authored"] = True

        timeline.play()
        out["timeline_played"] = True
        await frames(app, 180)

        from isaacsim.sensors.experimental.physics import JointStateSensor

        reading = JointStateSensor("/World/Robot").get_sensor_reading()
        out["joint_reading_valid"] = bool(reading.is_valid)
        out["joint_names"] = list(reading.dof_names)
        out["joint_positions"] = [float(value) for value in reading.positions]
        out["joint_moved"] = bool(out["joint_positions"] and abs(out["joint_positions"][0]) >= 0.05)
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
        and out.get("joint_reading_valid")
        and out.get("joint_names") == ["RevoluteJoint"]
        and out["joint_moved"]
    )
    print("RADEON_ROS2_JOINT_STATE_PROBE=" + json.dumps(out, sort_keys=True), flush=True)
    app.post_uncancellable_quit(0 if out["probe_ready"] else 5)


asyncio.ensure_future(main())
