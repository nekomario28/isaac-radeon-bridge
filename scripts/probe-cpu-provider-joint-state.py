#!/usr/bin/env python3
import asyncio
import json
import math

import carb
import omni.kit.app
import omni.timeline
import omni.usd

PROVIDER = "isaac.radeon.primdata.cpu"
PRIMS = "isaacsim.core.experimental.prims"
SENSORS = "isaacsim.sensors.experimental.physics"
SETTING = "/exts/isaacsim.core.experimental.prims/prim_data_reader_provider_extension"
ROOT_PATH = "/World/Robot"
BASE_PATH = ROOT_PATH + "/Base"
LINK_PATH = ROOT_PATH + "/Link"
JOINT_PATH = ROOT_PATH + "/RevoluteJoint"


async def frames(app, count):
    for _ in range(count):
        await app.next_update_async()


def finite_list(values):
    return all(math.isfinite(float(v)) for v in values)


async def main():
    app = omni.kit.app.get_app()
    out = {
        "provider_enabled": False,
        "prims_enabled": False,
        "sensors_enabled": False,
        "scene_authored": False,
        "timeline_played_before_create": False,
        "create_sensor": False,
        "reading": None,
        "dof_count_one": False,
        "dof_name_ok": False,
        "dof_type_revolute": False,
        "arrays_consistent": False,
        "finite_state": False,
        "position_nonzero": False,
        "stage_units_ok": False,
        "official_joint_state_ready": False,
    }

    iface = None
    release_iface = None
    timeline = None
    try:
        manager = app.get_extension_manager()
        settings = carb.settings.get_settings()
        timeline = omni.timeline.get_timeline_interface()

        settings.set(SETTING, PROVIDER)
        out["provider_enabled"] = bool(manager.set_extension_enabled_immediate(PROVIDER, True))
        if not out["provider_enabled"]:
            raise RuntimeError("failed to enable CPU primdata provider")
        out["prims_enabled"] = bool(manager.set_extension_enabled_immediate(PRIMS, True))
        if not out["prims_enabled"]:
            raise RuntimeError("failed to enable experimental.prims")
        out["sensors_enabled"] = bool(manager.set_extension_enabled_immediate(SENSORS, True))
        if not out["sensors_enabled"]:
            raise RuntimeError("failed to enable experimental physics sensors")

        from pxr import Gf, UsdGeom, UsdPhysics
        from isaacsim.sensors.experimental.physics import _physics_sensors

        ctx = omni.usd.get_context()
        created, err = await ctx.new_stage_async()
        out["new_stage_created"] = bool(created)
        out["new_stage_error"] = str(err)
        if not created:
            raise RuntimeError(f"new_stage_async failed: {err}")
        stage = ctx.get_stage()
        if stage is None:
            raise RuntimeError("USD stage unavailable")

        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
        scene.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
        scene.CreateGravityMagnitudeAttr(0.0)

        root = UsdGeom.Xform.Define(stage, ROOT_PATH)
        UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())

        base = UsdGeom.Cube.Define(stage, BASE_PATH)
        base.CreateSizeAttr(0.4)
        base.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.0))
        UsdPhysics.RigidBodyAPI.Apply(base.GetPrim())
        UsdPhysics.CollisionAPI.Apply(base.GetPrim())
        UsdPhysics.MassAPI.Apply(base.GetPrim()).CreateMassAttr(1.0)

        link = UsdGeom.Cube.Define(stage, LINK_PATH)
        link.CreateSizeAttr(0.4)
        link.AddTranslateOp().Set(Gf.Vec3d(0.4, 0.0, 0.0))
        UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
        UsdPhysics.CollisionAPI.Apply(link.GetPrim())
        UsdPhysics.MassAPI.Apply(link.GetPrim()).CreateMassAttr(1.0)

        joint = UsdPhysics.RevoluteJoint.Define(stage, JOINT_PATH)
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

        iface = _physics_sensors.acquire_joint_state_sensor_interface()
        release_iface = _physics_sensors.release_joint_state_sensor_interface
        if iface is None:
            raise RuntimeError("IJointStateSensor acquire returned None")

        timeline.play()
        out["timeline_played_before_create"] = True
        await frames(app, 20)

        out["create_sensor"] = bool(iface.create_sensor(ROOT_PATH))
        if not out["create_sensor"]:
            raise RuntimeError("IJointStateSensor.create_sensor returned false after physics resume")

        await frames(app, 90)
        reading = iface.get_sensor_reading(ROOT_PATH)

        names = list(reading.dof_names)
        positions = [float(v) for v in reading.positions]
        velocities = [float(v) for v in reading.velocities]
        efforts = [float(v) for v in reading.efforts]
        dof_types = [int(v) for v in reading.dof_types]
        out["reading"] = {
            "is_valid": bool(reading.is_valid),
            "time": float(reading.time),
            "dof_count": int(reading.dof_count),
            "dof_names": names,
            "positions": positions,
            "velocities": velocities,
            "efforts": efforts,
            "dof_types": dof_types,
            "stage_meters_per_unit": float(reading.stage_meters_per_unit),
        }

        out["dof_count_one"] = bool(reading.is_valid and int(reading.dof_count) == 1 and len(names) == 1)
        out["dof_name_ok"] = bool(names == ["RevoluteJoint"])
        out["dof_type_revolute"] = bool(dof_types == [0])
        out["arrays_consistent"] = bool(
            len(positions) == len(velocities) == len(efforts) == len(dof_types) == len(names) == 1
        )
        out["finite_state"] = bool(
            finite_list(positions) and finite_list(velocities) and finite_list(efforts)
        )
        out["position_nonzero"] = bool(positions and abs(positions[0]) >= 0.05)
        out["stage_units_ok"] = bool(abs(float(reading.stage_meters_per_unit) - 1.0) <= 1e-5)

    except BaseException as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if timeline is not None:
            try:
                timeline.stop()
            except Exception:
                pass
        if iface is not None and release_iface is not None:
            try:
                release_iface(iface)
            except Exception as exc:
                out["release_error"] = f"{type(exc).__name__}: {exc}"

    reading = out.get("reading") or {}
    out["official_joint_state_ready"] = bool(
        out["provider_enabled"]
        and out["prims_enabled"]
        and out["sensors_enabled"]
        and out["scene_authored"]
        and out["timeline_played_before_create"]
        and out["create_sensor"]
        and reading.get("is_valid")
        and float(reading.get("time", 0.0)) > 0.0
        and out["dof_count_one"]
        and out["dof_name_ok"]
        and out["dof_type_revolute"]
        and out["arrays_consistent"]
        and out["finite_state"]
        and out["position_nonzero"]
        and out["stage_units_ok"]
        and not out.get("release_error")
    )

    print("CPU_PROVIDER_JOINT_STATE_PROBE=" + json.dumps(out, ensure_ascii=False, default=str), flush=True)
    app.post_uncancellable_quit(0 if out["official_joint_state_ready"] else 16)


def report_uncaught(task):
    if task.cancelled():
        payload = {"official_joint_state_ready": False, "error": "CancelledError: probe task cancelled"}
    else:
        exc = task.exception()
        if exc is None:
            return
        payload = {"official_joint_state_ready": False, "error": f"{type(exc).__name__}: {exc}"}
    print("CPU_PROVIDER_JOINT_STATE_PROBE=" + json.dumps(payload, ensure_ascii=False), flush=True)
    try:
        omni.kit.app.get_app().post_uncancellable_quit(16)
    except Exception:
        pass


task = asyncio.ensure_future(main())
task.add_done_callback(report_uncaught)
