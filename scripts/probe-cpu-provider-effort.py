#!/usr/bin/env python3
import asyncio
import json
import math
import statistics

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
ARM_PATH = ROOT_PATH + "/Arm"
JOINT_PATH = ROOT_PATH + "/RevoluteJoint"
EXPECTED_TORQUE = 2.0 * 9.81 * 1.0
MAX_SAMPLE_SPREAD = 1.0


async def frames(app, count):
    for _ in range(count):
        await app.next_update_async()


async def main():
    app = omni.kit.app.get_app()
    out = {
        "provider_enabled": False,
        "prims_enabled": False,
        "sensors_enabled": False,
        "scene_authored": False,
        "timeline_played_before_create": False,
        "create_sensor": False,
        "valid_count": 0,
        "finite_values": False,
        "time_positive": False,
        "effort_nonzero": False,
        "effort_about_expected": False,
        "stable_window": False,
        "expected_torque_abs": EXPECTED_TORQUE,
        "median_effort": None,
        "median_effort_abs": None,
        "min_effort": None,
        "max_effort": None,
        "effort_spread_abs": None,
        "official_effort_ready": False,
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
        scene.CreateGravityMagnitudeAttr(9.81)

        root = UsdGeom.Xform.Define(stage, ROOT_PATH)
        UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())

        # Keep rigid-body transforms unscaled. Collider scale belongs on child
        # geometry only; otherwise USD joint localPos is transformed by the body
        # scale and changes the intended lever arm.
        base = UsdGeom.Xform.Define(stage, BASE_PATH)
        UsdPhysics.RigidBodyAPI.Apply(base.GetPrim())
        UsdPhysics.MassAPI.Apply(base.GetPrim()).CreateMassAttr(10.0)
        base_geom = UsdGeom.Cube.Define(stage, BASE_PATH + "/Geom")
        base_geom.CreateSizeAttr(1.0)
        base_geom.AddScaleOp().Set(Gf.Vec3f(0.2, 0.2, 0.2))
        UsdPhysics.CollisionAPI.Apply(base_geom.GetPrim())

        # Anchor the articulation base to the world. Body0 intentionally stays
        # unset: a single body1 target on a FixedJoint is a world constraint.
        world_fixed = UsdPhysics.FixedJoint.Define(stage, ROOT_PATH + "/WorldFixed")
        world_fixed.CreateBody1Rel().SetTargets([base.GetPath()])

        # 2 kg arm whose rigid-body origin is its center of mass at x=1 m.
        # The 2 m visual/collision length is on a child geom, so localPos1=-1 m
        # remains exactly one metre from the body origin to the Y-axis pivot.
        arm = UsdGeom.Xform.Define(stage, ARM_PATH)
        arm.AddTranslateOp().Set(Gf.Vec3d(1.0, 0.0, 0.0))
        UsdPhysics.RigidBodyAPI.Apply(arm.GetPrim())
        UsdPhysics.MassAPI.Apply(arm.GetPrim()).CreateMassAttr(2.0)
        arm_geom = UsdGeom.Cube.Define(stage, ARM_PATH + "/Geom")
        arm_geom.CreateSizeAttr(1.0)
        arm_geom.AddScaleOp().Set(Gf.Vec3f(2.0, 0.2, 0.2))
        UsdPhysics.CollisionAPI.Apply(arm_geom.GetPrim())

        joint = UsdPhysics.RevoluteJoint.Define(stage, JOINT_PATH)
        joint.CreateBody0Rel().SetTargets([base.GetPath()])
        joint.CreateBody1Rel().SetTargets([arm.GetPath()])
        joint.CreateAxisAttr(UsdPhysics.Tokens.y)
        joint.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, 0.0))
        joint.CreateLocalPos1Attr(Gf.Vec3f(-1.0, 0.0, 0.0))
        joint.CreateLowerLimitAttr(-45.0)
        joint.CreateUpperLimitAttr(45.0)

        # Hold the arm horizontally. At equilibrium the projected joint force
        # must counter the arm's gravity moment rather than merely being a
        # transient non-zero number.
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
        drive.CreateTypeAttr("force")
        drive.CreateTargetPositionAttr(0.0)
        drive.CreateStiffnessAttr(100000.0)
        drive.CreateDampingAttr(10000.0)
        drive.CreateMaxForceAttr(1000.0)
        out["scene_authored"] = True

        iface = _physics_sensors.acquire_effort_sensor_interface()
        release_iface = _physics_sensors.release_effort_sensor_interface
        if iface is None:
            raise RuntimeError("IEffortSensor acquire returned None")

        timeline.play()
        out["timeline_played_before_create"] = True
        await frames(app, 12)

        out["create_sensor"] = bool(iface.create_sensor(JOINT_PATH))
        if not out["create_sensor"]:
            raise RuntimeError("IEffortSensor.create_sensor returned false after physics resume")

        # Let the angular drive settle, then evaluate a stable window rather
        # than accepting a single transient sample.
        await frames(app, 60)
        values = []
        times = []
        for _ in range(36):
            await app.next_update_async()
            reading = iface.get_sensor_reading(JOINT_PATH)
            if reading.is_valid:
                values.append(float(reading.value))
                times.append(float(reading.time))

        out["valid_count"] = len(values)
        if values:
            out["median_effort"] = float(statistics.median(values))
            abs_values = [abs(v) for v in values]
            out["median_effort_abs"] = float(statistics.median(abs_values))
            out["min_effort"] = float(min(values))
            out["max_effort"] = float(max(values))
            out["effort_spread_abs"] = float(max(abs_values) - min(abs_values))
            out["finite_values"] = bool(all(math.isfinite(v) for v in values))
            out["time_positive"] = bool(times and min(times) > 0.0)
            out["effort_nonzero"] = bool(out["median_effort_abs"] >= 5.0)
            # Isaac's official reference test expects a 2 kg arm with a 1 m
            # center-of-gravity offset to produce roughly 19.62 N*m.
            out["effort_about_expected"] = bool(
                abs(out["median_effort_abs"] - EXPECTED_TORQUE) <= 5.0
            )
            # Median-only validation can hide an oscillating or otherwise
            # unstable provider. Require the full valid sample window to stay
            # tightly bounded after the drive has settled.
            out["stable_window"] = bool(out["effort_spread_abs"] <= MAX_SAMPLE_SPREAD)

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

    out["official_effort_ready"] = bool(
        out["provider_enabled"]
        and out["prims_enabled"]
        and out["sensors_enabled"]
        and out["scene_authored"]
        and out["timeline_played_before_create"]
        and out["create_sensor"]
        and out["valid_count"] >= 20
        and out["finite_values"]
        and out["time_positive"]
        and out["effort_nonzero"]
        and out["effort_about_expected"]
        and out["stable_window"]
        and not out.get("release_error")
    )

    print("CPU_PROVIDER_EFFORT_PROBE=" + json.dumps(out, ensure_ascii=False, default=str), flush=True)
    app.post_uncancellable_quit(0 if out["official_effort_ready"] else 17)


def report_uncaught(task):
    if task.cancelled():
        payload = {"official_effort_ready": False, "error": "CancelledError: probe task cancelled"}
    else:
        exc = task.exception()
        if exc is None:
            return
        payload = {"official_effort_ready": False, "error": f"{type(exc).__name__}: {exc}"}
    print("CPU_PROVIDER_EFFORT_PROBE=" + json.dumps(payload, ensure_ascii=False), flush=True)
    try:
        omni.kit.app.get_app().post_uncancellable_quit(17)
    except Exception:
        pass


task = asyncio.ensure_future(main())
task.add_done_callback(report_uncaught)
