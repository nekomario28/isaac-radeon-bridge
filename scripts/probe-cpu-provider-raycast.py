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
SENSOR_PATH = "/World/SensorBody/Raycast"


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
        "create_sensor": False,
        "reading_valid": False,
        "ray_count": 0,
        "depth": None,
        "expected_depth": 4.0,
        "depth_about_4m": False,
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
            raise RuntimeError("failed to enable CPU provider")

        out["prims_enabled"] = bool(manager.set_extension_enabled_immediate(PRIMS, True))
        if not out["prims_enabled"]:
            raise RuntimeError("failed to enable experimental.prims")

        out["sensors_enabled"] = bool(manager.set_extension_enabled_immediate(SENSORS, True))
        if not out["sensors_enabled"]:
            raise RuntimeError("failed to enable experimental physics sensors")

        import omni.isaac.IsaacSensorSchema as IsaacSensorSchema
        from pxr import Gf, UsdGeom, UsdPhysics, Vt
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
        out["meters_per_unit"] = float(UsdGeom.GetStageMetersPerUnit(stage))

        UsdGeom.Xform.Define(stage, "/World")
        scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
        scene.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
        scene.CreateGravityMagnitudeAttr(0.0)

        body = UsdGeom.Xform.Define(stage, "/World/SensorBody")
        rigid_api = UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        rigid_api.CreateKinematicEnabledAttr(True)

        sensor = IsaacSensorSchema.IsaacRaycastSensor.Define(stage, SENSOR_PATH)
        sensor.CreateEnabledAttr(True)
        sensor.CreateNumRaysAttr(1)
        sensor.CreateMinRangeAttr(0.1)
        sensor.CreateMaxRangeAttr(10.0)
        sensor.CreateRayOriginsAttr(Vt.Vec3fArray([(0.0, 0.0, 0.0)]))
        sensor.CreateRayDirectionsAttr(Vt.Vec3fArray([(1.0, 0.0, 0.0)]))
        sensor.CreateRayTimeOffsetsAttr(Vt.FloatArray([]))
        sensor.CreateOutputFrameOfReferenceAttr("WORLD")
        sensor.CreateReportHitPrimPathsAttr(True)

        target = UsdGeom.Cube.Define(stage, "/World/Target")
        target.CreateSizeAttr(2.0)
        target.AddTranslateOp().Set(Gf.Vec3d(5.0, 0.0, 0.0))
        UsdPhysics.CollisionAPI.Apply(target.GetPrim())
        out["scene_authored"] = True

        iface = _physics_sensors.acquire_raycast_sensor_interface()
        release_iface = _physics_sensors.release_raycast_sensor_interface
        if iface is None:
            raise RuntimeError("IRaycastSensor acquire returned None")

        timeline.play()
        await frames(app, 8)

        out["create_sensor"] = bool(iface.create_sensor(SENSOR_PATH))
        if not out["create_sensor"]:
            raise RuntimeError("IRaycastSensor.create_sensor returned false")

        await frames(app, 24)
        reading = iface.get_sensor_reading(SENSOR_PATH)
        out["reading_valid"] = bool(reading.is_valid)
        out["ray_count"] = int(reading.ray_count)
        if out["reading_valid"] and out["ray_count"] == 1:
            depths = reading.depths
            if len(depths) == 1:
                depth = float(depths[0])
                out["depth"] = depth
                out["depth_about_4m"] = bool(math.isfinite(depth) and abs(depth - 4.0) <= 0.25)

        try:
            out["hit_prim_paths"] = list(reading.hit_prim_paths)
        except Exception:
            pass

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

    out["official_raycast_ready"] = bool(
        out["provider_enabled"]
        and out["prims_enabled"]
        and out["sensors_enabled"]
        and out["scene_authored"]
        and out["create_sensor"]
        and out["reading_valid"]
        and out["ray_count"] == 1
        and out["depth_about_4m"]
        and not out.get("release_error")
    )
    print("CPU_PROVIDER_RAYCAST_PROBE=" + json.dumps(out, ensure_ascii=False, default=str), flush=True)
    app.post_uncancellable_quit(0 if out["official_raycast_ready"] else 8)


def report_uncaught(task):
    if task.cancelled():
        payload = {"official_raycast_ready": False, "error": "CancelledError: probe task cancelled"}
    else:
        exc = task.exception()
        if exc is None:
            return
        payload = {"official_raycast_ready": False, "error": f"{type(exc).__name__}: {exc}"}
    print("CPU_PROVIDER_RAYCAST_PROBE=" + json.dumps(payload, ensure_ascii=False), flush=True)
    try:
        omni.kit.app.get_app().post_uncancellable_quit(8)
    except Exception:
        pass


task = asyncio.ensure_future(main())
task.add_done_callback(report_uncaught)
