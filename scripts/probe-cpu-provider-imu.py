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
BODY_PATH = "/World/Body"
SENSOR_PATH = BODY_PATH + "/Imu"
EARTH_GRAVITY = 9.80665


async def frames(app, count):
    for _ in range(count):
        await app.next_update_async()


def reading_dict(reading):
    return {
        "is_valid": bool(reading.is_valid),
        "time": float(reading.time),
        "linear_acceleration": [
            float(reading.linear_acceleration_x),
            float(reading.linear_acceleration_y),
            float(reading.linear_acceleration_z),
        ],
        "angular_velocity": [
            float(reading.angular_velocity_x),
            float(reading.angular_velocity_y),
            float(reading.angular_velocity_z),
        ],
        "orientation_wxyz": [
            float(reading.orientation_w),
            float(reading.orientation_x),
            float(reading.orientation_y),
            float(reading.orientation_z),
        ],
    }


def max_abs(values):
    return max(abs(float(v)) for v in values)


async def main():
    app = omni.kit.app.get_app()
    out = {
        "provider_enabled": False,
        "prims_enabled": False,
        "sensors_enabled": False,
        "scene_authored": False,
        "timeline_played_before_create": False,
        "create_sensor": False,
        "with_gravity": None,
        "without_gravity": None,
        "valid_readings": False,
        "time_positive": False,
        "static_no_gravity_ok": False,
        "gravity_z_ok": False,
        "angular_velocity_zero_ok": False,
        "orientation_identity_ok": False,
        "official_imu_static_ready": False,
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

        import omni.isaac.IsaacSensorSchema as IsaacSensorSchema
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
        scene.CreateGravityMagnitudeAttr(EARTH_GRAVITY)

        body = UsdGeom.Cube.Define(stage, BODY_PATH)
        body.CreateSizeAttr(1.0)
        body.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 1.0))
        rigid_api = UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        rigid_api.CreateKinematicEnabledAttr(True)
        UsdPhysics.CollisionAPI.Apply(body.GetPrim())

        sensor = IsaacSensorSchema.IsaacImuSensor.Define(stage, SENSOR_PATH)
        sensor.CreateEnabledAttr(True)
        sensor.CreateLinearAccelerationFilterWidthAttr(1)
        sensor.CreateAngularVelocityFilterWidthAttr(1)
        sensor.CreateOrientationFilterWidthAttr(1)
        out["scene_authored"] = True

        iface = _physics_sensors.acquire_imu_sensor_interface()
        release_iface = _physics_sensors.release_imu_sensor_interface
        if iface is None:
            raise RuntimeError("IImuSensor acquire returned None")

        # ImuSensorImpl initializes its stage/reader on the physics eResumed
        # event. Match the already-GREEN Raycast probe: resume first, let stage
        # attachment settle, and only then ask the native interface to create
        # the sensor view.
        timeline.play()
        out["timeline_played_before_create"] = True
        await frames(app, 12)

        out["create_sensor"] = bool(iface.create_sensor(SENSOR_PATH))
        if not out["create_sensor"]:
            raise RuntimeError("IImuSensor.create_sensor returned false after physics resume")

        await frames(app, 36)

        reading_g = iface.get_sensor_reading(SENSOR_PATH, True)
        reading_no_g = iface.get_sensor_reading(SENSOR_PATH, False)
        out["with_gravity"] = reading_dict(reading_g)
        out["without_gravity"] = reading_dict(reading_no_g)

        out["valid_readings"] = bool(reading_g.is_valid and reading_no_g.is_valid)
        out["time_positive"] = bool(float(reading_g.time) > 0.0 and float(reading_no_g.time) > 0.0)

        no_g = out["without_gravity"]["linear_acceleration"]
        with_g = out["with_gravity"]["linear_acceleration"]
        angular_g = out["with_gravity"]["angular_velocity"]
        orientation = out["with_gravity"]["orientation_wxyz"]

        out["static_no_gravity_ok"] = max_abs(no_g) <= 0.5
        out["gravity_z_ok"] = bool(
            abs(with_g[0]) <= 0.5
            and abs(with_g[1]) <= 0.5
            and abs(with_g[2] - EARTH_GRAVITY) <= 0.5
        )
        out["angular_velocity_zero_ok"] = max_abs(angular_g) <= 0.01
        out["orientation_identity_ok"] = bool(
            abs(abs(orientation[0]) - 1.0) <= 0.05
            and max_abs(orientation[1:]) <= 0.05
        )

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

    out["official_imu_static_ready"] = bool(
        out["provider_enabled"]
        and out["prims_enabled"]
        and out["sensors_enabled"]
        and out["scene_authored"]
        and out["timeline_played_before_create"]
        and out["create_sensor"]
        and out["valid_readings"]
        and out["time_positive"]
        and out["static_no_gravity_ok"]
        and out["gravity_z_ok"]
        and out["angular_velocity_zero_ok"]
        and out["orientation_identity_ok"]
        and not out.get("release_error")
    )

    print("CPU_PROVIDER_IMU_PROBE=" + json.dumps(out, ensure_ascii=False, default=str), flush=True)
    app.post_uncancellable_quit(0 if out["official_imu_static_ready"] else 15)


def report_uncaught(task):
    if task.cancelled():
        payload = {"official_imu_static_ready": False, "error": "CancelledError: probe task cancelled"}
    else:
        exc = task.exception()
        if exc is None:
            return
        payload = {"official_imu_static_ready": False, "error": f"{type(exc).__name__}: {exc}"}
    print("CPU_PROVIDER_IMU_PROBE=" + json.dumps(payload, ensure_ascii=False), flush=True)
    try:
        omni.kit.app.get_app().post_uncancellable_quit(15)
    except Exception:
        pass


task = asyncio.ensure_future(main())
task.add_done_callback(report_uncaught)
