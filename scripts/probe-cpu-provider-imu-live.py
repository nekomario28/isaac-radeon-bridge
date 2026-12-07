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
SENSOR_PATH = "/World/Body/Imu"


async def frames(app, count):
    for _ in range(count):
        await app.next_update_async()


async def main():
    app = omni.kit.app.get_app()
    manager = app.get_extension_manager()
    settings = carb.settings.get_settings()
    timeline = omni.timeline.get_timeline_interface()

    out = {
        "provider_enabled": False,
        "prims_enabled": False,
        "sensors_enabled": False,
        "scene_authored": False,
        "create_sensor": False,
        "valid_readings": 0,
        "max_abs_angular_velocity_z": 0.0,
        "orientation_changed": False,
        "finite_angular_velocity": False,
        "official_imu_live_ready": False,
    }

    iface = None
    release_iface = None
    try:
        settings.set(SETTING, PROVIDER)
        out["provider_enabled"] = bool(manager.set_extension_enabled_immediate(PROVIDER, True))
        out["prims_enabled"] = bool(manager.set_extension_enabled_immediate(PRIMS, True))
        out["sensors_enabled"] = bool(manager.set_extension_enabled_immediate(SENSORS, True))
        if not all((out["provider_enabled"], out["prims_enabled"], out["sensors_enabled"])):
            raise RuntimeError("failed to enable provider/prims/experimental physics sensors")

        import omni.isaac.IsaacSensorSchema as IsaacSensorSchema
        from pxr import Gf, UsdGeom, UsdPhysics
        from isaacsim.sensors.experimental.physics import _physics_sensors

        ctx = omni.usd.get_context()
        created, err = await ctx.new_stage_async()
        if not created:
            raise RuntimeError(f"new_stage_async failed: {err}")
        stage = ctx.get_stage()
        if stage is None:
            raise RuntimeError("USD stage unavailable")

        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.Xform.Define(stage, "/World")

        scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
        scene.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
        scene.CreateGravityMagnitudeAttr(0.0)

        body = UsdGeom.Xform.Define(stage, BODY_PATH)
        rigid = UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        rigid.CreateRigidBodyEnabledAttr(True)
        rigid.CreateKinematicEnabledAttr(True)
        rotate = body.AddRotateZOp()
        rotate.Set(0.0)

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

        timeline.play()
        await frames(app, 12)

        out["create_sensor"] = bool(iface.create_sensor(SENSOR_PATH))
        if not out["create_sensor"]:
            raise RuntimeError("IImuSensor.create_sensor returned false")

        # Establish a valid baseline orientation before driving the body.
        baseline_qz = None
        for _ in range(8):
            await frames(app, 1)
            reading = iface.get_sensor_reading(SENSOR_PATH, False)
            if reading.is_valid:
                baseline_qz = float(reading.orientation_z)
                break
        if baseline_qz is None:
            baseline_qz = 0.0

        samples = []
        for i in range(1, 31):
            # Three degrees per physics frame is deliberately large enough to
            # distinguish a working velocity path from numerical noise.
            rotate.Set(float(i * 3.0))
            await frames(app, 1)
            reading = iface.get_sensor_reading(SENSOR_PATH, False)
            if not reading.is_valid:
                continue

            wz = float(reading.angular_velocity_z)
            qz = float(reading.orientation_z)
            out["valid_readings"] += 1
            if math.isfinite(wz):
                out["max_abs_angular_velocity_z"] = max(
                    out["max_abs_angular_velocity_z"], abs(wz)
                )
            if abs(qz - baseline_qz) > 1e-3:
                out["orientation_changed"] = True

            samples.append({
                "time": float(reading.time),
                "wz": wz,
                "qw": float(reading.orientation_w),
                "qz": qz,
                "ax": float(reading.linear_acceleration_x),
                "ay": float(reading.linear_acceleration_y),
                "az": float(reading.linear_acceleration_z),
            })

        out["samples_tail"] = samples[-8:]

    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            timeline.stop()
        except Exception:
            pass
        if iface is not None and release_iface is not None:
            try:
                release_iface(iface)
            except Exception as exc:
                out["release_error"] = f"{type(exc).__name__}: {exc}"

    out["finite_angular_velocity"] = math.isfinite(out["max_abs_angular_velocity_z"])
    out["official_imu_live_ready"] = bool(
        out["provider_enabled"]
        and out["prims_enabled"]
        and out["sensors_enabled"]
        and out["scene_authored"]
        and out["create_sensor"]
        and out["valid_readings"] >= 5
        and out["finite_angular_velocity"]
        and out["max_abs_angular_velocity_z"] > 0.05
        and out["orientation_changed"]
        and not out.get("release_error")
    )

    print(
        "CPU_PROVIDER_IMU_LIVE_PROBE="
        + json.dumps(out, ensure_ascii=False, default=str),
        flush=True,
    )
    app.post_uncancellable_quit(0 if out["official_imu_live_ready"] else 8)


asyncio.ensure_future(main())
