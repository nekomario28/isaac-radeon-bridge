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
SENSOR_PATH = BODY_PATH + "/Contact"
FLOOR_PATH = "/World/Floor"


async def frame(app):
    await app.next_update_async()


async def frames(app, count):
    for _ in range(count):
        await frame(app)


def finite3(v):
    return all(math.isfinite(float(x)) for x in v)


def vec_norm(v):
    return math.sqrt(sum(float(x) * float(x) for x in v))


def raw_summary(raw):
    pairs = set()
    max_impulse = 0.0
    finite = True
    examples = []
    for item in raw:
        b0 = int(item["body0"])
        b1 = int(item["body1"])
        pairs.add(tuple(sorted((b0, b1))))
        impulse_dict = item["impulse"]
        impulse = [float(impulse_dict["x"]), float(impulse_dict["y"]), float(impulse_dict["z"])]
        finite = finite and finite3(impulse)
        max_impulse = max(max_impulse, vec_norm(impulse))
        if len(examples) < 4:
            examples.append({
                "body0": b0,
                "body1": b1,
                "position": dict(item["position"]),
                "normal": dict(item["normal"]),
                "impulse": dict(item["impulse"]),
                "time": float(item["time"]),
                "dt": float(item["dt"]),
            })
    return {
        "count": len(raw),
        "unique_pair_count": len(pairs),
        "finite_impulses": finite,
        "max_impulse_norm": max_impulse,
        "examples": examples,
    }


async def main():
    app = omni.kit.app.get_app()
    out = {
        "provider_enabled": False,
        "prims_enabled": False,
        "sensors_enabled": False,
        "scene_authored": False,
        "timeline_played_before_create": False,
        "create_sensor": False,
        "valid_readings": 0,
        "in_contact_readings": 0,
        "max_force": 0.0,
        "max_raw_contacts": 0,
        "unique_pair_count": 0,
        "max_impulse_norm": 0.0,
        "finite_raw_impulses": True,
        "official_contact_static_ready": False,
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
        scene.CreateGravityMagnitudeAttr(9.80665)

        floor = UsdGeom.Cube.Define(stage, FLOOR_PATH)
        floor.CreateSizeAttr(10.0)
        floor.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -0.5))
        UsdPhysics.CollisionAPI.Apply(floor.GetPrim())

        body = UsdGeom.Cube.Define(stage, BODY_PATH)
        body.CreateSizeAttr(1.0)
        body.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 2.0))
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        UsdPhysics.CollisionAPI.Apply(body.GetPrim())
        UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(1.0)

        sensor = IsaacSensorSchema.IsaacContactSensor.Define(stage, SENSOR_PATH)
        sensor.CreateEnabledAttr(True)
        sensor.CreateThresholdAttr(Gf.Vec2f(0.0, 100000.0))
        sensor.CreateRadiusAttr(-1.0)
        out["scene_authored"] = True

        iface = _physics_sensors.acquire_contact_sensor_interface()
        release_iface = _physics_sensors.release_contact_sensor_interface
        if iface is None:
            raise RuntimeError("IContactSensor acquire returned None")

        # ContactSensorImpl initializes stage/reader state on physics eResumed,
        # like the already-GREEN IMU and Raycast paths. Start physics while the
        # body is still well above the floor, then create the sensor/reporting
        # API before the first impact.
        timeline.play()
        out["timeline_played_before_create"] = True
        await frames(app, 12)

        out["create_sensor"] = bool(iface.create_sensor(SENSOR_PATH))
        if not out["create_sensor"]:
            raise RuntimeError("IContactSensor.create_sensor returned false after physics resume")

        best_raw = None
        observed_pairs = set()
        for _ in range(180):
            await frame(app)
            reading = iface.get_sensor_reading(SENSOR_PATH)
            if bool(reading.is_valid):
                out["valid_readings"] += 1
            if bool(reading.in_contact):
                out["in_contact_readings"] += 1
                out["max_force"] = max(out["max_force"], float(reading.value))

            raw = iface.get_raw_contacts(SENSOR_PATH)
            summary = raw_summary(raw)
            out["max_raw_contacts"] = max(out["max_raw_contacts"], summary["count"])
            out["max_impulse_norm"] = max(out["max_impulse_norm"], summary["max_impulse_norm"])
            out["finite_raw_impulses"] = bool(out["finite_raw_impulses"] and summary["finite_impulses"])
            for item in raw:
                observed_pairs.add(tuple(sorted((int(item["body0"]), int(item["body1"])))))
            if best_raw is None or summary["max_impulse_norm"] > best_raw["max_impulse_norm"]:
                best_raw = summary

            # We deliberately keep sampling after first contact so the reading
            # must survive into a steady resting-contact phase, not only a
            # single transient impact callback.
            if out["in_contact_readings"] >= 8 and out["max_raw_contacts"] >= 1:
                await frames(app, 12)
                break

        out["unique_pair_count"] = len(observed_pairs)
        out["best_raw"] = best_raw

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

    out["official_contact_static_ready"] = bool(
        out["provider_enabled"]
        and out["prims_enabled"]
        and out["sensors_enabled"]
        and out["scene_authored"]
        and out["timeline_played_before_create"]
        and out["create_sensor"]
        and out["valid_readings"] >= 1
        and out["in_contact_readings"] >= 1
        and math.isfinite(out["max_force"])
        and out["max_force"] > 0.0
        and out["max_raw_contacts"] >= 1
        and out["unique_pair_count"] == 1
        and out["finite_raw_impulses"]
        and math.isfinite(out["max_impulse_norm"])
        and out["max_impulse_norm"] > 0.0
        and not out.get("release_error")
    )

    print("CPU_PROVIDER_CONTACT_PROBE=" + json.dumps(out, ensure_ascii=False, default=str), flush=True)
    app.post_uncancellable_quit(0 if out["official_contact_static_ready"] else 17)


def report_uncaught(task):
    if task.cancelled():
        payload = {"official_contact_static_ready": False, "error": "CancelledError: probe task cancelled"}
    else:
        exc = task.exception()
        if exc is None:
            return
        payload = {"official_contact_static_ready": False, "error": f"{type(exc).__name__}: {exc}"}
    print("CPU_PROVIDER_CONTACT_PROBE=" + json.dumps(payload, ensure_ascii=False), flush=True)
    try:
        omni.kit.app.get_app().post_uncancellable_quit(17)
    except Exception:
        pass


task = asyncio.ensure_future(main())
task.add_done_callback(report_uncaught)
