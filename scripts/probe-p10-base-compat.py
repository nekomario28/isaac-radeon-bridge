#!/usr/bin/env python3
import asyncio
import json
import math
import statistics
import time

import carb
import omni.kit.app
import omni.usd

PROVIDER = "isaac.radeon.primdata.cpu"
PRIMS = "isaacsim.core.experimental.prims"
SENSORS = "isaacsim.sensors.experimental.physics"
SETTING = "/exts/isaacsim.core.experimental.prims/prim_data_reader_provider_extension"

JOINT_ROOT = "/World/JointRobot"
JOINT_BASE = JOINT_ROOT + "/Base"
JOINT_LINK = JOINT_ROOT + "/Link"
JOINT_PATH = JOINT_ROOT + "/RevoluteJoint"

EFFORT_ROOT = "/World/EffortRobot"
EFFORT_BASE = EFFORT_ROOT + "/Base"
EFFORT_ARM = EFFORT_ROOT + "/Arm"
EFFORT_JOINT = EFFORT_ROOT + "/RevoluteJoint"
EXPECTED_TORQUE = 2.0 * 9.81 * 1.0
MAX_EFFORT_SPREAD = 1.0

CONTACT_BODY = "/World/ContactBody"
CONTACT_SENSOR = CONTACT_BODY + "/Contact"
CONTACT_FLOOR = "/World/ContactFloor"

IMU_BODY = "/World/ImuBody"
IMU_SENSOR = IMU_BODY + "/Imu"

RAY_BODY = "/World/RayBody"
RAY_SENSOR = RAY_BODY + "/Raycast"
RAY_TARGET = "/World/RayTarget"


async def frames(app, count):
    for _ in range(count):
        await app.next_update_async()


def finite(values):
    return all(math.isfinite(float(v)) for v in values)


def vec_norm(values):
    return math.sqrt(sum(float(v) * float(v) for v in values))


async def wait_ready(app, timeout_s=60.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if app.is_app_ready():
            return True
        await app.next_update_async()
    return bool(app.is_app_ready())


async def main():
    app = omni.kit.app.get_app()
    manager = app.get_extension_manager()
    settings = carb.settings.get_settings()

    out = {
        "app_ready": False,
        "renderer_is_pxr": False,
        "storm_selected": False,
        "base_ready": False,
        "provider_enabled": False,
        "prims_enabled": False,
        "sensors_enabled": False,
        "provider_ready": False,
        "scene_authored": False,
        "world_anchor_frames_authored": False,
        "simulation_context_imported": False,
        "simulation_context_initialized": False,
        "simulation_context_backend": None,
        "simulation_context_device": None,
        "simulation_context_ready": False,
        "simulation_context_step_start": None,
        "simulation_context_step_end": None,
        "simulation_context_stepped": False,
        "sensor_created": {
            "raycast": False,
            "imu": False,
            "contact": False,
            "joint_state": False,
            "effort": False,
        },
        "sensors": {
            "raycast": False,
            "imu": False,
            "contact": False,
            "joint_state": False,
            "effort": False,
        },
        "p10_ready": False,
    }

    sim = None
    sensor_handles = []
    imu_rotate = None

    ray_if = imu_if = contact_if = joint_if = effort_if = None

    try:
        out["app_ready"] = await wait_ready(app)
        renderer_enabled = settings.get("/renderer/enabled")
        pxr_rendermode = settings.get("/pxr/rendermode")
        out["renderer_enabled"] = renderer_enabled
        out["pxr_rendermode"] = pxr_rendermode
        out["renderer_is_pxr"] = "pxr" in str(renderer_enabled).lower()
        out["storm_selected"] = str(pxr_rendermode) == "HdStormRendererPlugin"
        out["base_ready"] = bool(
            out["app_ready"] and out["renderer_is_pxr"] and out["storm_selected"]
        )

        settings.set(SETTING, PROVIDER)
        out["provider_enabled"] = bool(manager.set_extension_enabled_immediate(PROVIDER, True))
        out["prims_enabled"] = bool(manager.set_extension_enabled_immediate(PRIMS, True))
        out["sensors_enabled"] = bool(manager.set_extension_enabled_immediate(SENSORS, True))
        out["provider_ready"] = bool(
            out["provider_enabled"] and out["prims_enabled"] and out["sensors_enabled"]
        )
        if not out["provider_ready"]:
            raise RuntimeError("failed to enable CPU provider/prims/physics sensors")

        import omni.isaac.IsaacSensorSchema as IsaacSensorSchema
        from pxr import Gf, UsdGeom, UsdPhysics, Vt
        from isaacsim.sensors.experimental.physics import _physics_sensors
        from isaacsim.core.api.simulation_context import SimulationContext

        out["simulation_context_imported"] = True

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
        UsdGeom.Xform.Define(stage, "/World")
        physics_scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
        physics_scene.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
        physics_scene.CreateGravityMagnitudeAttr(9.81)

        # JointState articulation: anchored base, one driven revolute DOF.
        joint_root = UsdGeom.Xform.Define(stage, JOINT_ROOT)
        UsdPhysics.ArticulationRootAPI.Apply(joint_root.GetPrim())

        joint_base = UsdGeom.Xform.Define(stage, JOINT_BASE)
        joint_base.AddTranslateOp().Set(Gf.Vec3d(-3.0, 0.0, 1.0))
        UsdPhysics.RigidBodyAPI.Apply(joint_base.GetPrim())
        UsdPhysics.MassAPI.Apply(joint_base.GetPrim()).CreateMassAttr(2.0)
        joint_base_geom = UsdGeom.Cube.Define(stage, JOINT_BASE + "/Geom")
        joint_base_geom.CreateSizeAttr(1.0)
        joint_base_geom.AddScaleOp().Set(Gf.Vec3f(0.4, 0.4, 0.4))
        UsdPhysics.CollisionAPI.Apply(joint_base_geom.GetPrim())
        joint_fixed = UsdPhysics.FixedJoint.Define(stage, JOINT_ROOT + "/WorldFixed")
        joint_fixed.CreateBody1Rel().SetTargets([joint_base.GetPath()])
        # With body0 unset, localPos0 is the world-side joint frame. Match it
        # to the authored base world pose so the constraint does not teleport
        # this isolated articulation to the world origin when physics starts.
        joint_fixed.CreateLocalPos0Attr(Gf.Vec3f(-3.0, 0.0, 1.0))
        joint_fixed.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))

        joint_link = UsdGeom.Xform.Define(stage, JOINT_LINK)
        joint_link.AddTranslateOp().Set(Gf.Vec3d(-2.6, 0.0, 1.0))
        UsdPhysics.RigidBodyAPI.Apply(joint_link.GetPrim())
        UsdPhysics.MassAPI.Apply(joint_link.GetPrim()).CreateMassAttr(1.0)
        joint_link_geom = UsdGeom.Cube.Define(stage, JOINT_LINK + "/Geom")
        joint_link_geom.CreateSizeAttr(1.0)
        joint_link_geom.AddScaleOp().Set(Gf.Vec3f(0.4, 0.4, 0.4))
        UsdPhysics.CollisionAPI.Apply(joint_link_geom.GetPrim())

        joint = UsdPhysics.RevoluteJoint.Define(stage, JOINT_PATH)
        joint.CreateBody0Rel().SetTargets([joint_base.GetPath()])
        joint.CreateBody1Rel().SetTargets([joint_link.GetPath()])
        joint.CreateAxisAttr(UsdPhysics.Tokens.y)
        joint.CreateLocalPos0Attr(Gf.Vec3f(0.2, 0.0, 0.0))
        joint.CreateLocalPos1Attr(Gf.Vec3f(-0.2, 0.0, 0.0))
        joint.CreateLowerLimitAttr(-90.0)
        joint.CreateUpperLimitAttr(90.0)
        joint_drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
        joint_drive.CreateTypeAttr("force")
        joint_drive.CreateTargetPositionAttr(30.0)
        joint_drive.CreateStiffnessAttr(5000.0)
        joint_drive.CreateDampingAttr(500.0)
        joint_drive.CreateMaxForceAttr(10000.0)

        # Effort reference articulation: 2 kg arm, 1 m COM lever, horizontal.
        effort_root = UsdGeom.Xform.Define(stage, EFFORT_ROOT)
        UsdPhysics.ArticulationRootAPI.Apply(effort_root.GetPrim())

        effort_base = UsdGeom.Xform.Define(stage, EFFORT_BASE)
        effort_base.AddTranslateOp().Set(Gf.Vec3d(2.0, 0.0, 1.0))
        UsdPhysics.RigidBodyAPI.Apply(effort_base.GetPrim())
        UsdPhysics.MassAPI.Apply(effort_base.GetPrim()).CreateMassAttr(10.0)
        effort_base_geom = UsdGeom.Cube.Define(stage, EFFORT_BASE + "/Geom")
        effort_base_geom.CreateSizeAttr(1.0)
        effort_base_geom.AddScaleOp().Set(Gf.Vec3f(0.2, 0.2, 0.2))
        UsdPhysics.CollisionAPI.Apply(effort_base_geom.GetPrim())
        effort_fixed = UsdPhysics.FixedJoint.Define(stage, EFFORT_ROOT + "/WorldFixed")
        effort_fixed.CreateBody1Rel().SetTargets([effort_base.GetPath()])
        effort_fixed.CreateLocalPos0Attr(Gf.Vec3f(2.0, 0.0, 1.0))
        effort_fixed.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
        out["world_anchor_frames_authored"] = True

        effort_arm = UsdGeom.Xform.Define(stage, EFFORT_ARM)
        effort_arm.AddTranslateOp().Set(Gf.Vec3d(3.0, 0.0, 1.0))
        UsdPhysics.RigidBodyAPI.Apply(effort_arm.GetPrim())
        UsdPhysics.MassAPI.Apply(effort_arm.GetPrim()).CreateMassAttr(2.0)
        effort_arm_geom = UsdGeom.Cube.Define(stage, EFFORT_ARM + "/Geom")
        effort_arm_geom.CreateSizeAttr(1.0)
        effort_arm_geom.AddScaleOp().Set(Gf.Vec3f(2.0, 0.2, 0.2))
        UsdPhysics.CollisionAPI.Apply(effort_arm_geom.GetPrim())

        effort_joint = UsdPhysics.RevoluteJoint.Define(stage, EFFORT_JOINT)
        effort_joint.CreateBody0Rel().SetTargets([effort_base.GetPath()])
        effort_joint.CreateBody1Rel().SetTargets([effort_arm.GetPath()])
        effort_joint.CreateAxisAttr(UsdPhysics.Tokens.y)
        effort_joint.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, 0.0))
        effort_joint.CreateLocalPos1Attr(Gf.Vec3f(-1.0, 0.0, 0.0))
        effort_joint.CreateLowerLimitAttr(-45.0)
        effort_joint.CreateUpperLimitAttr(45.0)
        effort_drive = UsdPhysics.DriveAPI.Apply(effort_joint.GetPrim(), "angular")
        effort_drive.CreateTypeAttr("force")
        effort_drive.CreateTargetPositionAttr(0.0)
        effort_drive.CreateStiffnessAttr(100000.0)
        effort_drive.CreateDampingAttr(10000.0)
        effort_drive.CreateMaxForceAttr(1000.0)

        # Contact pair isolated away from both articulations.
        contact_floor = UsdGeom.Cube.Define(stage, CONTACT_FLOOR)
        contact_floor.CreateSizeAttr(1.0)
        contact_floor.AddTranslateOp().Set(Gf.Vec3d(6.0, 0.0, -0.25))
        contact_floor.AddScaleOp().Set(Gf.Vec3f(4.0, 4.0, 0.5))
        UsdPhysics.CollisionAPI.Apply(contact_floor.GetPrim())

        contact_body = UsdGeom.Cube.Define(stage, CONTACT_BODY)
        contact_body.CreateSizeAttr(1.0)
        contact_body.AddTranslateOp().Set(Gf.Vec3d(6.0, 0.0, 2.0))
        UsdPhysics.RigidBodyAPI.Apply(contact_body.GetPrim())
        UsdPhysics.CollisionAPI.Apply(contact_body.GetPrim())
        UsdPhysics.MassAPI.Apply(contact_body.GetPrim()).CreateMassAttr(1.0)
        contact_sensor = IsaacSensorSchema.IsaacContactSensor.Define(stage, CONTACT_SENSOR)
        contact_sensor.CreateEnabledAttr(True)
        contact_sensor.CreateThresholdAttr(Gf.Vec2f(0.0, 100000.0))
        contact_sensor.CreateRadiusAttr(-1.0)

        # Kinematic IMU body driven around Z during the same physics run.
        imu_body = UsdGeom.Xform.Define(stage, IMU_BODY)
        imu_body.AddTranslateOp().Set(Gf.Vec3d(0.0, 5.0, 1.0))
        imu_rigid = UsdPhysics.RigidBodyAPI.Apply(imu_body.GetPrim())
        imu_rigid.CreateRigidBodyEnabledAttr(True)
        imu_rigid.CreateKinematicEnabledAttr(True)
        imu_rotate = imu_body.AddRotateZOp()
        imu_rotate.Set(0.0)
        imu_sensor = IsaacSensorSchema.IsaacImuSensor.Define(stage, IMU_SENSOR)
        imu_sensor.CreateEnabledAttr(True)
        imu_sensor.CreateLinearAccelerationFilterWidthAttr(1)
        imu_sensor.CreateAngularVelocityFilterWidthAttr(1)
        imu_sensor.CreateOrientationFilterWidthAttr(1)

        # One-ray deterministic target at 4 m depth in world +X.
        ray_body = UsdGeom.Xform.Define(stage, RAY_BODY)
        ray_body.AddTranslateOp().Set(Gf.Vec3d(-6.0, 5.0, 1.0))
        ray_rigid = UsdPhysics.RigidBodyAPI.Apply(ray_body.GetPrim())
        ray_rigid.CreateKinematicEnabledAttr(True)
        ray_sensor = IsaacSensorSchema.IsaacRaycastSensor.Define(stage, RAY_SENSOR)
        ray_sensor.CreateEnabledAttr(True)
        ray_sensor.CreateNumRaysAttr(1)
        ray_sensor.CreateMinRangeAttr(0.1)
        ray_sensor.CreateMaxRangeAttr(10.0)
        ray_sensor.CreateRayOriginsAttr(Vt.Vec3fArray([(0.0, 0.0, 0.0)]))
        ray_sensor.CreateRayDirectionsAttr(Vt.Vec3fArray([(1.0, 0.0, 0.0)]))
        ray_sensor.CreateRayTimeOffsetsAttr(Vt.FloatArray([]))
        ray_sensor.CreateOutputFrameOfReferenceAttr("WORLD")
        ray_sensor.CreateReportHitPrimPathsAttr(True)
        ray_target = UsdGeom.Cube.Define(stage, RAY_TARGET)
        ray_target.CreateSizeAttr(2.0)
        ray_target.AddTranslateOp().Set(Gf.Vec3d(-1.0, 5.0, 1.0))
        UsdPhysics.CollisionAPI.Apply(ray_target.GetPrim())

        out["scene_authored"] = True

        # Acquire all official sensor interfaces before physics resumes.
        ray_if = _physics_sensors.acquire_raycast_sensor_interface()
        imu_if = _physics_sensors.acquire_imu_sensor_interface()
        contact_if = _physics_sensors.acquire_contact_sensor_interface()
        joint_if = _physics_sensors.acquire_joint_state_sensor_interface()
        effort_if = _physics_sensors.acquire_effort_sensor_interface()
        sensor_handles = [
            (ray_if, _physics_sensors.release_raycast_sensor_interface),
            (imu_if, _physics_sensors.release_imu_sensor_interface),
            (contact_if, _physics_sensors.release_contact_sensor_interface),
            (joint_if, _physics_sensors.release_joint_state_sensor_interface),
            (effort_if, _physics_sensors.release_effort_sensor_interface),
        ]
        if not all(handle is not None for handle, _ in sensor_handles):
            raise RuntimeError("one or more official physics sensor interfaces unavailable")

        # P10 deliberately exercises the full Isaac Base SimulationContext.
        SimulationContext.clear_instance()
        sim = SimulationContext(
            physics_dt=1.0 / 60.0,
            rendering_dt=1.0 / 60.0,
            stage_units_in_meters=1.0,
            physics_prim_path="/World/PhysicsScene",
            backend="numpy",
            device="cpu",
            stage=stage,
        )
        await sim.initialize_simulation_context_async()
        out["simulation_context_initialized"] = True
        out["simulation_context_backend"] = str(sim.backend)
        out["simulation_context_device"] = str(sim.device)
        out["simulation_context_ready"] = bool(
            out["simulation_context_imported"]
            and out["simulation_context_initialized"]
            and str(sim.backend).lower() == "numpy"
            and "cpu" in str(sim.device).lower()
        )
        out["simulation_context_step_start"] = int(sim.current_time_step_index)

        await sim.play_async()
        await frames(app, 12)

        out["sensor_created"]["raycast"] = bool(ray_if.create_sensor(RAY_SENSOR))
        out["sensor_created"]["imu"] = bool(imu_if.create_sensor(IMU_SENSOR))
        out["sensor_created"]["contact"] = bool(contact_if.create_sensor(CONTACT_SENSOR))
        out["sensor_created"]["joint_state"] = bool(joint_if.create_sensor(JOINT_ROOT))
        out["sensor_created"]["effort"] = bool(effort_if.create_sensor(EFFORT_JOINT))
        if not all(out["sensor_created"].values()):
            raise RuntimeError("one or more official sensors failed create_sensor")

        imu_baseline_qz = None
        imu_valid = 0
        imu_max_wz = 0.0
        imu_orientation_changed = False

        contact_valid = 0
        contact_in_contact = 0
        contact_max_force = 0.0
        contact_max_raw = 0
        contact_max_impulse = 0.0
        contact_finite = True
        contact_pairs = set()

        effort_values = []
        joint_snapshot = None

        for i in range(180):
            if i < 30:
                imu_rotate.Set(float((i + 1) * 3.0))

            await app.next_update_async()

            if i < 30:
                imu_reading = imu_if.get_sensor_reading(IMU_SENSOR, False)
                if imu_reading.is_valid:
                    wz = float(imu_reading.angular_velocity_z)
                    qz = float(imu_reading.orientation_z)
                    if imu_baseline_qz is None:
                        imu_baseline_qz = qz
                    imu_valid += 1
                    if math.isfinite(wz):
                        imu_max_wz = max(imu_max_wz, abs(wz))
                    if imu_baseline_qz is not None and abs(qz - imu_baseline_qz) > 1e-3:
                        imu_orientation_changed = True

            contact_reading = contact_if.get_sensor_reading(CONTACT_SENSOR)
            if bool(contact_reading.is_valid):
                contact_valid += 1
            if bool(contact_reading.in_contact):
                contact_in_contact += 1
                contact_max_force = max(contact_max_force, float(contact_reading.value))

            raw = contact_if.get_raw_contacts(CONTACT_SENSOR)
            contact_max_raw = max(contact_max_raw, len(raw))
            for item in raw:
                b0 = int(item["body0"])
                b1 = int(item["body1"])
                contact_pairs.add(tuple(sorted((b0, b1))))
                impulse = item["impulse"]
                impulse_values = [float(impulse["x"]), float(impulse["y"]), float(impulse["z"])]
                contact_finite = bool(contact_finite and finite(impulse_values))
                contact_max_impulse = max(contact_max_impulse, vec_norm(impulse_values))

            if i >= 60:
                effort_reading = effort_if.get_sensor_reading(EFFORT_JOINT)
                if effort_reading.is_valid:
                    effort_values.append(float(effort_reading.value))

            if i in (90, 120, 150, 179):
                reading = joint_if.get_sensor_reading(JOINT_ROOT)
                if reading.is_valid:
                    joint_snapshot = reading

        out["simulation_context_step_end"] = int(sim.current_time_step_index)
        out["simulation_context_stepped"] = bool(
            out["simulation_context_step_end"] > out["simulation_context_step_start"]
        )

        # IMU verdict.
        out["imu"] = {
            "valid_readings": imu_valid,
            "max_abs_angular_velocity_z": imu_max_wz,
            "orientation_changed": imu_orientation_changed,
        }
        out["sensors"]["imu"] = bool(
            imu_valid >= 5
            and math.isfinite(imu_max_wz)
            and imu_max_wz > 0.05
            and imu_orientation_changed
        )

        # Contact verdict.
        out["contact"] = {
            "valid_readings": contact_valid,
            "in_contact_readings": contact_in_contact,
            "max_force": contact_max_force,
            "max_raw_contacts": contact_max_raw,
            "unique_pair_count": len(contact_pairs),
            "max_impulse_norm": contact_max_impulse,
            "finite_raw_impulses": contact_finite,
        }
        out["sensors"]["contact"] = bool(
            contact_valid >= 1
            and contact_in_contact >= 1
            and math.isfinite(contact_max_force)
            and contact_max_force > 0.0
            and contact_max_raw >= 1
            and len(contact_pairs) == 1
            and contact_finite
            and math.isfinite(contact_max_impulse)
            and contact_max_impulse > 0.0
        )

        # JointState verdict.
        if joint_snapshot is not None:
            names = list(joint_snapshot.dof_names)
            positions = [float(v) for v in joint_snapshot.positions]
            velocities = [float(v) for v in joint_snapshot.velocities]
            efforts = [float(v) for v in joint_snapshot.efforts]
            dof_types = [int(v) for v in joint_snapshot.dof_types]
            out["joint_state"] = {
                "time": float(joint_snapshot.time),
                "dof_count": int(joint_snapshot.dof_count),
                "dof_names": names,
                "positions": positions,
                "velocities": velocities,
                "efforts": efforts,
                "dof_types": dof_types,
                "stage_meters_per_unit": float(joint_snapshot.stage_meters_per_unit),
            }
            out["sensors"]["joint_state"] = bool(
                int(joint_snapshot.dof_count) == 1
                and names == ["RevoluteJoint"]
                and dof_types == [0]
                and len(positions) == len(velocities) == len(efforts) == 1
                and finite(positions + velocities + efforts)
                and positions
                and abs(positions[0]) >= 0.05
                and abs(float(joint_snapshot.stage_meters_per_unit) - 1.0) <= 1e-5
            )

        # Effort verdict: expected magnitude and full-window stability.
        if effort_values:
            abs_values = [abs(v) for v in effort_values]
            median_abs = float(statistics.median(abs_values))
            spread_abs = float(max(abs_values) - min(abs_values))
            out["effort"] = {
                "valid_count": len(effort_values),
                "median_abs": median_abs,
                "spread_abs": spread_abs,
                "expected_abs": EXPECTED_TORQUE,
                "min": float(min(effort_values)),
                "max": float(max(effort_values)),
            }
            out["sensors"]["effort"] = bool(
                len(effort_values) >= 20
                and finite(effort_values)
                and abs(median_abs - EXPECTED_TORQUE) <= 5.0
                and spread_abs <= MAX_EFFORT_SPREAD
            )

        # Raycast verdict.
        ray_reading = ray_if.get_sensor_reading(RAY_SENSOR)
        ray_depth = None
        if ray_reading.is_valid and int(ray_reading.ray_count) == 1 and len(ray_reading.depths) == 1:
            ray_depth = float(ray_reading.depths[0])
        out["raycast"] = {
            "is_valid": bool(ray_reading.is_valid),
            "ray_count": int(ray_reading.ray_count),
            "depth": ray_depth,
        }
        out["sensors"]["raycast"] = bool(
            ray_reading.is_valid
            and int(ray_reading.ray_count) == 1
            and ray_depth is not None
            and math.isfinite(ray_depth)
            and abs(ray_depth - 4.0) <= 0.25
        )

    except BaseException as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if sim is not None:
            try:
                await sim.stop_async()
            except Exception as exc:
                out["simulation_stop_error"] = f"{type(exc).__name__}: {exc}"
        for handle, release in sensor_handles:
            if handle is not None:
                try:
                    release(handle)
                except Exception as exc:
                    out.setdefault("release_errors", []).append(f"{type(exc).__name__}: {exc}")

    out["p10_ready"] = bool(
        out["base_ready"]
        and out["provider_ready"]
        and out["scene_authored"]
        and out["world_anchor_frames_authored"]
        and out["simulation_context_ready"]
        and out["simulation_context_stepped"]
        and all(out["sensor_created"].values())
        and all(out["sensors"].values())
        and not out.get("release_errors")
    )

    print("P10_BASE_PHYSICS_PROBE=" + json.dumps(out, ensure_ascii=False, default=str), flush=True)
    app.post_uncancellable_quit(0 if out["p10_ready"] else 20)


def report_uncaught(task):
    if task.cancelled():
        payload = {"p10_ready": False, "error": "CancelledError: P10 probe cancelled"}
    else:
        exc = task.exception()
        if exc is None:
            return
        payload = {"p10_ready": False, "error": f"{type(exc).__name__}: {exc}"}
    print("P10_BASE_PHYSICS_PROBE=" + json.dumps(payload, ensure_ascii=False), flush=True)
    try:
        omni.kit.app.get_app().post_uncancellable_quit(20)
    except Exception:
        pass


task = asyncio.ensure_future(main())
task.add_done_callback(report_uncaught)
