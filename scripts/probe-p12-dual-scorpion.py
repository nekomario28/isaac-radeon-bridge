#!/usr/bin/env python3
import asyncio
import json
import math
import os
import time
from pathlib import Path

import carb
import omni.kit.app
import omni.usd

PROVIDER = "isaac.radeon.primdata.cpu"
PRIMS = "isaacsim.core.experimental.prims"
SENSORS = "isaacsim.sensors.experimental.physics"
SETTING = "/exts/isaacsim.core.experimental.prims/prim_data_reader_provider_extension"
EXPECTED_UPSTREAM_SHA = "82956e251d97201d0ac46a3f84cbb532d96d13b8"
EXPECTED_DOFS = ["joint0", "joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper"]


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


def find_named_prim(stage, name):
    for prim in stage.Traverse():
        if prim.GetName() == name:
            return prim
    return None


async def main():
    app = omni.kit.app.get_app()
    manager = app.get_extension_manager()
    settings = carb.settings.get_settings()
    source_urdf = Path(os.environ.get("DUAL_SCORPION_LEFT_PROXY_URDF", ""))
    output_dir = Path(os.environ.get("P12_IMPORT_OUTPUT_DIR", "results/p12/imported"))
    upstream_sha = os.environ.get("DUAL_SCORPION_UPSTREAM_SHA", "")

    out = {
        "app_ready": False,
        "base_ready": False,
        "rx7800xt_expected_pin": os.environ.get("MESA_VK_DEVICE_SELECT") == "1002:747e!",
        "upstream_sha": upstream_sha,
        "upstream_pinned": upstream_sha == EXPECTED_UPSTREAM_SHA,
        "proxy_urdf_exists": source_urdf.is_file(),
        "proxy_dynamics": "EXPLICIT_NONPHYSICAL_SMOKE",
        "urdf_importer_enabled": False,
        "urdf_imported": False,
        "imported_usd": None,
        "provider_ready": False,
        "articulation_root": None,
        "joint_contract_ok": False,
        "joint_prim_names": [],
        "joint_prim_paths": {},
        "link_contract_ok": False,
        "simulation_context_ready": False,
        "simulation_context_stepped": False,
        "sensor_warmup_frames": 12,
        "simulation_step_at_sensor_create": None,
        "command_joint": "joint3",
        "command_target_degrees": 30.0,
        "command_effective": False,
        "effort_sensor_source_joint_path": None,
        "effort_sensor_binding_path": None,
        "effort_sensor_binding_mode": None,
        "effort_sensor_alias_created": False,
        "effort_sensor_binding_contract_ok": False,
        "sensor_created": {"joint_state": False, "effort": False, "imu": False, "contact": False},
        "sensors": {"joint_state": False, "effort": False, "imu": False, "contact": False},
        "p12_ready": False,
    }

    sim = None
    sensor_handles = []

    try:
        out["app_ready"] = await wait_ready(app)
        renderer_enabled = settings.get("/renderer/enabled")
        render_mode = settings.get("/pxr/rendermode")
        out["renderer_enabled"] = renderer_enabled
        out["pxr_rendermode"] = render_mode
        out["base_ready"] = bool(
            out["app_ready"]
            and "pxr" in str(renderer_enabled).lower()
            and str(render_mode) == "HdStormRendererPlugin"
        )
        if not out["proxy_urdf_exists"] or not out["upstream_pinned"]:
            raise RuntimeError("pinned Dual Scorpion proxy URDF unavailable")

        out["urdf_importer_enabled"] = bool(
            manager.set_extension_enabled_immediate("isaacsim.asset.importer.urdf", True)
        )
        if not out["urdf_importer_enabled"]:
            raise RuntimeError("failed to enable official Isaac URDF importer")

        # Import with Isaac Sim's official importer. The input proxy preserves
        # upstream joint frames/axes/limits but replaces unvalidated inertias and
        # missing geometry with explicitly non-physical smoke-test dynamics.
        from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig

        output_dir.mkdir(parents=True, exist_ok=True)
        import_config = URDFImporterConfig(
            urdf_path=str(source_urdf.resolve()),
            usd_path=str(output_dir.resolve()),
            collision_from_visuals=False,
            merge_mesh=False,
        )
        importer = URDFImporter(import_config)
        output_path = Path(importer.import_urdf())
        out["imported_usd"] = str(output_path)
        out["urdf_imported"] = output_path.is_file()
        if not out["urdf_imported"]:
            raise RuntimeError(f"URDF importer did not produce USD: {output_path}")

        ctx = omni.usd.get_context()
        opened, err = await ctx.open_stage_async(str(output_path))
        out["import_stage_opened"] = bool(opened)
        out["import_stage_error"] = str(err)
        if not opened:
            raise RuntimeError(f"failed to open imported USD: {err}")
        stage = ctx.get_stage()
        if stage is None:
            raise RuntimeError("imported USD stage unavailable")

        from pxr import Gf, Usd, UsdGeom, UsdPhysics
        import omni.isaac.IsaacSensorSchema as IsaacSensorSchema
        from isaacsim.core.api.simulation_context import SimulationContext
        from isaacsim.sensors.experimental.physics import _physics_sensors

        meters_per_unit = float(UsdGeom.GetStageMetersPerUnit(stage))
        out["stage_meters_per_unit"] = meters_per_unit

        # Keep all articulation-root evidence, then select the unique non-joint
        # container used by JointStateSensor.
        articulation_api_prims = [
            prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.ArticulationRootAPI)
        ]
        out["articulation_roots_found"] = [str(p.GetPath()) for p in articulation_api_prims]
        articulation_root_candidates = [
            prim for prim in articulation_api_prims if not prim.IsA(UsdPhysics.RevoluteJoint)
        ]
        out["articulation_root_candidates"] = [str(p.GetPath()) for p in articulation_root_candidates]
        if len(articulation_root_candidates) != 1:
            raise RuntimeError(
                "expected one non-joint imported articulation root, "
                f"got {len(articulation_root_candidates)} from {len(articulation_api_prims)} API prims"
            )
        articulation_root = articulation_root_candidates[0]
        articulation_root_path = str(articulation_root.GetPath())
        out["articulation_root"] = articulation_root_path

        revolute = [prim for prim in stage.Traverse() if prim.IsA(UsdPhysics.RevoluteJoint)]
        joint_by_name = {prim.GetName(): prim for prim in revolute}
        out["joint_prim_names"] = sorted(joint_by_name)
        out["joint_prim_paths"] = {name: str(prim.GetPath()) for name, prim in sorted(joint_by_name.items())}
        out["joint_contract_ok"] = set(joint_by_name) == set(EXPECTED_DOFS) and len(revolute) == 8
        if not out["joint_contract_ok"]:
            raise RuntimeError(f"imported joint contract mismatch: {sorted(joint_by_name)}")

        # Isaac Sim 6.0.1's official EffortSensor resolves an articulation root
        # strictly by walking ancestors of the supplied joint prim. The official
        # URDF importer used here places the physical joints under the sibling
        # /Physics hierarchy while the ArticulationRootAPI lives on the base link
        # under /Geometry. Preserve both imported hierarchies and the real joint;
        # when they are siblings, provide a non-physical descendant alias whose
        # leaf name is the real DOF name. The CPU provider's unique-leaf resolver
        # then binds that official EffortSensor view back to the actual TensorApi
        # DOF. This is an explicit topology compatibility shim, not a second joint.
        joint3_path = str(joint_by_name["joint3"].GetPath())
        out["effort_sensor_source_joint_path"] = joint3_path
        root_prefix = articulation_root_path.rstrip("/") + "/"
        if joint3_path == articulation_root_path or joint3_path.startswith(root_prefix):
            effort_sensor_path = joint3_path
            out["effort_sensor_binding_mode"] = "direct"
        else:
            alias_parent_path = articulation_root.GetPath().AppendChild("P12EffortAliases")
            alias_path = alias_parent_path.AppendChild("joint3")
            UsdGeom.Scope.Define(stage, alias_parent_path)
            alias = UsdGeom.Scope.Define(stage, alias_path)
            alias.GetPrim().SetCustomDataByKey("sourceJointPath", joint3_path)
            effort_sensor_path = str(alias_path)
            out["effort_sensor_binding_mode"] = "articulation_descendant_alias"
            out["effort_sensor_alias_created"] = bool(alias.GetPrim().IsValid())
        out["effort_sensor_binding_path"] = effort_sensor_path
        out["effort_sensor_binding_contract_ok"] = bool(
            effort_sensor_path
            and effort_sensor_path.rsplit("/", 1)[-1] == "joint3"
            and out["effort_sensor_source_joint_path"] == joint3_path
            and (
                out["effort_sensor_binding_mode"] == "direct"
                or (
                    out["effort_sensor_binding_mode"] == "articulation_descendant_alias"
                    and out["effort_sensor_alias_created"]
                    and effort_sensor_path.startswith(root_prefix)
                )
            )
        )
        if not out["effort_sensor_binding_contract_ok"]:
            raise RuntimeError("failed to establish EffortSensor binding contract")

        required_links = ["base_link", "left_link_1", "left_link_3", "left_link_4", "left_link_6", "left_link_7", "left_gripper_link", "tcp_link"]
        link_by_name = {name: find_named_prim(stage, name) for name in required_links}
        out["link_contract_ok"] = all(prim is not None for prim in link_by_name.values())
        out["link_paths"] = {name: str(prim.GetPath()) if prim else None for name, prim in link_by_name.items()}
        if not out["link_contract_ok"]:
            raise RuntimeError("one or more imported Dual Scorpion links missing")

        # Anchor the imported base at its authored origin. This is a smoke model,
        # so the upstream kinematic tree is what is under test, not free-base dynamics.
        base_prim = link_by_name["base_link"]
        fixed = UsdPhysics.FixedJoint.Define(stage, "/P12WorldFixed")
        fixed.CreateBody1Rel().SetTargets([base_prim.GetPath()])

        # Guarantee one deterministic physics scene for SimulationContext.
        scene_prims = [prim for prim in stage.Traverse() if prim.IsA(UsdPhysics.Scene)]
        if scene_prims:
            physics_path = str(scene_prims[0].GetPath())
            scene = UsdPhysics.Scene(scene_prims[0])
        else:
            physics_path = "/P12PhysicsScene"
            scene = UsdPhysics.Scene.Define(stage, physics_path)
        scene.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
        scene.CreateGravityMagnitudeAttr(9.81)
        out["physics_scene"] = physics_path

        # Attach official sensors to actual imported robot links/joints.
        imu_parent = link_by_name["left_link_7"]
        gripper = link_by_name["left_gripper_link"]
        imu_path = str(imu_parent.GetPath()) + "/P12Imu"
        contact_path = str(gripper.GetPath()) + "/P12Contact"
        imu_sensor = IsaacSensorSchema.IsaacImuSensor.Define(stage, imu_path)
        imu_sensor.CreateEnabledAttr(True)
        imu_sensor.CreateLinearAccelerationFilterWidthAttr(1)
        imu_sensor.CreateAngularVelocityFilterWidthAttr(1)
        imu_sensor.CreateOrientationFilterWidthAttr(1)
        contact_sensor = IsaacSensorSchema.IsaacContactSensor.Define(stage, contact_path)
        contact_sensor.CreateEnabledAttr(True)
        contact_sensor.CreateThresholdAttr(Gf.Vec2f(0.0, 100000.0))
        contact_sensor.CreateRadiusAttr(-1.0)

        # Place a static contact target around the zero-pose gripper proxy. This
        # validates that contacts generated by an imported robot link reach the
        # custom CPU provider; its location is not a physical environment model.
        gripper_xf = UsdGeom.Xformable(gripper)
        world = gripper_xf.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        gripper_pos = world.ExtractTranslation()
        target = UsdGeom.Cube.Define(stage, "/P12ContactTarget")
        target.CreateSizeAttr(1.0)
        target.AddTranslateOp().Set(Gf.Vec3d(gripper_pos[0], gripper_pos[1], gripper_pos[2]))
        target.AddScaleOp().Set(Gf.Vec3f(0.06, 0.06, 0.06))
        UsdPhysics.CollisionAPI.Apply(target.GetPrim())
        out["contact_target_world"] = [float(gripper_pos[0]), float(gripper_pos[1]), float(gripper_pos[2])]

        # Hold all joints, then command joint3 after sensors are live. Imported
        # angular drive targets are expressed in stage degrees.
        for name in EXPECTED_DOFS:
            drive = UsdPhysics.DriveAPI.Apply(joint_by_name[name], "angular")
            drive.CreateTypeAttr("force")
            drive.CreateTargetPositionAttr(0.0)
            drive.CreateStiffnessAttr(800.0)
            drive.CreateDampingAttr(80.0)
            drive.CreateMaxForceAttr(50.0)

        settings.set(SETTING, PROVIDER)
        provider_enabled = bool(manager.set_extension_enabled_immediate(PROVIDER, True))
        prims_enabled = bool(manager.set_extension_enabled_immediate(PRIMS, True))
        sensors_enabled = bool(manager.set_extension_enabled_immediate(SENSORS, True))
        out["provider_ready"] = bool(provider_enabled and prims_enabled and sensors_enabled)
        if not out["provider_ready"]:
            raise RuntimeError("failed to enable CPU provider/prims/physics sensors")

        joint_if = _physics_sensors.acquire_joint_state_sensor_interface()
        effort_if = _physics_sensors.acquire_effort_sensor_interface()
        imu_if = _physics_sensors.acquire_imu_sensor_interface()
        contact_if = _physics_sensors.acquire_contact_sensor_interface()
        sensor_handles = [
            (joint_if, _physics_sensors.release_joint_state_sensor_interface),
            (effort_if, _physics_sensors.release_effort_sensor_interface),
            (imu_if, _physics_sensors.release_imu_sensor_interface),
            (contact_if, _physics_sensors.release_contact_sensor_interface),
        ]
        if not all(handle is not None for handle, _ in sensor_handles):
            raise RuntimeError("one or more official physics sensor interfaces unavailable")

        SimulationContext.clear_instance()
        sim = SimulationContext(
            physics_dt=1.0 / 60.0,
            rendering_dt=1.0 / 60.0,
            stage_units_in_meters=meters_per_unit,
            physics_prim_path=physics_path,
            backend="numpy",
            device="cpu",
            stage=stage,
        )
        await sim.initialize_simulation_context_async()
        out["simulation_context_ready"] = bool(
            str(sim.backend).lower() == "numpy" and "cpu" in str(sim.device).lower()
        )
        step_start = int(sim.current_time_step_index)
        await sim.play_async()
        # Match the proven P10 warmup before creating official physics sensors.
        await frames(app, out["sensor_warmup_frames"])
        out["simulation_step_at_sensor_create"] = int(sim.current_time_step_index)

        out["sensor_created"]["joint_state"] = bool(joint_if.create_sensor(articulation_root_path))
        out["sensor_created"]["effort"] = bool(effort_if.create_sensor(effort_sensor_path))
        out["sensor_created"]["imu"] = bool(imu_if.create_sensor(imu_path))
        out["sensor_created"]["contact"] = bool(contact_if.create_sensor(contact_path))
        if not all(out["sensor_created"].values()):
            raise RuntimeError(f"sensor create failure: {out['sensor_created']}")

        # P12_CPP_JOINTSTATE_AUDIT
        # Keep the official C++ IJointStateSensor authoritative. The compat
        # helper first copies the normal Python binding result and only replaces
        # it when that result is collapsed while the same C++ sensor is distinct.
        import importlib.util
        compat_path = Path(__file__).resolve().parent / "jointstate_binding_compat.py"
        compat_spec = importlib.util.spec_from_file_location("p12_jointstate_binding_compat", compat_path)
        if compat_spec is None or compat_spec.loader is None:
            raise RuntimeError("failed to load JointState binding compatibility helper")
        compat_module = importlib.util.module_from_spec(compat_spec)
        compat_spec.loader.exec_module(compat_module)
        audit_plugin = (
            Path(__file__).resolve().parents[1]
            / "extensions/isaac.radeon.primdata.cpu/bin/libisaac.radeon.primdata.cpu.plugin.so"
        )
        binding_compat = compat_module.JointStateBindingCompat(audit_plugin)
        out["cpp_jointstate_audit_available"] = True

        # Command the real imported joint after all sensor interfaces are live.
        joint3_drive = UsdPhysics.DriveAPI.Apply(joint_by_name["joint3"], "angular")
        joint3_drive.GetTargetPositionAttr().Set(out["command_target_degrees"])

        joint_snapshots = []
        python_joint_snapshots = []
        cpp_audit_snapshots = []
        joint_binding_modes = []
        effort_values = []
        imu_valid = 0
        imu_max_w = 0.0
        contact_in = 0
        contact_max_force = 0.0
        contact_max_raw = 0
        contact_max_impulse = 0.0

        for i in range(180):
            await app.next_update_async()

            if i % 15 == 0 or i >= 160:
                reading = joint_if.get_sensor_reading(articulation_root_path)
                if reading.is_valid:
                    # P12_VALUE_SNAPSHOT_COPY
                    # The C++ reading exposes pointers into sensor-owned storage.
                    # Copy at the API boundary so later physics steps cannot change
                    # evidence that is meant to represent this specific sample.
                    python_snapshot = {
                        "dof_count": int(reading.dof_count),
                        "dof_names": list(reading.dof_names),
                        "positions": [float(v) for v in reading.positions],
                        "velocities": [float(v) for v in reading.velocities],
                        "efforts": [float(v) for v in reading.efforts],
                        "dof_types": [int(v) for v in reading.dof_types],
                        "stage_meters_per_unit": float(reading.stage_meters_per_unit),
                    }
                    python_joint_snapshots.append(python_snapshot)
                    compat_snapshot, binding_mode, cpp_snapshot = binding_compat.snapshot(
                        reading, articulation_root_path
                    )
                    joint_snapshots.append(compat_snapshot)
                    joint_binding_modes.append(binding_mode)
                    if cpp_snapshot is not None:
                        cpp_audit_snapshots.append(cpp_snapshot)

            effort = effort_if.get_sensor_reading(effort_sensor_path)
            if effort.is_valid:
                effort_values.append(float(effort.value))

            imu = imu_if.get_sensor_reading(imu_path, False)
            if imu.is_valid:
                values = [
                    float(imu.angular_velocity_x),
                    float(imu.angular_velocity_y),
                    float(imu.angular_velocity_z),
                ]
                if finite(values):
                    imu_valid += 1
                    imu_max_w = max(imu_max_w, vec_norm(values))

            contact = contact_if.get_sensor_reading(contact_path)
            if bool(contact.in_contact):
                contact_in += 1
                contact_max_force = max(contact_max_force, float(contact.value))
            raw = contact_if.get_raw_contacts(contact_path)
            contact_max_raw = max(contact_max_raw, len(raw))
            for item in raw:
                impulse = item["impulse"]
                impulse_values = [float(impulse["x"]), float(impulse["y"]), float(impulse["z"])]
                if finite(impulse_values):
                    contact_max_impulse = max(contact_max_impulse, vec_norm(impulse_values))

        step_end = int(sim.current_time_step_index)
        out["simulation_steps"] = [step_start, step_end]
        out["simulation_context_stepped"] = step_end > step_start

        out["joint_state_binding_modes"] = sorted(set(joint_binding_modes))
        out["joint_state_binding_fallback_used"] = "cpp_carbonite_jointstate_fallback" in joint_binding_modes

        if python_joint_snapshots:
            py_snap = python_joint_snapshots[-1]
            py_positions = list(py_snap["positions"])
            out["python_joint_state"] = {
                **py_snap,
                "valid_snapshots": len(python_joint_snapshots),
                "position_spread": max(py_positions) - min(py_positions) if py_positions else 0.0,
            }

        if cpp_audit_snapshots:
            cpp_snap = cpp_audit_snapshots[-1]
            cpp_positions = list(cpp_snap["positions"])
            out["cpp_joint_state"] = {
                **cpp_snap,
                "valid_snapshots": len(cpp_audit_snapshots),
                "position_spread": max(cpp_positions) - min(cpp_positions) if cpp_positions else 0.0,
            }
            out["cpp_jointstate_multi_dof_distinct"] = bool(
                int(cpp_snap["dof_count"]) == 8
                and len(cpp_positions) == 8
                and finite(cpp_positions)
                and (max(cpp_positions) - min(cpp_positions)) > 1.0e-4
            )

        if joint_snapshots:
            snap = joint_snapshots[-1]
            names = list(snap["dof_names"])
            positions = list(snap["positions"])
            velocities = list(snap["velocities"])
            efforts = list(snap["efforts"])
            out["joint_state"] = {
                "valid_snapshots": len(joint_snapshots),
                "dof_count": int(snap["dof_count"]),
                "dof_names": names,
                "positions": positions,
                "velocities": velocities,
                "efforts": efforts,
                "stage_meters_per_unit": float(snap["stage_meters_per_unit"]),
            }
            name_to_index = {name: idx for idx, name in enumerate(names)}
            j3 = name_to_index.get("joint3")
            j3_pos = positions[j3] if j3 is not None and j3 < len(positions) else None
            out["joint3_position"] = j3_pos
            out["command_effective"] = bool(j3_pos is not None and math.isfinite(j3_pos) and abs(j3_pos) >= 0.20)
            out["sensors"]["joint_state"] = bool(
                int(snap["dof_count"]) == 8
                and set(names) == set(EXPECTED_DOFS)
                and len(positions) == len(velocities) == len(efforts) == 8
                and finite(positions + velocities + efforts)
            )

        effort_max = max((abs(v) for v in effort_values if math.isfinite(v)), default=0.0)
        out["effort"] = {"valid_count": len(effort_values), "max_abs": effort_max}
        out["sensors"]["effort"] = bool(
            len(effort_values) >= 20 and finite(effort_values) and effort_max > 1.0e-6
        )

        out["imu"] = {"valid_count": imu_valid, "max_angular_velocity_norm": imu_max_w}
        out["sensors"]["imu"] = bool(imu_valid >= 5 and math.isfinite(imu_max_w) and imu_max_w > 0.05)

        out["contact"] = {
            "in_contact_readings": contact_in,
            "max_force": contact_max_force,
            "max_raw_contacts": contact_max_raw,
            "max_impulse_norm": contact_max_impulse,
        }
        out["sensors"]["contact"] = bool(
            contact_in >= 1
            and math.isfinite(contact_max_force)
            and contact_max_force > 0.0
            and contact_max_raw >= 1
            and math.isfinite(contact_max_impulse)
            and contact_max_impulse > 0.0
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

    out["p12_ready"] = bool(
        out["base_ready"]
        and out["rx7800xt_expected_pin"]
        and out["upstream_pinned"]
        and out["proxy_urdf_exists"]
        and out["urdf_importer_enabled"]
        and out["urdf_imported"]
        and out["provider_ready"]
        and out["joint_contract_ok"]
        and out["link_contract_ok"]
        and out["effort_sensor_binding_contract_ok"]
        and out["simulation_context_ready"]
        and out["simulation_context_stepped"]
        and out["command_effective"]
        and all(out["sensor_created"].values())
        and all(out["sensors"].values())
        and not out.get("release_errors")
    )

    print("P12_DUAL_SCORPION_PROBE=" + json.dumps(out, ensure_ascii=False, default=str), flush=True)
    app.post_uncancellable_quit(0 if out["p12_ready"] else 24)


def report_uncaught(task):
    if task.cancelled():
        payload = {"p12_ready": False, "error": "CancelledError: P12 probe cancelled"}
    else:
        exc = task.exception()
        if exc is None:
            return
        payload = {"p12_ready": False, "error": f"{type(exc).__name__}: {exc}"}
    print("P12_DUAL_SCORPION_PROBE=" + json.dumps(payload, ensure_ascii=False), flush=True)
    try:
        omni.kit.app.get_app().post_uncancellable_quit(24)
    except Exception:
        pass


task = asyncio.ensure_future(main())
task.add_done_callback(report_uncaught)
