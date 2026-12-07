#!/usr/bin/env python3
from __future__ import annotations

import asyncio
import json
import math
import os
from pathlib import Path
import time

import omni.kit.app
import omni.timeline
import omni.usd
from omni.kit.viewport.utility import frame_viewport_prims, get_active_viewport


EXPECTED_DOFS = ["joint0", "joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper"]
TARGET = float(os.environ.get("ISAAC_RADEON_P12_COMMAND_TARGET", "0.4"))
TARGET_TOLERANCE = 0.05
REOPEN_STAGE = os.environ.get("ISAAC_RADEON_P12_REOPEN_STAGE") == "1"
ADD_DEPTH_TARGET = os.environ.get("ISAAC_RADEON_P12_DEPTH_TARGET") == "1"
HOLD_AFTER_TARGET_S = max(0.0, float(os.environ.get("ISAAC_RADEON_P12_HOLD_AFTER_TARGET_S", "0")))


async def wait_ready(app, timeout_s: float = 45.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if app.is_app_ready():
            return True
        await app.next_update_async()
    return bool(app.is_app_ready())


def find_named_prim(stage, name: str):
    for prim in stage.Traverse():
        if prim.GetName() == name:
            return prim
    return None


async def main() -> None:
    app = omni.kit.app.get_app()
    timeline = omni.timeline.get_timeline_interface()
    usd_path = Path(
        os.environ.get(
            "ISAAC_RADEON_P12_USD",
            str(
                Path(__file__).resolve().parents[1]
                / "results/p12/imported/dual_scorpion_left.proxy/dual_scorpion_left.proxy.usda"
            ),
        )
    )
    out: dict[str, object] = {
        "app_ready": False,
        "usd_path": str(usd_path),
        "usd_exists": usd_path.is_file(),
        "target_joint": "joint3",
        "target_position": TARGET,
        "reopen_stage_requested": REOPEN_STAGE,
        "depth_target_requested": ADD_DEPTH_TARGET,
        "depth_target_authored": False,
        "hold_after_target_s": HOLD_AFTER_TARGET_S,
        "stage_opened": False,
        "stage_closed": False,
        "stage_reopened": False,
        "scene_ready": False,
        "timeline_played": False,
        "controller_ready": False,
        "target_reached": False,
    }

    try:
        if not math.isfinite(TARGET):
            raise ValueError("target must be finite")
        out["app_ready"] = await wait_ready(app)
        if not out["usd_exists"]:
            raise RuntimeError(f"P12 imported USD missing: {usd_path}")

        usd_context = omni.usd.get_context()
        opened, err = await usd_context.open_stage_async(str(usd_path.resolve()))
        out["stage_opened"] = bool(opened)
        out["stage_error"] = str(err)
        if not opened:
            raise RuntimeError(f"failed to open P12 USD: {err}")
        stage = usd_context.get_stage()
        if stage is None:
            raise RuntimeError("P12 stage unavailable after open")

        if REOPEN_STAGE:
            out["stage_closed"] = bool(usd_context.close_stage())
            if not out["stage_closed"]:
                raise RuntimeError("failed to close P12 stage")
            for _ in range(4):
                await app.next_update_async()
            out["stage_absent_after_close"] = usd_context.get_stage() is None

            reopened, reopen_err = await usd_context.open_stage_async(str(usd_path.resolve()))
            out["stage_reopened"] = bool(reopened)
            out["stage_reopen_error"] = str(reopen_err)
            if not reopened:
                raise RuntimeError(f"failed to reopen P12 USD: {reopen_err}")
            stage = usd_context.get_stage()
            if stage is None:
                raise RuntimeError("P12 stage unavailable after reopen")
            for _ in range(4):
                await app.next_update_async()

        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        roots = [
            prim
            for prim in stage.Traverse()
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI) and not prim.IsA(UsdPhysics.Joint)
        ]
        if len(roots) != 1:
            raise RuntimeError(f"expected one P12 articulation root, got {len(roots)}")
        root_path = str(roots[0].GetPath())
        out["articulation_root"] = root_path
        os.environ["ISAAC_RADEON_ROS2_ARTICULATION_ROOT"] = root_path

        viewport = get_active_viewport()
        out["viewport_framed"] = bool(viewport is not None and frame_viewport_prims(viewport, prims=[root_path]))
        for _ in range(4):
            await app.next_update_async()

        if ADD_DEPTH_TARGET:
            camera_path = str(getattr(viewport, "camera_path", "") or "")
            camera_prim = stage.GetPrimAtPath(camera_path)
            if not camera_prim or not camera_prim.IsValid() or not camera_prim.IsA(UsdGeom.Camera):
                raise RuntimeError(f"P12 depth target requires active camera at {camera_path!r}")
            camera = UsdGeom.Camera(camera_prim).GetCamera(Usd.TimeCode.Default())
            ray = camera.frustum.ComputePickRay(Gf.Vec2d(0.0, 0.0)).direction
            direction = tuple(float(ray[index]) for index in range(3))
            norm = math.sqrt(sum(value * value for value in direction))
            if norm <= 1.0e-12:
                raise RuntimeError("P12 depth target camera direction is invalid")
            direction = tuple(value / norm for value in direction)
            world = UsdGeom.Xformable(camera_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            origin_gf = world.Transform(Gf.Vec3d(0.0, 0.0, 0.0))
            origin = tuple(float(origin_gf[index]) for index in range(3))
            meters_per_unit = float(UsdGeom.GetStageMetersPerUnit(stage))
            if not math.isfinite(meters_per_unit) or meters_per_unit <= 0.0:
                raise RuntimeError(f"P12 depth target invalid metersPerUnit: {meters_per_unit}")
            target_distance_stage = 1.5 / meters_per_unit
            target = UsdGeom.Cube.Define(stage, "/P12DepthIntegrationTarget")
            target.CreateSizeAttr(0.35 / meters_per_unit)
            target.AddTranslateOp().Set(
                Gf.Vec3d(*(
                    origin[index] + direction[index] * target_distance_stage
                    for index in range(3)
                ))
            )
            out["depth_target_authored"] = True
            out["depth_target_camera"] = camera_path
            out["depth_target_distance_m"] = 1.5
            for _ in range(2):
                await app.next_update_async()

        revolute = [prim for prim in stage.Traverse() if prim.IsA(UsdPhysics.RevoluteJoint)]
        joint_by_name = {prim.GetName(): prim for prim in revolute}
        out["joint_names"] = sorted(joint_by_name)
        if set(joint_by_name) != set(EXPECTED_DOFS):
            raise RuntimeError(f"P12 joint contract mismatch: {sorted(joint_by_name)}")

        base = find_named_prim(stage, "base_link")
        if base is None:
            raise RuntimeError("P12 base_link missing")
        fixed = UsdPhysics.FixedJoint.Define(stage, "/P12Ros2WorldFixed")
        fixed.CreateBody1Rel().SetTargets([base.GetPath()])

        scenes = [prim for prim in stage.Traverse() if prim.IsA(UsdPhysics.Scene)]
        scene = UsdPhysics.Scene(scenes[0]) if scenes else UsdPhysics.Scene.Define(stage, "/P12Ros2PhysicsScene")
        scene.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
        scene.CreateGravityMagnitudeAttr(9.81)

        for name in EXPECTED_DOFS:
            drive = UsdPhysics.DriveAPI.Apply(joint_by_name[name], "angular")
            drive.CreateTypeAttr("force")
            drive.CreateTargetPositionAttr(0.0)
            drive.CreateTargetVelocityAttr(0.0)
            drive.CreateStiffnessAttr(800.0)
            drive.CreateDampingAttr(80.0)
            drive.CreateMaxForceAttr(50.0)
        out["scene_ready"] = True

        timeline.play()
        out["timeline_played"] = True

        from isaacsim.core.experimental.prims import Articulation

        controller = None
        joint_index = None
        deadline = time.monotonic() + 70.0
        samples = []
        settle_frames = 0
        while time.monotonic() < deadline and settle_frames < 60:
            await app.next_update_async()
            try:
                if controller is None:
                    controller = Articulation(root_path)
                if joint_index is None:
                    joint_index = int(controller.get_dof_indices(["joint3"]).numpy()[0])
                value = float(controller.get_dof_positions(dof_indices=[joint_index]).numpy()[0][0])
                out["controller_ready"] = True
                if not samples or abs(value - samples[-1]) >= 1e-4:
                    samples.append(value)
                    samples = samples[-20:]
                out["joint3_position"] = value
                out["target_reached"] = abs(value - TARGET) <= TARGET_TOLERANCE
                settle_frames = settle_frames + 1 if out["target_reached"] else 0
            except (AssertionError, RuntimeError, ValueError):
                continue

        out["joint3_samples"] = samples
        out["target_tolerance"] = TARGET_TOLERANCE
        out["target_settle_frames"] = settle_frames
        if settle_frames >= 60 and HOLD_AFTER_TARGET_S > 0.0:
            hold_until = time.monotonic() + HOLD_AFTER_TARGET_S
            while time.monotonic() < hold_until:
                await app.next_update_async()
            out["post_target_hold_complete"] = True
        else:
            out["post_target_hold_complete"] = HOLD_AFTER_TARGET_S <= 0.0
    except BaseException as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            timeline.stop()
        except Exception:
            pass

    out["probe_ready"] = bool(
        out["app_ready"]
        and out["stage_opened"]
        and (not REOPEN_STAGE or (out["stage_closed"] and out["stage_reopened"]))
        and (not ADD_DEPTH_TARGET or out["depth_target_authored"])
        and out["scene_ready"]
        and out["timeline_played"]
        and out["controller_ready"]
        and out["target_reached"]
        and out.get("target_settle_frames", 0) >= 60
        and out.get("post_target_hold_complete", False)
    )
    print("RADEON_ROS2_P12_JOINT_COMMAND_PROBE=" + json.dumps(out, sort_keys=True), flush=True)
    app.post_uncancellable_quit(0 if out["probe_ready"] else 9)


asyncio.ensure_future(main())
