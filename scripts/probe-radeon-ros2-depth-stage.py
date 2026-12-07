#!/usr/bin/env python3
from __future__ import annotations

import asyncio
import json
import math
import time

import omni.kit.app
import omni.usd
from omni.kit.viewport.utility import get_active_viewport


async def main() -> None:
    app = omni.kit.app.get_app()
    out = {
        "app_ready": False,
        "stage_created": False,
        "camera_ready": False,
        "targets_authored": False,
    }
    try:
        deadline = time.monotonic() + 45.0
        while time.monotonic() < deadline and not app.is_app_ready():
            await app.next_update_async()
        out["app_ready"] = bool(app.is_app_ready())

        context = omni.usd.get_context()
        created, error = await context.new_stage_async()
        out["stage_created"] = bool(created)
        out["stage_error"] = str(error)
        if not created:
            raise RuntimeError(error)
        for _ in range(4):
            await app.next_update_async()

        stage = context.get_stage()
        viewport = get_active_viewport()
        camera_path = str(getattr(viewport, "camera_path", "") or "")
        out["camera_path"] = camera_path

        from pxr import Gf, Usd, UsdGeom

        meters_per_unit = float(UsdGeom.GetStageMetersPerUnit(stage))
        if not math.isfinite(meters_per_unit) or meters_per_unit <= 0.0:
            raise RuntimeError(f"invalid stage metersPerUnit: {meters_per_unit}")
        out["meters_per_unit"] = meters_per_unit
        units_per_meter = 1.0 / meters_per_unit

        camera_prim = stage.GetPrimAtPath(camera_path)
        if not camera_prim or not camera_prim.IsValid() or not camera_prim.IsA(UsdGeom.Camera):
            raise RuntimeError(f"active viewport camera unavailable at {camera_path!r}")
        out["camera_ready"] = True

        camera = UsdGeom.Camera(camera_prim).GetCamera(Usd.TimeCode.Default())
        center_ray = camera.frustum.ComputePickRay(Gf.Vec2d(0.0, 0.0))
        direction = tuple(float(center_ray.direction[index]) for index in range(3))
        norm = math.sqrt(sum(value * value for value in direction))
        direction = tuple(value / norm for value in direction)
        world = UsdGeom.Xformable(camera_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        origin_gf = world.Transform(Gf.Vec3d(0.0, 0.0, 0.0))
        origin = tuple(float(origin_gf[index]) for index in range(3))

        window = camera.frustum.GetWindow()
        low = window.GetMin()
        high = window.GetMax()

        def plane_points(depth_m: float, window_fraction: float) -> list[Gf.Vec3f]:
            depth_stage = depth_m * units_per_meter
            cx = (low[0] + high[0]) * 0.5
            cy = (low[1] + high[1]) * 0.5
            hx = (high[0] - low[0]) * 0.5 * window_fraction
            hy = (high[1] - low[1]) * 0.5 * window_fraction
            points = []
            for wx, wy in (
                (cx - hx, cy - hy),
                (cx + hx, cy - hy),
                (cx + hx, cy + hy),
                (cx - hx, cy + hy),
            ):
                ray = camera.frustum.ComputePickRay(Gf.Vec2d(wx, wy)).direction
                ray_values = tuple(float(ray[index]) for index in range(3))
                ray_norm = math.sqrt(sum(value * value for value in ray_values))
                ray_values = tuple(value / ray_norm for value in ray_values)
                axial_cosine = sum(a * b for a, b in zip(ray_values, direction))
                if axial_cosine <= 1.0e-6:
                    raise RuntimeError("depth probe ray does not face the camera optical axis")
                travel = depth_stage / axial_cosine
                points.append(
                    Gf.Vec3f(*(origin[index] + ray_values[index] * travel for index in range(3)))
                )
            return points

        def define_plane(path: str, depth_m: float, window_fraction: float) -> None:
            mesh = UsdGeom.Mesh.Define(stage, path)
            mesh.CreatePointsAttr(plane_points(depth_m, window_fraction))
            mesh.CreateFaceVertexCountsAttr([4])
            mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
            mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            mesh.CreateDoubleSidedAttr(True)

        UsdGeom.Xform.Define(stage, "/World")
        define_plane("/World/DepthBackground4m", 4.0, 0.95)
        define_plane("/World/DepthForeground2m", 2.0, 0.32)
        out["expected_depth_m"] = [2.0, 4.0]
        out["targets_authored"] = True
        print("RADEON_ROS2_DEPTH_STAGE_READY=1", flush=True)

        # Keep this real Kit stage alive long enough for an external ROS 2
        # subscriber to prove the standard depth topics end to end.
        hold_until = time.monotonic() + 90.0
        while time.monotonic() < hold_until:
            await app.next_update_async()
    except BaseException as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"

    out["probe_ready"] = bool(
        out["app_ready"]
        and out["stage_created"]
        and out["camera_ready"]
        and out["targets_authored"]
    )
    print("RADEON_ROS2_DEPTH_STAGE=" + json.dumps(out, sort_keys=True), flush=True)
    app.post_uncancellable_quit(0 if out["probe_ready"] else 12)


asyncio.ensure_future(main())
