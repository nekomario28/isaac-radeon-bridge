#!/usr/bin/env python3
from __future__ import annotations

import asyncio
import json
import time

import omni.kit.app
import omni.usd
from omni.kit.viewport.utility import get_active_viewport
from pxr import Gf, UsdGeom, UsdLux


async def wait_ready(app, timeout_s: float = 45.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if app.is_app_ready():
            return True
        await app.next_update_async()
    return bool(app.is_app_ready())


async def main() -> None:
    app = omni.kit.app.get_app()
    out = {"app_ready": await wait_ready(app), "scene_authored": False, "viewport_active": False}
    try:
        created, err = await omni.usd.get_context().new_stage_async()
        if not created:
            raise RuntimeError(f"new_stage_async failed: {err}")
        stage = omni.usd.get_context().get_stage()
        UsdGeom.Xform.Define(stage, "/World")
        cube = UsdGeom.Cube.Define(stage, "/World/CameraTarget")
        cube.CreateSizeAttr(2.0)
        cube.CreateDisplayColorAttr([(0.86, 0.12, 0.06)])
        cube.AddRotateXYZOp().Set(Gf.Vec3f(18.0, 28.0, 8.0))
        light = UsdLux.DistantLight.Define(stage, "/World/KeyLight")
        light.CreateIntensityAttr(2600.0)
        light.AddRotateXYZOp().Set(Gf.Vec3f(-35.0, 20.0, 0.0))
        camera = UsdGeom.Camera.Define(stage, "/World/Camera")
        camera.CreateFocalLengthAttr(52.0)
        camera.CreateHorizontalApertureAttr(36.0)
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.1, 1000.0))
        camera.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 8.0))
        out["scene_authored"] = True

        deadline = time.monotonic() + 20.0
        viewport = None
        while time.monotonic() < deadline and viewport is None:
            viewport = get_active_viewport()
            if viewport is None:
                await app.next_update_async()
        out["viewport_active"] = viewport is not None
        if viewport is None:
            raise RuntimeError("active viewport unavailable")
        viewport.camera_path = "/World/Camera"
        out["camera_path"] = str(viewport.camera_path)

        # Keep the app alive long enough for an external ROS 2 subscriber to
        # discover the publisher and trigger the on-demand capture path.
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            await app.next_update_async()
    except BaseException as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"

    out["probe_ready"] = bool(
        out["app_ready"]
        and out["scene_authored"]
        and out["viewport_active"]
        and out.get("camera_path") == "/World/Camera"
    )
    print("RADEON_ROS2_STORM_CAMERA_PROBE=" + json.dumps(out, sort_keys=True), flush=True)
    app.post_uncancellable_quit(0 if out["probe_ready"] else 12)


asyncio.ensure_future(main())
