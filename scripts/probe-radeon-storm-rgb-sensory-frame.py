#!/usr/bin/env python3
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import carb
import omni.kit.app
import omni.usd
from omni.kit.viewport.utility import get_active_viewport
from pxr import Gf, UsdGeom, UsdLux

from experiments.sensory_lite.storm_rgb import capture_storm_rgb


async def wait_ready(app, timeout_s: float = 45.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if app.is_app_ready():
            return True
        await app.next_update_async()
    return bool(app.is_app_ready())


async def wait_viewport(app, timeout_s: float = 25.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        viewport = get_active_viewport()
        if viewport is not None:
            return viewport
        await app.next_update_async()
    return get_active_viewport()


def author_scene(stage) -> None:
    UsdGeom.Xform.Define(stage, "/World")
    for name, x, color in (
        ("RedCube", -2.5, (0.90, 0.08, 0.05)),
        ("BlueCube", 2.5, (0.05, 0.18, 0.90)),
    ):
        cube = UsdGeom.Cube.Define(stage, f"/World/{name}")
        cube.CreateSizeAttr(2.0)
        cube.CreateDisplayColorAttr([color])
        cube.AddTranslateOp().Set(Gf.Vec3d(x, 0.0, 0.0))
        cube.AddRotateXYZOp().Set(Gf.Vec3f(18.0, 26.0, 10.0))

    light = UsdLux.DistantLight.Define(stage, "/World/KeyLight")
    light.CreateIntensityAttr(2800.0)
    light.AddRotateXYZOp().Set(Gf.Vec3f(-35.0, 20.0, 0.0))

    for name, x in (("CameraA", -2.5), ("CameraB", 2.5)):
        camera = UsdGeom.Camera.Define(stage, f"/World/{name}")
        camera.CreateProjectionAttr().Set(UsdGeom.Tokens.perspective)
        camera.CreateFocalLengthAttr(52.0)
        camera.CreateHorizontalApertureAttr(36.0)
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.1, 1000.0))
        camera.AddTranslateOp().Set(Gf.Vec3d(x, 0.0, 8.0))


async def main() -> None:
    app = omni.kit.app.get_app()
    ready = await wait_ready(app)
    settings = carb.settings.get_settings()
    out: dict[str, object] = {
        "app_ready": ready,
        "renderer_enabled": settings.get("/renderer/enabled"),
        "renderer_plugin": settings.get("/pxr/rendermode"),
    }
    out["renderer_is_pxr"] = "pxr" in str(out["renderer_enabled"]).lower()
    out["storm_selected"] = str(out["renderer_plugin"]) == "HdStormRendererPlugin"

    try:
        ctx = omni.usd.get_context()
        created, err = await ctx.new_stage_async()
        if not created:
            raise RuntimeError(f"new_stage_async failed: {err}")
        stage = ctx.get_stage()
        if stage is None:
            raise RuntimeError("new stage returned no UsdStage")
        author_scene(stage)
        out["scene_authored"] = True
    except Exception as exc:
        out["scene_authored"] = False
        out["scene_error"] = f"{type(exc).__name__}: {exc}"

    viewport = await wait_viewport(app)
    out["viewport_active"] = viewport is not None
    if viewport is None:
        out["reason"] = "no active viewport"
        print("RADEON_STORM_RGB_SENSORY_FRAME=" + json.dumps(out, ensure_ascii=False, default=str), flush=True)
        app.post_uncancellable_quit(2)
        return

    base = Path(
        os.environ.get(
            "ISAAC_RADEON_RGB_CAPTURE_DIR",
            str(Path.home() / ".cache" / "isaac-radeon-storm-rgb"),
        )
    )
    base.mkdir(parents=True, exist_ok=True)
    path_a = base / "camera-a.png"
    path_b = base / "camera-b.png"

    render_product_before = str(getattr(viewport, "render_product_path", "") or "")
    frames = []
    try:
        for index, camera_path in enumerate(("/World/CameraA", "/World/CameraB")):
            viewport.camera_path = camera_path
            frame = await capture_storm_rgb(
                viewport,
                path_a if index == 0 else path_b,
                timestamp_s=float(index),
                renderer_plugin=str(out["renderer_plugin"]),
            )
            frames.append(frame.to_dict())
        out["capture_ok"] = True
    except Exception as exc:
        out["capture_ok"] = False
        out["capture_error"] = f"{type(exc).__name__}: {exc}"

    render_product_after = str(getattr(viewport, "render_product_path", "") or "")
    out["render_product_before"] = render_product_before
    out["render_product_after"] = render_product_after
    out["same_render_product"] = render_product_before == render_product_after
    out["frames"] = frames

    if len(frames) == 2:
        meta_a = frames[0]["metadata"]
        meta_b = frames[1]["metadata"]
        out["camera_paths_correct"] = (
            meta_a["camera_path"] == "/World/CameraA"
            and meta_b["camera_path"] == "/World/CameraB"
        )
        out["dimensions_match"] = (
            meta_a["width"] == meta_b["width"]
            and meta_a["height"] == meta_b["height"]
            and meta_a["channels"] == meta_b["channels"]
            and meta_a["dtype"] == meta_b["dtype"] == "uint8"
        )
        out["captures_non_uniform"] = bool(meta_a["non_uniform"] and meta_b["non_uniform"])
        out["camera_change_changed_capture"] = meta_a["artifact_sha256"] != meta_b["artifact_sha256"]
        out["storm_metadata_truthful"] = all(
            frame["modality"] == "rgb"
            and frame["source"] == "pxr-storm-viewport"
            and frame["metadata"]["provider"] == "pxr-storm-viewport"
            and frame["metadata"]["capture_route"]
                == "omni.kit.viewport.utility.capture_viewport_to_file"
            and frame["metadata"]["native_rtx_annotator"] is False
            for frame in frames
        )

    ok = (
        ready
        and bool(out.get("renderer_is_pxr"))
        and bool(out.get("storm_selected"))
        and bool(out.get("scene_authored"))
        and bool(out.get("capture_ok"))
        and bool(out.get("same_render_product"))
        and bool(out.get("camera_paths_correct"))
        and bool(out.get("dimensions_match"))
        and bool(out.get("captures_non_uniform"))
        and bool(out.get("camera_change_changed_capture"))
        and bool(out.get("storm_metadata_truthful"))
    )
    out["classification"] = "PASS_RADEON_STORM_RGB_SENSORY_FRAME" if ok else "FAIL_RADEON_STORM_RGB_SENSORY_FRAME"
    print("RADEON_STORM_RGB_SENSORY_FRAME=" + json.dumps(out, ensure_ascii=False, default=str), flush=True)
    app.post_uncancellable_quit(0 if ok else 3)


asyncio.ensure_future(main())
