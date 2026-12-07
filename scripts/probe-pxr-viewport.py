#!/usr/bin/env python3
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
from omni.kit.viewport.utility import (
    capture_viewport_to_file,
    frame_viewport_prims,
    get_active_viewport,
    next_viewport_frame_async,
)
from pxr import Gf, UsdGeom, UsdLux

from experiments.sensory_lite.png_lite import inspect_png

async def wait_ready(app, timeout_s=45.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if app.is_app_ready():
            return True
        await app.next_update_async()
    return bool(app.is_app_ready())

async def wait_viewport(app, timeout_s=25.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        vp = get_active_viewport()
        if vp is not None:
            return vp
        await app.next_update_async()
    return get_active_viewport()

async def main():
    app = omni.kit.app.get_app()
    ready = await wait_ready(app)
    settings = carb.settings.get_settings()
    renderer_enabled = settings.get("/renderer/enabled")
    pxr_rendermode = settings.get("/pxr/rendermode")
    multitick = settings.get("/rtx/hydra/supportMultiTickRate")
    out = {
        "app_ready": ready,
        "renderer_enabled": renderer_enabled,
        "renderer_is_pxr": "pxr" in str(renderer_enabled).lower(),
        "pxr_rendermode": pxr_rendermode,
        "storm_selected": str(pxr_rendermode) == "HdStormRendererPlugin",
        "multitick": multitick,
        "multitick_off": multitick is False,
    }

    # Author deterministic visible USD content rather than accepting a blank viewport.
    try:
        ctx = omni.usd.get_context()
        created, err = await ctx.new_stage_async()
        if not created:
            raise RuntimeError(f"new_stage_async failed: {err}")
        stage = ctx.get_stage()
        if stage is None:
            raise RuntimeError("new stage returned no UsdStage")
        UsdGeom.Xform.Define(stage, "/World")
        cube = UsdGeom.Cube.Define(stage, "/World/Cube")
        cube.CreateSizeAttr(2.0)
        cube.CreateDisplayColorAttr([(0.82, 0.18, 0.08)])
        cube.AddRotateXYZOp().Set(Gf.Vec3f(18.0, 32.0, 8.0))
        light = UsdLux.DistantLight.Define(stage, "/World/KeyLight")
        light.CreateIntensityAttr(2500.0)
        light.AddRotateXYZOp().Set(Gf.Vec3f(-35.0, 25.0, 0.0))
        out["scene_authored"] = True
        out["scene_prim"] = "/World/Cube"
    except Exception as exc:
        out["scene_authored"] = False
        out["scene_error"] = f"{type(exc).__name__}: {exc}"

    vp = await wait_viewport(app)
    out["viewport_active"] = vp is not None
    if vp is None:
        out["reason"] = "no active viewport"
        print("PXR_VIEWPORT_PROBE=" + json.dumps(out, ensure_ascii=False, default=str), flush=True)
        app.post_uncancellable_quit(2)
        return

    try:
        resolution = tuple(int(x) for x in vp.resolution)
        out.update({
            "hydra_engine": str(vp.hydra_engine),
            "render_mode": str(vp.render_mode),
            "resolution": list(resolution),
            "render_product_path": str(vp.render_product_path),
            "camera_path": str(vp.camera_path),
        })
    except Exception as exc:
        resolution = None
        out["viewport_metadata_error"] = f"{type(exc).__name__}: {exc}"

    try:
        out["frame_cube_ok"] = bool(frame_viewport_prims(vp, prims=["/World/Cube"]))
    except Exception as exc:
        out["frame_cube_ok"] = False
        out["frame_cube_error"] = f"{type(exc).__name__}: {exc}"

    target = Path(os.environ.get(
        "ISAAC_RADEON_CAPTURE_PATH",
        str(Path.home() / ".cache" / "isaac-radeon-pxr-capture.png"),
    ))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.unlink(missing_ok=True)

    try:
        await asyncio.wait_for(next_viewport_frame_async(vp, n_frames=4), timeout=25.0)
        cap = capture_viewport_to_file(vp, file_path=str(target), is_hdr=False)
        await asyncio.wait_for(cap.wait_for_result(completion_frames=30), timeout=35.0)
        png = inspect_png(target)
        out.update({
            "capture_path": str(target),
            "capture_exists": True,
            "capture_png_valid": True,
            "capture_bytes": png["bytes"],
            "capture_width": png["width"],
            "capture_height": png["height"],
            "capture_sample_unique_rgb": png["sample_unique_rgb"],
            "capture_sample_channel_span": png["sample_channel_span"],
            "capture_sample_red_dominant": png["sample_red_dominant"],
            "capture_sample_red_dominant_ratio": png["sample_red_dominant_ratio"],
            "capture_has_authored_red": png["sample_red_dominant"] >= 4,
            "capture_non_uniform": png["non_uniform"],
        })
        if resolution:
            out["capture_matches_viewport_resolution"] = (
                png["width"] == resolution[0] and png["height"] == resolution[1]
            )
    except Exception as exc:
        out.update({
            "capture_exists": target.exists(),
            "capture_png_valid": False,
            "capture_non_uniform": False,
            "capture_error": f"{type(exc).__name__}: {exc}",
        })

    print("PXR_VIEWPORT_PROBE=" + json.dumps(out, ensure_ascii=False, default=str), flush=True)
    ok = (
        ready
        and out.get("renderer_is_pxr", False)
        and out.get("storm_selected", False)
        and out.get("multitick_off", False)
        and out.get("scene_authored", False)
        and out.get("frame_cube_ok", False)
        and out.get("capture_png_valid", False)
        and out.get("capture_non_uniform", False)
        and out.get("capture_has_authored_red", False)
        and out.get("capture_bytes", 0) > 64
    )
    app.post_uncancellable_quit(0 if ok else 3)

asyncio.ensure_future(main())
