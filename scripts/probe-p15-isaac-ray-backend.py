#!/usr/bin/env python3
import asyncio
import json
import math
import os
import sys
from pathlib import Path

import omni.kit.app
import omni.usd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


async def main():
    app = omni.kit.app.get_app()
    out = {
        "app_ready": False,
        "stage_created": False,
        "backend_configured": False,
        "single_raycast_ok": False,
        "batch_raycast_ok": False,
        "lidar_ok": False,
        "stage_resync_ok": False,
        "p15_isaac_backend_ready": False,
    }
    backend = None
    try:
        for _ in range(600):
            if app.is_app_ready():
                break
            await app.next_update_async()
        out["app_ready"] = bool(app.is_app_ready())

        from pxr import Gf, UsdGeom
        from experiments.sensory_lite import lidar_lite, raycast_lite
        from experiments.sensory_lite.vulkan_ray_backend import configure_stage_backend

        ctx = omni.usd.get_context()
        created, err = await ctx.new_stage_async()
        out["stage_created"] = bool(created)
        out["stage_error"] = str(err)
        if not created:
            raise RuntimeError(f"new_stage_async failed: {err}")
        stage = ctx.get_stage()
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.Xform.Define(stage, "/World")

        targets = [
            ("/World/PosX", (5.0, 0.0, 1.0)),
            ("/World/NegX", (-5.0, 0.0, 1.0)),
            ("/World/PosY", (0.0, 5.0, 1.0)),
            ("/World/NegY", (0.0, -5.0, 1.0)),
        ]
        xops = {}
        for path, xyz in targets:
            cube = UsdGeom.Cube.Define(stage, path)
            cube.CreateSizeAttr(2.0)
            xops[path] = cube.AddTranslateOp()
            xops[path].Set(Gf.Vec3d(*xyz))

        os.environ["ISAAC_RADEON_RAY_BACKEND"] = "vulkan"
        os.environ["ISAAC_RADEON_RAY_BACKEND_STRICT"] = "1"
        backend, metadata = configure_stage_backend(stage)
        out["backend_configured"] = True
        out["scene_metadata"] = metadata

        single = raycast_lite.cast((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), 20.0)
        out["single_raycast"] = single
        out["single_raycast_ok"] = bool(
            single.get("backend") == "vulkan-ray-query"
            and single.get("hit")
            and math.isfinite(float(single.get("distance", float("nan"))))
            and abs(float(single["distance"]) - 4.0) <= 0.02
        )

        origins = [(0.0, 0.0, 1.0)] * 4
        dirs = [(1.0,0.0,0.0), (-1.0,0.0,0.0), (0.0,1.0,0.0), (0.0,-1.0,0.0)]
        batch = raycast_lite.cast_batch(origins, dirs, max_distance=20.0)
        out["batch_raycast"] = batch
        out["batch_raycast_ok"] = bool(
            len(batch) == 4
            and all(item.get("backend") == "vulkan-ray-query" and item.get("hit") for item in batch)
            and all(abs(float(item["distance"]) - 4.0) <= 0.02 for item in batch)
        )

        scan = lidar_lite.scan((0.0,0.0,1.0), azimuth_samples=720,
                               vertical_angles=(0.0,), max_distance=20.0)
        lidar_hits = [item for item in scan["hits"] if item.get("hit")]
        out["lidar"] = {
            "ray_count": scan["ray_count"],
            "hit_count": len(lidar_hits),
            "backend_values": sorted({item.get("backend") for item in scan["hits"]}),
            "min_hit_distance": min((float(item["distance"]) for item in lidar_hits), default=None),
        }
        out["lidar_ok"] = bool(
            scan["ray_count"] == 720
            and len(lidar_hits) >= 40
            and out["lidar"]["backend_values"] == ["vulkan-ray-query"]
        )

        # Explicit stage snapshot refresh after a USD transform change.  The
        # +X cube moves from center x=5 to x=7, so the first surface moves 4->6m.
        xops["/World/PosX"].Set(Gf.Vec3d(7.0, 0.0, 1.0))
        refresh_metadata = backend.set_stage(stage)
        moved = raycast_lite.cast((0.0,0.0,1.0), (1.0,0.0,0.0), 20.0)
        out["stage_resync"] = {"metadata": refresh_metadata, "raycast": moved}
        out["stage_resync_ok"] = bool(
            moved.get("backend") == "vulkan-ray-query"
            and moved.get("hit")
            and abs(float(moved["distance"]) - 6.0) <= 0.02
        )

    except BaseException as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if backend is not None:
            try:
                backend.close()
            except Exception as exc:
                out["backend_close_error"] = f"{type(exc).__name__}: {exc}"

    out["p15_isaac_backend_ready"] = bool(
        out["app_ready"] and out["stage_created"] and out["backend_configured"]
        and out["single_raycast_ok"] and out["batch_raycast_ok"]
        and out["lidar_ok"] and out["stage_resync_ok"]
        and "error" not in out and "backend_close_error" not in out
    )
    print("P15_ISAAC_RAY_BACKEND=" + json.dumps(out, ensure_ascii=False, default=str), flush=True)
    app.post_uncancellable_quit(0 if out["p15_isaac_backend_ready"] else 20)


def report_uncaught(task):
    if task.cancelled():
        payload = {"p15_isaac_backend_ready": False, "error": "CancelledError"}
    else:
        exc = task.exception()
        if exc is None:
            return
        payload = {"p15_isaac_backend_ready": False, "error": f"{type(exc).__name__}: {exc}"}
    print("P15_ISAAC_RAY_BACKEND=" + json.dumps(payload, ensure_ascii=False), flush=True)
    try:
        omni.kit.app.get_app().post_uncancellable_quit(20)
    except Exception:
        pass


task = asyncio.ensure_future(main())
task.add_done_callback(report_uncaught)
