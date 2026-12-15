#!/usr/bin/env python3
import asyncio
import importlib
import json
import math

import carb
import omni.kit.app
import omni.timeline
import omni.usd
from pxr import Gf, UsdGeom, UsdPhysics

PROVIDER = "isaac.radeon.primdata.cpu"
PRIMS = "isaacsim.core.experimental.prims"
SETTING = "/exts/isaacsim.core.experimental.prims/prim_data_reader_provider_extension"


async def frames(app, n):
    for _ in range(n):
        await app.next_update_async()


async def main():
    app = omni.kit.app.get_app()
    out = {
        "provider_enabled": False,
        "prims_enabled": False,
        "reader_acquired": False,
        "scene_authored": False,
        "scene_query": False,
        "raycast_hit": False,
        "depth": None,
        "depth_about_4m": False,
        "coexist_ready": False,
    }
    timeline = None

    try:
        manager = app.get_extension_manager()
        settings = carb.settings.get_settings()
        timeline = omni.timeline.get_timeline_interface()

        settings.set(SETTING, PROVIDER)

        out["provider_enabled"] = bool(
            manager.set_extension_enabled_immediate(PROVIDER, True)
        )
        if not out["provider_enabled"]:
            raise RuntimeError("failed to enable custom CPU provider")

        out["prims_enabled"] = bool(
            manager.set_extension_enabled_immediate(PRIMS, True)
        )
        if not out["prims_enabled"]:
            raise RuntimeError("failed to enable experimental.prims")

        from isaacsim.core.experimental.prims.impl.extension import get_prim_data_reader
        reader = get_prim_data_reader()
        out["reader_acquired"] = reader is not None
        if reader is None:
            raise RuntimeError("custom IPrimDataReader not acquired")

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
        scene.CreateGravityMagnitudeAttr(0.0)

        target = UsdGeom.Cube.Define(stage, "/World/Target")
        target.CreateSizeAttr(2.0)
        target.AddTranslateOp().Set(Gf.Vec3d(5.0, 0.0, 0.0))
        UsdPhysics.CollisionAPI.Apply(target.GetPrim())
        out["scene_authored"] = True

        omni_physx = importlib.import_module("omni.physx")
        timeline.play()
        await frames(app, 24)

        query = omni_physx.get_physx_scene_query_interface()
        out["scene_query"] = query is not None
        if query is None:
            raise RuntimeError("PhysX scene-query interface unavailable")

        hit = query.raycast_closest(
            carb.Float3(0.0, 0.0, 0.0),
            carb.Float3(1.0, 0.0, 0.0),
            10.0,
        )
        out["raycast_hit"] = bool(hit.get("hit", False))
        if out["raycast_hit"]:
            depth = float(hit.get("distance", -1.0))
            out["depth"] = depth
            out["depth_about_4m"] = bool(
                math.isfinite(depth) and abs(depth - 4.0) <= 0.25
            )
            out["raw_hit"] = {k: str(v) for k, v in dict(hit).items()}

    except BaseException as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if timeline is not None:
            try:
                timeline.stop()
            except Exception:
                pass

    out["coexist_ready"] = bool(
        out["provider_enabled"]
        and out["prims_enabled"]
        and out["reader_acquired"]
        and out["scene_authored"]
        and out["scene_query"]
        and out["raycast_hit"]
        and out["depth_about_4m"]
    )
    print("CPU_PROVIDER_PHYSX_COEXIST_PROBE=" + json.dumps(out, ensure_ascii=False, default=str), flush=True)
    app.post_uncancellable_quit(0 if out["coexist_ready"] else 9)


def report_uncaught(task):
    if task.cancelled():
        payload = {"coexist_ready": False, "error": "CancelledError: probe task cancelled"}
    else:
        exc = task.exception()
        if exc is None:
            return
        payload = {"coexist_ready": False, "error": f"{type(exc).__name__}: {exc}"}
    print("CPU_PROVIDER_PHYSX_COEXIST_PROBE=" + json.dumps(payload, ensure_ascii=False), flush=True)
    try:
        omni.kit.app.get_app().post_uncancellable_quit(9)
    except Exception:
        pass


task = asyncio.ensure_future(main())
task.add_done_callback(report_uncaught)
