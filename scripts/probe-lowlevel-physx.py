#!/usr/bin/env python3
import asyncio
import json
import math
import time

import omni.kit.app
import omni.physx
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdUtils

async def wait_ready(app, timeout_s=30.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if app.is_app_ready():
            return True
        await app.next_update_async()
    return bool(app.is_app_ready())

async def main():
    app = omni.kit.app.get_app()
    ready = await wait_ready(app)
    out = {"app_ready": ready}
    stage = None
    cache = UsdUtils.StageCache.Get()
    stage_id = None
    sim = None
    attached = False

    try:
        import carb

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        out["meters_per_unit"] = float(UsdGeom.GetStageMetersPerUnit(stage))
        UsdPhysics.Scene.Define(stage, "/World/physicsScene")

        cube = UsdGeom.Cube.Define(stage, "/World/cube")
        cube.CreateSizeAttr(2.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.0))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())

        cache.Insert(stage)
        stage_id = cache.GetId(stage)
        sim = omni.physx.get_physx_simulation_interface()
        attached = bool(sim.attach_stage(stage_id.ToLongInt()))
        out["attached_stage"] = attached
        if not attached:
            raise RuntimeError("PhysX attach_stage returned false")
        sim.simulate(1.0 / 60.0, 0.0)
        sim.fetch_results()

        query = omni.physx.get_physx_scene_query_interface()
        hit = query.raycast_closest(
            carb.Float3(0.0, 5.0, 0.0),
            carb.Float3(0.0, -1.0, 0.0),
            10.0,
        )
        distance = float(hit.get("distance", -1.0)) if hit.get("hit") else None
        path = str(hit.get("collision", hit.get("rigidBody", hit.get("body", ""))))
        out.update({
            "omni_physx_import": True,
            "scene_query": query is not None,
            "raycast_hit": bool(hit.get("hit", False)),
            "raycast_distance": distance,
            "raycast_collision": path,
            "raycast_raw": {k: str(v) for k, v in dict(hit).items()},
            "expected_distance_about_4m": (
                distance is not None and math.isclose(distance, 4.0, abs_tol=0.15)
            ),
        })
    except Exception as exc:
        out.update({
            "omni_physx_import": False,
            "error": f"{type(exc).__name__}: {exc}",
        })
    finally:
        try:
            if sim is not None and attached:
                sim.detach_stage()
        except Exception as exc:
            out["detach_error"] = f"{type(exc).__name__}: {exc}"
        try:
            if stage_id is not None:
                cache.Erase(stage)
        except Exception:
            pass

    print("LOWLEVEL_PHYSX_PROBE=" + json.dumps(out, ensure_ascii=False, default=str), flush=True)
    ok = (
        ready
        and out.get("attached_stage", False)
        and out.get("scene_query", False)
        and out.get("raycast_hit", False)
        and out.get("expected_distance_about_4m", False)
    )
    app.post_uncancellable_quit(0 if ok else 2)

asyncio.ensure_future(main())
