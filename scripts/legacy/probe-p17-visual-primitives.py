#!/usr/bin/env python3
from __future__ import annotations

import asyncio
import json
import math
import sys
from pathlib import Path

import omni.kit.app
import omni.usd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def close(value, expected, tolerance=0.04):
    try:
        return math.isfinite(float(value)) and abs(float(value) - float(expected)) <= tolerance
    except Exception:
        return False


async def frames(app, count=4):
    for _ in range(count):
        await app.next_update_async()


async def main():
    app = omni.kit.app.get_app()
    out = {
        "app_ready": False,
        "stage_created": False,
        "primitive_hits_ok": False,
        "radius_update_ok": False,
        "visual_primitives_ready": False,
    }
    backend = None
    try:
        for _ in range(600):
            if app.is_app_ready():
                break
            await app.next_update_async()
        out["app_ready"] = bool(app.is_app_ready())

        from pxr import Gf, UsdGeom
        from experiments.sensory_lite.vulkan_scene_cache_p17 import VulkanSceneBackendP17

        context = omni.usd.get_context()
        created, error = await context.new_stage_async()
        out["stage_created"] = bool(created)
        out["stage_error"] = str(error)
        if not created:
            raise RuntimeError(f"new_stage_async failed: {error}")
        stage = context.get_stage()
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.Xform.Define(stage, "/World")

        fixtures = []

        def place(schema, name, lane_y):
            schema.AddTranslateOp().Set(Gf.Vec3d(6.0, float(lane_y), 0.0))
            fixtures.append((name, schema.GetPrim(), float(lane_y)))
            return schema

        cube = place(UsdGeom.Cube.Define(stage, "/World/Cube"), "Cube", -7.0)
        cube.CreateSizeAttr(2.0)

        sphere = place(UsdGeom.Sphere.Define(stage, "/World/Sphere"), "Sphere", -5.0)
        sphere.CreateRadiusAttr(1.0)

        cylinder_x = place(
            UsdGeom.Cylinder.Define(stage, "/World/CylinderX"), "CylinderX", -3.0
        )
        cylinder_x.CreateRadiusAttr(0.75)
        cylinder_x.CreateHeightAttr(2.0)
        cylinder_x.CreateAxisAttr(UsdGeom.Tokens.x)

        cylinder_z = place(
            UsdGeom.Cylinder.Define(stage, "/World/CylinderZ"), "CylinderZ", -1.0
        )
        cylinder_z.CreateRadiusAttr(1.0)
        cylinder_z.CreateHeightAttr(2.0)
        cylinder_z.CreateAxisAttr(UsdGeom.Tokens.z)

        cone_x = place(UsdGeom.Cone.Define(stage, "/World/ConeX"), "ConeX", 1.0)
        cone_x.CreateRadiusAttr(1.0)
        cone_x.CreateHeightAttr(2.0)
        cone_x.CreateAxisAttr(UsdGeom.Tokens.x)

        cone_z = place(UsdGeom.Cone.Define(stage, "/World/ConeZ"), "ConeZ", 3.0)
        cone_z.CreateRadiusAttr(1.0)
        cone_z.CreateHeightAttr(2.0)
        cone_z.CreateAxisAttr(UsdGeom.Tokens.z)

        capsule_x = place(
            UsdGeom.Capsule.Define(stage, "/World/CapsuleX"), "CapsuleX", 5.0
        )
        capsule_x.CreateRadiusAttr(0.5)
        capsule_x.CreateHeightAttr(1.0)
        capsule_x.CreateAxisAttr(UsdGeom.Tokens.x)

        capsule_z = place(
            UsdGeom.Capsule.Define(stage, "/World/CapsuleZ"), "CapsuleZ", 7.0
        )
        capsule_z.CreateRadiusAttr(0.5)
        capsule_z.CreateHeightAttr(1.0)
        capsule_z.CreateAxisAttr(UsdGeom.Tokens.z)

        await frames(app, 6)
        backend = VulkanSceneBackendP17(stage, observe=True, include_visual_geometry=True)

        expected = {
            "Cube": 5.0,
            "Sphere": 5.0,
            "CylinderX": 5.0,
            "CylinderZ": 5.0,
            "ConeX": 5.0,
            "ConeZ": 5.5,
            "CapsuleX": 5.0,
            "CapsuleZ": 5.5,
        }
        hits = {}
        for name, _prim, lane_y in fixtures:
            hit = backend.cast((0.0, lane_y, 0.0), (1.0, 0.0, 0.0), max_distance=12.0)
            hits[name] = hit
        out["hits"] = hits
        out["primitive_hits_ok"] = all(
            hits[name].get("hit")
            and hits[name].get("prim_path") == str(prim.GetPath())
            and close(hits[name].get("distance"), expected[name])
            for name, prim, _lane_y in fixtures
        )

        sphere.GetRadiusAttr().Set(1.5)
        await frames(app, 2)
        sync = backend.sync()
        updated = backend.cast((0.0, -5.0, 0.0), (1.0, 0.0, 0.0), max_distance=12.0)
        out["radius_update"] = {"sync": sync, "hit": updated}
        out["radius_update_ok"] = bool(
            sync.get("geometry_updates") == 1
            and updated.get("prim_path") == "/World/Sphere"
            and close(updated.get("distance"), 4.5)
        )
        out["stats"] = backend.stats()
    except BaseException as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if backend is not None:
            try:
                backend.close()
            except Exception as exc:
                out["backend_close_error"] = f"{type(exc).__name__}: {exc}"

    out["visual_primitives_ready"] = bool(
        out["app_ready"]
        and out["stage_created"]
        and out["primitive_hits_ok"]
        and out["radius_update_ok"]
        and "error" not in out
        and "backend_close_error" not in out
    )
    print("P17_VISUAL_PRIMITIVES=" + json.dumps(out, sort_keys=True, default=str), flush=True)
    app.post_uncancellable_quit(0 if out["visual_primitives_ready"] else 23)


def report_uncaught(task):
    if task.cancelled():
        payload = {"visual_primitives_ready": False, "error": "CancelledError"}
    else:
        exc = task.exception()
        if exc is None:
            return
        payload = {
            "visual_primitives_ready": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
    print("P17_VISUAL_PRIMITIVES=" + json.dumps(payload, sort_keys=True), flush=True)
    try:
        omni.kit.app.get_app().post_uncancellable_quit(23)
    except Exception:
        pass


task = asyncio.ensure_future(main())
task.add_done_callback(report_uncaught)
