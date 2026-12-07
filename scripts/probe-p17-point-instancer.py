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


def close(a, b, tol=0.05):
    try:
        return math.isfinite(float(a)) and abs(float(a) - float(b)) <= tol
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
        "initial_hits_ok": False,
        "authored_id_stability_ok": False,
        "shared_blas_ok": False,
        "point_instancer_ready": False,
    }
    backend = None
    try:
        for _ in range(600):
            if app.is_app_ready():
                break
            await app.next_update_async()
        out["app_ready"] = bool(app.is_app_ready())

        from pxr import Gf, Sdf, UsdGeom, UsdPhysics
        from experiments.sensory_lite.ray_sensor_adapter import RaySensorAdapter
        from experiments.sensory_lite.vulkan_ray_backend import (
            configure_hardened_stage_backend,
        )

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
        UsdGeom.Xform.Define(stage, "/Library")

        prototype = UsdGeom.Xform.Define(stage, "/Library/PointCrate")
        geom = UsdGeom.Cube.Define(stage, "/Library/PointCrate/Geom")
        geom.CreateSizeAttr(2.0)
        UsdPhysics.CollisionAPI.Apply(
            geom.GetPrim()
        ).CreateCollisionEnabledAttr(True)
        geom.GetPrim().CreateAttribute(
            "semantic:id", Sdf.ValueTypeNames.Int
        ).Set(901)
        geom.GetPrim().CreateAttribute(
            "semantic:label", Sdf.ValueTypeNames.String
        ).Set("point_crate")

        instancer = UsdGeom.PointInstancer.Define(stage, "/World/PI")
        instancer.GetPrototypesRel().AddTarget(prototype.GetPath())
        instancer.CreateProtoIndicesAttr([0, 0])
        instancer.CreateIdsAttr([9001, 9002])
        instancer.CreatePositionsAttr(
            [Gf.Vec3f(5.0, 0.0, 1.0), Gf.Vec3f(5.0, 4.0, 1.0)]
        )

        await frames(app, 4)
        os.environ["ISAAC_RADEON_RAY_BACKEND"] = "vulkan"
        os.environ["ISAAC_RADEON_RAY_BACKEND_STRICT"] = "1"
        backend, metadata = configure_hardened_stage_backend(
            stage, exclude_prefixes=("/Library",)
        )
        adapter = RaySensorAdapter()
        out["metadata"] = metadata

        first = adapter.cast((0, 0, 1), (1, 0, 0), max_distance=20.0)
        second = adapter.cast((0, 4, 1), (1, 0, 0), max_distance=20.0)
        out["initial_hits"] = [first, second]
        out["initial_stats"] = backend.stats()
        out["initial_hits_ok"] = bool(
            first.get("is_point_instance")
            and second.get("is_point_instance")
            and first.get("point_instance_id") == 9001
            and second.get("point_instance_id") == 9002
            and first.get("point_instancer_path") == "/World/PI"
            and second.get("point_instancer_path") == "/World/PI"
            and first.get("collider_path") == "/World/PI"
            and second.get("collider_path") == "/World/PI"
            and first.get("source_path") == "/Library/PointCrate/Geom"
            and second.get("source_path") == "/Library/PointCrate/Geom"
            and first.get("object_id") != second.get("object_id")
            and close(first.get("distance"), 4.0)
            and close(second.get("distance"), 4.0)
            and out["initial_stats"].get("point_instance_count") == 2
            and out["initial_stats"].get("point_instancer_count") == 1
        )
        out["shared_blas_ok"] = bool(
            first.get("geometry_id") == second.get("geometry_id")
            and out["initial_stats"].get("unique_geometry_count") == 1
            and out["initial_stats"].get("instance_count") == 2
        )

        stable_ids = {
            9001: first.get("object_id"),
            9002: second.get("object_id"),
        }
        before = backend.stats()

        # Reorder the arrays while preserving authored ids, and move id=9001.
        # Index-derived identity would swap here; id-derived identity must not.
        instancer.GetIdsAttr().Set([9002, 9001])
        instancer.GetProtoIndicesAttr().Set([0, 0])
        instancer.GetPositionsAttr().Set(
            [Gf.Vec3f(5.0, 4.0, 1.0), Gf.Vec3f(6.0, 0.0, 1.0)]
        )
        await frames(app, 4)
        sync = backend.sync()
        moved = adapter.cast((0, 0, 1), (1, 0, 0), max_distance=20.0)
        retained = adapter.cast((0, 4, 1), (1, 0, 0), max_distance=20.0)
        out["reordered"] = {
            "sync": sync,
            "hits": [moved, retained],
            "stats": backend.stats(),
        }
        out["authored_id_stability_ok"] = bool(
            moved.get("point_instance_id") == 9001
            and retained.get("point_instance_id") == 9002
            and moved.get("object_id") == stable_ids[9001]
            and retained.get("object_id") == stable_ids[9002]
            and close(moved.get("distance"), 5.0)
            and close(retained.get("distance"), 4.0)
            and sync.get("blas_build_delta") == 0
            and sync.get("blas_refit_delta") == 0
            and sync.get("tlas_update_delta", 0) >= 1
            and backend.stats().get("point_instance_count") == 2
        )

        after = backend.stats()
        out["allocation_stable"] = (
            int(after.get("allocated_bytes", 0))
            == int(before.get("allocated_bytes", -1))
        )

    except BaseException as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if backend is not None:
            try:
                backend.close()
            except Exception as exc:
                out["backend_close_error"] = f"{type(exc).__name__}: {exc}"

    out["point_instancer_ready"] = bool(
        out["app_ready"]
        and out["stage_created"]
        and out["initial_hits_ok"]
        and out["authored_id_stability_ok"]
        and out["shared_blas_ok"]
        and out.get("allocation_stable")
        and "error" not in out
        and "backend_close_error" not in out
    )
    print(
        "P17_POINT_INSTANCER="
        + json.dumps(out, ensure_ascii=False, default=str),
        flush=True,
    )
    app.post_uncancellable_quit(0 if out["point_instancer_ready"] else 21)


def report_uncaught(task):
    if task.cancelled():
        payload = {"point_instancer_ready": False, "error": "CancelledError"}
    else:
        exc = task.exception()
        if exc is None:
            return
        payload = {
            "point_instancer_ready": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
    print(
        "P17_POINT_INSTANCER=" + json.dumps(payload, ensure_ascii=False),
        flush=True,
    )
    try:
        omni.kit.app.get_app().post_uncancellable_quit(21)
    except Exception:
        pass


task = asyncio.ensure_future(main())
task.add_done_callback(report_uncaught)
