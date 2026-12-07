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


def _close(a, b, tol=0.03):
    try:
        return math.isfinite(float(a)) and abs(float(a) - float(b)) <= tol
    except Exception:
        return False


async def _updates(app, n=8):
    for _ in range(n):
        await app.next_update_async()


async def main():
    app = omni.kit.app.get_app()
    out = {
        "app_ready": False,
        "stage_created": False,
        "initial_cache_ok": False,
        "identity_ok": False,
        "physx_reference_ok": False,
        "transform_only_ok": False,
        "geometry_refit_ok": False,
        "topology_rebuild_ok": False,
        "structural_add_remove_ok": False,
        "automatic_sync_ok": False,
        "lidar_adapter_ok": False,
        "p16_persistent_scene_ready": False,
    }
    backend = None
    sim = None
    try:
        for _ in range(600):
            if app.is_app_ready():
                break
            await app.next_update_async()
        out["app_ready"] = bool(app.is_app_ready())

        from pxr import Gf, Sdf, UsdGeom, UsdPhysics
        from experiments.sensory_lite.ray_sensor_adapter import RaySensorAdapter
        from experiments.sensory_lite.vulkan_ray_backend import configure_persistent_stage_backend
        from experiments.sensory_lite import raycast_lite
        from isaacsim.core.api.simulation_context import SimulationContext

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
        UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")

        def semantic(prim, sid, label):
            prim.CreateAttribute("semantic:id", Sdf.ValueTypeNames.Int).Set(int(sid))
            prim.CreateAttribute("semantic:label", Sdf.ValueTypeNames.String).Set(str(label))

        def cube(path, xyz, sid, label):
            obj = UsdGeom.Cube.Define(stage, path)
            obj.CreateSizeAttr(2.0)
            op = obj.AddTranslateOp()
            op.Set(Gf.Vec3d(*xyz))
            UsdPhysics.CollisionAPI.Apply(obj.GetPrim())
            semantic(obj.GetPrim(), sid, label)
            return obj, op

        posx, posx_op = cube("/World/PosX", (5.0, 0.0, 1.0), 101, "wall_pos_x")
        negx, negx_op = cube("/World/NegX", (-5.0, 0.0, 1.0), 102, "wall_neg_x")
        del posx, negx

        refit = UsdGeom.Mesh.Define(stage, "/World/RefitPanel")
        refit.CreatePointsAttr([
            Gf.Vec3f(0,-1,-1), Gf.Vec3f(0,1,-1),
            Gf.Vec3f(0,1,1), Gf.Vec3f(0,-1,1),
        ])
        refit.CreateFaceVertexCountsAttr([4])
        refit.CreateFaceVertexIndicesAttr([0,1,2,3])
        refit_op = refit.AddTranslateOp()
        refit_op.Set(Gf.Vec3d(9.0, 4.0, 1.0))
        UsdPhysics.CollisionAPI.Apply(refit.GetPrim())
        semantic(refit.GetPrim(), 201, "refit_panel")

        topo = UsdGeom.Mesh.Define(stage, "/World/TopoPanel")
        topo.CreatePointsAttr([
            Gf.Vec3f(0,-1,-1), Gf.Vec3f(0,1,-1),
            Gf.Vec3f(0,1,1), Gf.Vec3f(0,-1,1),
        ])
        topo.CreateFaceVertexCountsAttr([4])
        topo.CreateFaceVertexIndicesAttr([0,1,2,3])
        topo_op = topo.AddTranslateOp()
        topo_op.Set(Gf.Vec3d(9.0, -4.0, 1.0))
        UsdPhysics.CollisionAPI.Apply(topo.GetPrim())
        semantic(topo.GetPrim(), 202, "topology_panel")

        # App update events alone do not instantiate newly-authored CollisionAPI
        # shapes in the PhysX scene. Use the same CPU/numpy SimulationContext path
        # proven by P10 and actually step it before the independent reference ray.
        SimulationContext.clear_instance()
        sim = SimulationContext(
            physics_dt=1.0 / 60.0,
            rendering_dt=1.0 / 60.0,
            stage_units_in_meters=1.0,
            physics_prim_path="/World/PhysicsScene",
            backend="numpy",
            device="cpu",
            stage=stage,
        )
        await sim.initialize_simulation_context_async()
        await sim.play_async()
        await _updates(app, 12)
        out["physx_context_ready"] = bool(
            str(sim.backend).lower() == "numpy" and "cpu" in str(sim.device).lower()
        )

        await _updates(app, 8)
        os.environ["ISAAC_RADEON_RAY_BACKEND"] = "vulkan"
        os.environ["ISAAC_RADEON_RAY_BACKEND_STRICT"] = "1"
        backend, metadata = configure_persistent_stage_backend(stage)
        adapter = RaySensorAdapter()
        out["initial_metadata"] = metadata
        initial = backend.stats()
        out["initial_stats"] = initial
        out["initial_cache_ok"] = bool(
            initial["mesh_count"] == 4
            and initial["blas_builds"] == 4
            and initial["blas_refits"] == 0
            and initial["tlas_builds"] == 1
        )

        first = adapter.cast((0,0,1), (1,0,0), max_distance=20.0)
        out["identity_hit"] = first
        out["identity_ok"] = bool(
            first.get("hit") and _close(first.get("distance"), 4.0)
            and first.get("prim_path") == "/World/PosX"
            and first.get("collider_path") == "/World/PosX"
            and first.get("semantic_id") == 101
            and first.get("semantic_label") == "wall_pos_x"
            and first.get("backend") == "vulkan-ray-query-persistent"
        )

        os.environ["ISAAC_RADEON_RAY_BACKEND"] = "physx"
        await _updates(app, 12)
        physx_first = raycast_lite.cast((0,0,1), (1,0,0), max_distance=20.0)
        os.environ["ISAAC_RADEON_RAY_BACKEND"] = "vulkan"
        out["physx_reference"] = physx_first
        out["physx_reference_ok"] = bool(
            out.get("physx_context_ready")
            and physx_first.get("hit")
            and _close(physx_first.get("distance"), 4.0, 0.08)
        )

        posx_op.Set(Gf.Vec3d(7.0, 0.0, 1.0))
        transform_sync = backend.sync()
        moved = adapter.cast((0,0,1), (1,0,0), max_distance=20.0)
        out["transform_only"] = {"sync": transform_sync, "hit": moved}
        out["transform_only_ok"] = bool(
            transform_sync["blas_build_delta"] == 0
            and transform_sync["blas_refit_delta"] == 0
            and transform_sync["tlas_build_delta"] == 0
            and transform_sync["tlas_update_delta"] == 1
            and transform_sync["commit_mode"] == "UPDATE"
            and moved.get("prim_path") == "/World/PosX"
            and _close(moved.get("distance"), 6.0)
        )

        refit.GetPointsAttr().Set([
            Gf.Vec3f(-1,-1,-1), Gf.Vec3f(-1,1,-1),
            Gf.Vec3f(-1,1,1), Gf.Vec3f(-1,-1,1),
        ])
        refit_sync = backend.sync()
        refit_hit = adapter.cast((0,4,1), (1,0,0), max_distance=20.0)
        out["geometry_refit"] = {"sync": refit_sync, "hit": refit_hit}
        out["geometry_refit_ok"] = bool(
            refit_sync["blas_build_delta"] == 0
            and refit_sync["blas_refit_delta"] == 1
            and refit_sync["tlas_build_delta"] == 0
            and refit_sync["tlas_update_delta"] == 1
            and refit_hit.get("prim_path") == "/World/RefitPanel"
            and _close(refit_hit.get("distance"), 8.0)
        )

        topo.GetPointsAttr().Set([
            Gf.Vec3f(0,-1,-1), Gf.Vec3f(0,1,-1),
            Gf.Vec3f(0,1,1), Gf.Vec3f(0,-1,1), Gf.Vec3f(0,0,0),
        ])
        topo.GetFaceVertexCountsAttr().Set([3,3,3,3])
        topo.GetFaceVertexIndicesAttr().Set([0,1,4, 1,2,4, 2,3,4, 3,0,4])
        topo_sync = backend.sync()
        topo_hit = adapter.cast((0,-4,1), (1,0,0), max_distance=20.0)
        out["topology_rebuild"] = {"sync": topo_sync, "hit": topo_hit}
        out["topology_rebuild_ok"] = bool(
            topo_sync["blas_build_delta"] == 1
            and topo_sync["tlas_build_delta"] == 1
            and topo_hit.get("prim_path") == "/World/TopoPanel"
            and _close(topo_hit.get("distance"), 9.0)
        )

        added, added_op = cube("/World/Added", (0.0, 8.0, 1.0), 301, "added_wall")
        del added, added_op
        add_sync = backend.sync()
        add_hit = adapter.cast((0,0,1), (0,1,0), max_distance=20.0)
        stage.RemovePrim("/World/Added")
        remove_sync = backend.sync()
        out["structural"] = {"add_sync": add_sync, "add_hit": add_hit,
                             "remove_sync": remove_sync}
        out["structural_add_remove_ok"] = bool(
            add_sync["added"] == 1 and add_sync["blas_build_delta"] == 1
            and add_sync["tlas_build_delta"] == 1
            and add_hit.get("prim_path") == "/World/Added"
            and add_hit.get("semantic_id") == 301
            and remove_sync["removed"] == 1
            and remove_sync["tlas_build_delta"] == 1
            and backend.stats()["mesh_count"] == 4
        )

        negx_op.Set(Gf.Vec3d(-7.0, 0.0, 1.0))
        auto_hit = adapter.cast((0,0,1), (-1,0,0), max_distance=20.0)
        auto_sync = backend.last_sync
        out["automatic_sync"] = {"sync": auto_sync, "hit": auto_hit}
        out["automatic_sync_ok"] = bool(
            auto_sync.get("transform_updates") == 1
            and auto_sync.get("blas_build_delta") == 0
            and auto_sync.get("blas_refit_delta") == 0
            and auto_sync.get("tlas_update_delta") == 1
            and auto_hit.get("prim_path") == "/World/NegX"
            and _close(auto_hit.get("distance"), 6.0)
        )

        scan = adapter.lidar_scan((0,0,1), azimuth_samples=720,
                                  vertical_angles=(0.0,), max_distance=20.0)
        lidar_hits = [h for h in scan["hits"] if h.get("hit")]
        identities = sorted({h.get("prim_path") for h in lidar_hits if h.get("prim_path")})
        semantics = sorted({h.get("semantic_id") for h in lidar_hits if h.get("semantic_id") is not None})
        out["lidar"] = {
            "ray_count": scan["ray_count"],
            "hit_count": len(lidar_hits),
            "backend_values": sorted({h.get("backend") for h in scan["hits"]}),
            "prim_paths": identities,
            "semantic_ids": semantics,
            "stats": adapter.backend_stats(),
        }
        out["lidar_adapter_ok"] = bool(
            scan["ray_count"] == 720
            and len(lidar_hits) >= 20
            and out["lidar"]["backend_values"] == ["vulkan-ray-query-persistent"]
            and "/World/PosX" in identities and "/World/NegX" in identities
            and 101 in semantics and 102 in semantics
        )

    except BaseException as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if sim is not None:
            try:
                await sim.stop_async()
            except Exception as exc:
                out["simulation_stop_error"] = f"{type(exc).__name__}: {exc}"
        if backend is not None:
            try:
                out["final_stats"] = backend.stats()
                backend.close()
            except Exception as exc:
                out["backend_close_error"] = f"{type(exc).__name__}: {exc}"

    out["p16_persistent_scene_ready"] = bool(
        out["app_ready"] and out["stage_created"] and out["initial_cache_ok"]
        and out["identity_ok"] and out["physx_reference_ok"]
        and out["transform_only_ok"] and out["geometry_refit_ok"]
        and out["topology_rebuild_ok"] and out["structural_add_remove_ok"]
        and out["automatic_sync_ok"] and out["lidar_adapter_ok"]
        and "error" not in out and "backend_close_error" not in out
    )
    print("P16_PERSISTENT_SCENE=" + json.dumps(out, ensure_ascii=False, default=str), flush=True)
    app.post_uncancellable_quit(0 if out["p16_persistent_scene_ready"] else 20)


def report_uncaught(task):
    if task.cancelled():
        payload = {"p16_persistent_scene_ready": False, "error": "CancelledError"}
    else:
        exc = task.exception()
        if exc is None:
            return
        payload = {"p16_persistent_scene_ready": False,
                   "error": f"{type(exc).__name__}: {exc}"}
    print("P16_PERSISTENT_SCENE=" + json.dumps(payload, ensure_ascii=False), flush=True)
    try:
        omni.kit.app.get_app().post_uncancellable_quit(20)
    except Exception:
        pass


task = asyncio.ensure_future(main())
task.add_done_callback(report_uncaught)
