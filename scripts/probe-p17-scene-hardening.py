#!/usr/bin/env python3
import asyncio
import glob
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


async def frames(app, count=8):
    for _ in range(count):
        await app.next_update_async()


def rx7800_vram_used():
    for device_dir in glob.glob("/sys/class/drm/card*/device"):
        try:
            vendor = Path(device_dir, "vendor").read_text().strip().lower()
            device = Path(device_dir, "device").read_text().strip().lower()
            if vendor == "0x1002" and device == "0x747e":
                p = Path(device_dir, "mem_info_vram_used")
                if p.exists():
                    return int(p.read_text().strip())
        except Exception:
            pass
    return None


async def main():
    app = omni.kit.app.get_app()
    out = {
        "app_ready": False,
        "stage_created": False,
        "instancing_ok": False,
        "prototype_shared_blas_ok": False,
        "collision_enabled_ok": False,
        "ignore_filter_ok": False,
        "filtered_pairs_ok": False,
        "collision_group_ok": False,
        "moving_stress_ok": False,
        "lifetime_ok": False,
        "gpu_lidar_ok": False,
        "p17_scene_hardening_ready": False,
    }
    backend = None
    sim = None
    try:
        for _ in range(600):
            if app.is_app_ready():
                break
            await app.next_update_async()
        out["app_ready"] = bool(app.is_app_ready())

        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
        from isaacsim.core.api.simulation_context import SimulationContext
        from experiments.sensory_lite.ray_sensor_adapter import RaySensorAdapter
        from experiments.sensory_lite import raycast_lite
        from experiments.sensory_lite.vulkan_ray_backend import configure_hardened_stage_backend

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
        UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")

        def semantic(prim, sid, label):
            prim.CreateAttribute("semantic:id", Sdf.ValueTypeNames.Int).Set(int(sid))
            prim.CreateAttribute("semantic:label", Sdf.ValueTypeNames.String).Set(str(label))

        def cube(path, xyz, sid, label, enabled=True, size=2.0):
            obj = UsdGeom.Cube.Define(stage, path)
            obj.CreateSizeAttr(float(size))
            op = obj.AddTranslateOp()
            op.Set(Gf.Vec3d(*xyz))
            api = UsdPhysics.CollisionAPI.Apply(obj.GetPrim())
            api.CreateCollisionEnabledAttr(bool(enabled))
            semantic(obj.GetPrim(), sid, label)
            return obj, op

        source_root = UsdGeom.Xform.Define(stage, "/Library/Crate")
        source_geom = UsdGeom.Cube.Define(stage, "/Library/Crate/Geom")
        source_geom.CreateSizeAttr(2.0)
        UsdPhysics.CollisionAPI.Apply(source_geom.GetPrim()).CreateCollisionEnabledAttr(True)
        semantic(source_geom.GetPrim(), 501, "crate")

        instance_ops = {}
        for name, xyz in (("I0", (5.0, 0.0, 1.0)), ("I1", (5.0, 4.0, 1.0))):
            prim = stage.DefinePrim(f"/World/{name}", "Xform")
            prim.GetReferences().AddInternalReference("/Library/Crate")
            prim.SetInstanceable(True)
            op = UsdGeom.Xformable(prim).AddTranslateOp()
            op.Set(Gf.Vec3d(*xyz))
            instance_ops[name] = op

        disabled, _ = cube("/World/Disabled", (3.0, -8.0, 1.0), 601, "disabled", enabled=False)
        disabled_back, _ = cube("/World/DisabledBack", (6.0, -8.0, 1.0), 602, "disabled_back")
        ignore_front, _ = cube("/World/IgnoreFront", (3.0, 8.0, 1.0), 611, "ignore_front")
        ignore_back, _ = cube("/World/IgnoreBack", (6.0, 8.0, 1.0), 612, "ignore_back")
        pair_front, _ = cube("/World/PairFront", (3.0, 12.0, 1.0), 621, "pair_front")
        pair_back, _ = cube("/World/PairBack", (6.0, 12.0, 1.0), 622, "pair_back")
        pair_source, _ = cube("/World/PairSource", (-20.0, 12.0, 1.0), 623, "pair_source")
        fp = UsdPhysics.FilteredPairsAPI.Apply(pair_source.GetPrim())
        fp.CreateFilteredPairsRel().AddTarget(pair_front.GetPath())

        group_front, _ = cube("/World/GroupFront", (3.0, 16.0, 1.0), 631, "group_front")
        group_back, _ = cube("/World/GroupBack", (6.0, 16.0, 1.0), 632, "group_back")
        group_source, _ = cube("/World/GroupSource", (-20.0, 16.0, 1.0), 633, "group_source")
        group_a = UsdPhysics.CollisionGroup.Define(stage, "/World/GroupA")
        group_b = UsdPhysics.CollisionGroup.Define(stage, "/World/GroupB")
        group_a.GetCollidersCollectionAPI().IncludePath(group_source.GetPath())
        group_b.GetCollidersCollectionAPI().IncludePath(group_front.GetPath())
        group_a.CreateFilteredGroupsRel().AddTarget(group_b.GetPath())

        for idx, (xyz, sid) in enumerate((((10,0,1),701), ((-10,0,1),702),
                                          ((0,10,1),703), ((0,-10,1),704))):
            cube(f"/World/LidarWall{idx}", xyz, sid, f"lidar_wall_{idx}", size=2.0)

        SimulationContext.clear_instance()
        sim = SimulationContext(
            physics_dt=1.0 / 60.0, rendering_dt=1.0 / 60.0,
            stage_units_in_meters=1.0, physics_prim_path="/World/PhysicsScene",
            backend="numpy", device="cpu", stage=stage)
        await sim.initialize_simulation_context_async()
        await sim.play_async()
        await frames(app, 12)

        os.environ["ISAAC_RADEON_RAY_BACKEND"] = "vulkan"
        os.environ["ISAAC_RADEON_RAY_BACKEND_STRICT"] = "1"
        backend, metadata = configure_hardened_stage_backend(stage, exclude_prefixes=("/Library",))
        adapter = RaySensorAdapter()
        out["initial_metadata"] = metadata
        initial = backend.stats()
        out["initial_stats"] = initial

        i0 = adapter.cast((0,0,1), (1,0,0), max_distance=20.0)
        i1 = adapter.cast((0,4,1), (1,0,0), max_distance=20.0)
        out["instance_hits"] = [i0, i1]
        out["instancing_ok"] = bool(
            i0.get("prim_path") == "/World/I0/Geom"
            and i1.get("prim_path") == "/World/I1/Geom"
            and i0.get("is_instance_proxy") and i1.get("is_instance_proxy")
            and i0.get("object_id") != i1.get("object_id")
            and close(i0.get("distance"), 4.0) and close(i1.get("distance"), 4.0)
        )
        out["prototype_shared_blas_ok"] = bool(
            i0.get("geometry_id") == i1.get("geometry_id")
            and initial["instance_proxy_count"] >= 2
            and initial["unique_geometry_count"] < initial["instance_count"]
        )

        before_proto = backend.stats()
        source_geom.GetSizeAttr().Set(4.0)
        await frames(app, 2)
        proto_sync = backend.sync()
        p0 = adapter.cast((0,0,1), (1,0,0), max_distance=20.0)
        p1 = adapter.cast((0,4,1), (1,0,0), max_distance=20.0)
        out["prototype_edit"] = {"sync": proto_sync, "hits": [p0, p1]}
        out["prototype_shared_blas_ok"] = bool(
            out["prototype_shared_blas_ok"]
            and proto_sync["blas_refit_delta"] == 1
            and proto_sync["blas_build_delta"] == 0
            and close(p0.get("distance"), 3.0) and close(p1.get("distance"), 3.0)
        )

        disabled_hit = adapter.cast((0,-8,1), (1,0,0), max_distance=20.0)
        os.environ["ISAAC_RADEON_RAY_BACKEND"] = "physx"
        physx_disabled = raycast_lite.cast((0,-8,1), (1,0,0), max_distance=20.0)
        os.environ["ISAAC_RADEON_RAY_BACKEND"] = "vulkan"
        out["collision_enabled"] = {"vulkan": disabled_hit, "physx": physx_disabled}
        out["collision_enabled_ok"] = bool(
            disabled_hit.get("prim_path") == "/World/DisabledBack"
            and close(disabled_hit.get("distance"), 5.0)
            and physx_disabled.get("hit") and close(physx_disabled.get("distance"), 5.0, 0.1)
        )

        ignored = adapter.cast((0,8,1), (1,0,0), max_distance=20.0,
                               ignore_prefixes=("/World/IgnoreFront",))
        out["ignore_filter"] = ignored
        out["ignore_filter_ok"] = bool(
            ignored.get("backend") == "vulkan-ray-query-p17"
            and ignored.get("prim_path") == "/World/IgnoreBack"
            and close(ignored.get("distance"), 5.0)
        )

        pair = adapter.cast((0,12,1), (1,0,0), max_distance=20.0,
                            source_path="/World/PairSource")
        out["filtered_pairs"] = pair
        out["filtered_pairs_ok"] = bool(
            pair.get("prim_path") == "/World/PairBack" and close(pair.get("distance"), 5.0)
        )

        group = adapter.cast((0,16,1), (1,0,0), max_distance=20.0,
                             source_path="/World/GroupSource")
        out["collision_group"] = group
        out["collision_group_ok"] = bool(
            group.get("prim_path") == "/World/GroupBack" and close(group.get("distance"), 5.0)
        )

        warm = adapter.lidar_scan((0,0,1), azimuth_samples=512,
                                  vertical_angles=(-12,-8,-4,0,4,8,12,16),
                                  max_distance=30.0, gpu_resident=True)
        before_stress = backend.stats()
        sysfs_before = rx7800_vram_used()

        stress_iterations = int(os.environ.get("P17_STRESS_ITERATIONS", "2048"))
        sample_distances = []
        for i in range(stress_iterations):
            x = 5.0 + 0.5 * math.sin((i + 1) * 0.03125)
            instance_ops["I1"].Set(Gf.Vec3d(x, 4.0, 1.0))
            backend.sync()
            if i % 128 == 0:
                hit = adapter.cast((0,4,1), (1,0,0), max_distance=20.0)
                sample_distances.append(float(hit.get("distance", float("nan"))))
        after_motion = backend.stats()
        out["moving_stress"] = {
            "iterations": stress_iterations,
            "sample_count": len(sample_distances),
            "all_samples_finite": all(math.isfinite(v) for v in sample_distances),
            "blas_build_delta": after_motion["blas_builds"] - before_stress["blas_builds"],
            "blas_refit_delta": after_motion["blas_refits"] - before_stress["blas_refits"],
            "tlas_update_delta": after_motion["tlas_updates"] - before_stress["tlas_updates"],
            "allocated_before": before_stress["allocated_bytes"],
            "allocated_after": after_motion["allocated_bytes"],
        }
        out["moving_stress_ok"] = bool(
            stress_iterations >= 1024
            and out["moving_stress"]["all_samples_finite"]
            and out["moving_stress"]["blas_build_delta"] == 0
            and out["moving_stress"]["blas_refit_delta"] == 0
            and out["moving_stress"]["tlas_update_delta"] >= stress_iterations
            and out["moving_stress"]["allocated_after"] == out["moving_stress"]["allocated_before"]
        )

        churn = int(os.environ.get("P17_CHURN_ITERATIONS", "64"))
        for i in range(churn):
            temp, _ = cube("/World/Churn", (12.0, 20.0, 1.0), 800 + i, "churn")
            del temp
            backend.sync()
            stage.RemovePrim("/World/Churn")
            backend.sync()
        after_churn = backend.stats()
        sysfs_after = rx7800_vram_used()
        out["lifetime"] = {
            "churn_iterations": churn,
            "allocated_baseline": before_stress["allocated_bytes"],
            "allocated_after": after_churn["allocated_bytes"],
            "instance_count_baseline": before_stress["instance_count"],
            "instance_count_after": after_churn["instance_count"],
            "unique_geometry_baseline": before_stress["unique_geometry_count"],
            "unique_geometry_after": after_churn["unique_geometry_count"],
            "sysfs_vram_before": sysfs_before,
            "sysfs_vram_after": sysfs_after,
        }
        out["lifetime_ok"] = bool(
            churn >= 32
            and after_churn["allocated_bytes"] == before_stress["allocated_bytes"]
            and after_churn["instance_count"] == before_stress["instance_count"]
            and after_churn["unique_geometry_count"] == before_stress["unique_geometry_count"]
        )

        lidar_before = backend.stats()
        scans = int(os.environ.get("P17_LIDAR_SCANS", "64"))
        last_scan = warm
        for i in range(scans):
            last_scan = adapter.lidar_scan(
                (0.0, 0.0, 1.0 + 0.01 * math.sin(i * 0.1)),
                azimuth_samples=512, vertical_angles=(-12,-8,-4,0,4,8,12,16),
                max_distance=30.0, gpu_resident=True)
        lidar_after = backend.stats()
        ray_count = int(last_scan["ray_count"])
        upload_delta = lidar_after["host_upload_bytes"] - lidar_before["host_upload_bytes"]
        legacy_input_bytes = ray_count * 32 * scans
        lidar_hits = sum(1 for h in last_scan["hits"] if h.get("hit"))
        out["gpu_lidar"] = {
            "scans": scans,
            "ray_count": ray_count,
            "last_hit_count": lidar_hits,
            "gpu_resident_input": bool(last_scan.get("gpu_resident_input")),
            "host_upload_delta": upload_delta,
            "legacy_equivalent_input_bytes": legacy_input_bytes,
            "input_reduction_ratio": (upload_delta / legacy_input_bytes) if legacy_input_bytes else None,
            "lidar_dispatch_delta": lidar_after["lidar_dispatches"] - lidar_before["lidar_dispatches"],
            "pattern_upload_delta": lidar_after["lidar_pattern_uploads"] - lidar_before["lidar_pattern_uploads"],
            "ray_io_buffer_bytes_before": lidar_before["ray_io_buffer_bytes"],
            "ray_io_buffer_bytes_after": lidar_after["ray_io_buffer_bytes"],
        }
        out["gpu_lidar_ok"] = bool(
            scans >= 32 and ray_count == 4096 and lidar_hits > 0
            and last_scan.get("gpu_resident_input")
            and out["gpu_lidar"]["lidar_dispatch_delta"] == scans
            and out["gpu_lidar"]["pattern_upload_delta"] <= 1
            and upload_delta < legacy_input_bytes // 100
            and lidar_after["ray_io_buffer_bytes"] == lidar_before["ray_io_buffer_bytes"]
        )

        out["final_stats"] = backend.stats()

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
                backend.close()
            except Exception as exc:
                out["backend_close_error"] = f"{type(exc).__name__}: {exc}"

    out["p17_scene_hardening_ready"] = bool(
        out["app_ready"] and out["stage_created"]
        and out["instancing_ok"] and out["prototype_shared_blas_ok"]
        and out["collision_enabled_ok"] and out["ignore_filter_ok"]
        and out["filtered_pairs_ok"] and out["collision_group_ok"]
        and out["moving_stress_ok"] and out["lifetime_ok"] and out["gpu_lidar_ok"]
        and "error" not in out and "backend_close_error" not in out
    )
    print("P17_SCENE_HARDENING=" + json.dumps(out, ensure_ascii=False, default=str), flush=True)
    app.post_uncancellable_quit(0 if out["p17_scene_hardening_ready"] else 20)


def report_uncaught(task):
    if task.cancelled():
        payload = {"p17_scene_hardening_ready": False, "error": "CancelledError"}
    else:
        exc = task.exception()
        if exc is None:
            return
        payload = {"p17_scene_hardening_ready": False,
                   "error": f"{type(exc).__name__}: {exc}"}
    print("P17_SCENE_HARDENING=" + json.dumps(payload, ensure_ascii=False), flush=True)
    try:
        omni.kit.app.get_app().post_uncancellable_quit(20)
    except Exception:
        pass


task = asyncio.ensure_future(main())
task.add_done_callback(report_uncaught)
