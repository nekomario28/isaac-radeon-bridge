#!/usr/bin/env python3
import asyncio
import ctypes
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


async def drain_retirement(backend, app, limit=600):
    for _ in range(limit):
        backend.collect_retired()
        stats = backend.stats21()
        if stats["active_external_loans"] == 0 and stats["pending_retire_count"] == 0:
            return stats
        await app.next_update_async()
    return backend.stats21()


async def main():
    app = omni.kit.app.get_app()
    out = {
        "app_ready": False,
        "stage_created": False,
        "external_caps_ok": False,
        "three_external_loans_ok": False,
        "pool_backpressure_ok": False,
        "out_of_order_completion_ok": False,
        "cancellation_retirement_ok": False,
        "stale_generation_ok": False,
        "as_retirement_ok": False,
        "scene_drain_zero": False,
        "device_wait_idle_zero": False,
        "bounded_retire_ok": False,
        "p18_raw_readback_zero": False,
        "p19_point_readback_zero": False,
        "allocation_stable": False,
        "final_retirement_empty": False,
        "p21_retirement_ready": False,
    }
    backend = None
    loose_frames = []
    try:
        for _ in range(600):
            if app.is_app_ready():
                break
            await app.next_update_async()
        out["app_ready"] = bool(app.is_app_ready())

        from pxr import Gf, Sdf, UsdGeom, UsdPhysics
        from experiments.sensory_lite.ray_sensor_adapter import RaySensorAdapter
        from experiments.sensory_lite.p21_retirement_backend import (
            configure_retirement_stage_backend,
        )
        from experiments.sensory_lite.vulkan_scene_cache_p18 import FramePoolFull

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

        def cube(path, xyz, sid):
            obj = UsdGeom.Cube.Define(stage, path)
            obj.CreateSizeAttr(2.0)
            obj.AddTranslateOp().Set(Gf.Vec3d(*xyz))
            UsdPhysics.CollisionAPI.Apply(obj.GetPrim()).CreateCollisionEnabledAttr(True)
            obj.GetPrim().CreateAttribute("semantic:id", Sdf.ValueTypeNames.Int).Set(int(sid))
            return obj

        for index, (xyz, sid) in enumerate((
            ((10.0, 0.0, 1.0), 1001), ((-10.0, 0.0, 1.0), 1002),
            ((0.0, 10.0, 1.0), 1003), ((0.0, -10.0, 1.0), 1004),
        )):
            cube(f"/World/P21Wall{index}", xyz, sid)

        topo = UsdGeom.Mesh.Define(stage, "/World/P21TopologyMesh")
        topo.CreatePointsAttr([
            Gf.Vec3f(3.0, 3.0, 0.0), Gf.Vec3f(4.0, 3.0, 0.0),
            Gf.Vec3f(4.0, 4.0, 0.0), Gf.Vec3f(3.0, 4.0, 0.0),
        ])
        topo.CreateFaceVertexCountsAttr([3])
        topo.CreateFaceVertexIndicesAttr([0, 1, 2])
        UsdPhysics.CollisionAPI.Apply(topo.GetPrim()).CreateCollisionEnabledAttr(True)
        topo.GetPrim().CreateAttribute("semantic:id", Sdf.ValueTypeNames.Int).Set(1099)

        os.environ["ISAAC_RADEON_RAY_BACKEND"] = "vulkan"
        os.environ["ISAAC_RADEON_RAY_BACKEND_STRICT"] = "1"
        backend, metadata = configure_retirement_stage_backend(
            stage, slot_count=3, max_rays=4096)
        adapter = RaySensorAdapter()
        out["initial_metadata"] = metadata
        caps = backend.interop_caps()
        out["caps"] = caps
        out["external_caps_ok"] = bool(
            caps["opaque_memory_exportable"] and caps["opaque_memory_importable"]
            and caps["opaque_semaphore_exportable"]
            and caps["opaque_semaphore_importable"])
        if not out["external_caps_ok"]:
            raise RuntimeError(f"required P21 OPAQUE_FD capabilities missing: {caps}")

        initial18 = backend.stats18()
        initial19 = backend.stats19()
        initial21 = backend.stats21()
        out["initial_stats18"] = initial18
        out["initial_stats19"] = initial19
        out["initial_stats21"] = initial21
        pattern = (-12.0, -8.0, -4.0, 0.0, 4.0, 8.0, 12.0, 16.0)

        # Hold all three producer slots externally. The fourth producer frame
        # must remain blocked even if the GPU point commands themselves finish.
        frames = []
        leases = []
        for i in range(3):
            frame = adapter.submit_pointcloud_frame(
                (0.0, 0.0, 1.0), azimuth_samples=512,
                vertical_angles=pattern, max_distance=30.0,
                frame_index=2100 + i, simulation_time=21.0 + i * 0.01,
                sensor_pose=(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
            frames.append(frame)
            loose_frames.append(frame)
            leases.append(backend.export_pointcloud_frame(frame))
        held21 = backend.stats21()
        out["held_stats21"] = held21
        out["held_descriptors"] = [lease.metadata(False) for lease in leases]
        out["three_external_loans_ok"] = bool(
            len({lease.slot for lease in leases}) == 3
            and len({lease.token for lease in leases}) == 3
            and held21["active_external_loans"] == 3
            and all(os.fstat(lease.point_fd).st_ino > 0 for lease in leases)
            and all(os.fstat(lease.meta_fd).st_ino > 0 for lease in leases)
            and all(os.fstat(lease.semaphore_fd).st_ino > 0 for lease in leases))

        try:
            adapter.submit_pointcloud_frame(
                (0.0, 0.0, 1.0), azimuth_samples=512,
                vertical_angles=pattern, max_distance=30.0)
            out["pool_backpressure_ok"] = False
        except FramePoolFull:
            out["pool_backpressure_ok"] = True

        # Complete consumers deliberately in an order different from producer
        # generation order. Each slot has its own external timeline.
        completion_order = [2, 0, 1]
        imported = []
        all_equal = True
        retire_values = []
        old_key = (leases[0].slot, leases[0].sequence, leases[0].generation)
        for index in completion_order:
            result = leases[index].consume()
            meta = frames[index].meta()
            source = frames[index]._source_frame.summary()
            imported.append({
                "producer_index": index,
                "slot": leases[index].slot,
                "generation": leases[index].generation,
                "retire_value": result["retire_value"],
                "count": result["count"],
                "min_range": result["min_range"],
                "checksum": result["checksum"],
                "producer_checksum": source["checksum"],
            })
            retire_values.append(result["retire_value"])
            all_equal = all_equal and bool(
                result["count"] == meta["hit_count"] == source["hit_count"]
                and result["checksum"] == source["checksum"]
                and abs(result["min_range"] - source["min_distance"]) <= 1e-5
                and result["payload_host_copy"] is False)
        out["out_of_order"] = imported
        out["out_of_order_completion_ok"] = bool(
            all_equal and [item["producer_index"] for item in imported] == completion_order
            and retire_values == sorted(retire_values)
            and len(set(retire_values)) == 3)

        # Native producer reacquire may already be complete, but source frame
        # objects remain loaned until explicit collect() observes retirement.
        try:
            adapter.submit_pointcloud_frame(
                (0.0, 0.0, 1.0), azimuth_samples=512,
                vertical_angles=pattern, max_distance=30.0)
            out["reuse_before_collect_blocked"] = False
        except FramePoolFull:
            out["reuse_before_collect_blocked"] = True

        after_three = await drain_retirement(backend, app)
        out["after_three_retire_stats21"] = after_three
        for frame in frames:
            if frame in loose_frames and getattr(frame, "_released", False):
                loose_frames.remove(frame)
        out["out_of_order_completion_ok"] = bool(
            out["out_of_order_completion_ok"]
            and out["reuse_before_collect_blocked"]
            and after_three["active_external_loans"] == 0
            and after_three["pending_retire_count"] == 0)

        # Reuse the first old slot, then prove the forgotten generation cannot
        # be polled again. The fresh generation is cancelled without a consumer;
        # cancellation must still wait for producer release->reacquire retirement.
        replacement = None
        replacement_lease = None
        for attempt in range(3):
            candidate = adapter.submit_pointcloud_frame(
                (0.0, 0.0, 1.0), azimuth_samples=512,
                vertical_angles=pattern, max_distance=30.0,
                frame_index=2200 + attempt, simulation_time=22.0 + attempt * 0.01,
                sensor_pose=(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
            loose_frames.append(candidate)
            candidate_lease = backend.export_pointcloud_frame(candidate)
            if candidate.slot == old_key[0]:
                replacement = candidate
                replacement_lease = candidate_lease
                break
            candidate_lease.cancel()
            await drain_retirement(backend, app)
            if getattr(candidate, "_released", False) and candidate in loose_frames:
                loose_frames.remove(candidate)
        if replacement is None:
            raise RuntimeError("P21 could not force the old slot through a fresh generation")

        stale_flag = ctypes.c_uint32(0)
        stale_rc = backend._lib.irv21_poll_lease(
            backend._handle, old_key[0], old_key[1], old_key[2], ctypes.byref(stale_flag))
        out["stale_generation_ok"] = bool(
            stale_rc != 0 and replacement_lease.generation > old_key[2])
        out["replacement_generation"] = {
            "old": {"slot": old_key[0], "sequence": old_key[1], "generation": old_key[2]},
            "new": {"slot": replacement_lease.slot, "sequence": replacement_lease.sequence,
                    "generation": replacement_lease.generation},
        }

        replacement_lease.cancel()
        source_held_after_cancel = not getattr(replacement, "_released", False)
        cancelled_stats = await drain_retirement(backend, app)
        source_released_after_retire = bool(getattr(replacement, "_released", False))
        if source_released_after_retire and replacement in loose_frames:
            loose_frames.remove(replacement)
        out["cancellation_stats21"] = cancelled_stats
        out["cancellation_retirement_ok"] = bool(
            source_held_after_cancel and source_released_after_retire
            and cancelled_stats["cancellations"] >= 1
            and cancelled_stats["active_external_loans"] == 0)

        # Topology-changing mesh updates force BLAS replacement and TLAS rebuild.
        # Keep a P19 frame loan outstanding while each mutation enters native
        # sync; P21 must not use P18 wait_latest or vkDeviceWaitIdle to make it safe.
        before_mut18 = backend.stats18()
        before_mut21 = backend.stats21()
        before_scene = backend.stats()
        mutation_evidence = []
        for i in range(6):
            frame = adapter.submit_pointcloud_frame(
                (0.0, 0.0, 1.0), azimuth_samples=512,
                vertical_angles=pattern, max_distance=30.0,
                frame_index=2300 + i, simulation_time=23.0 + i * 0.01,
                sensor_pose=(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
            loose_frames.append(frame)
            if i % 2 == 0:
                topo.GetFaceVertexCountsAttr().Set([3, 3])
                topo.GetFaceVertexIndicesAttr().Set([0, 1, 2, 0, 2, 3])
            else:
                topo.GetFaceVertexCountsAttr().Set([3])
                topo.GetFaceVertexIndicesAttr().Set([0, 1, 2])
            sync = backend.sync()
            mutation_evidence.append(sync)
            if not frame.ready():
                frame.wait()
            frame.release()
            loose_frames.remove(frame)
        backend.collect_retired()
        after_mut18 = backend.stats18()
        after_mut21 = backend.stats21()
        after_scene = backend.stats()
        out["mutation_evidence"] = mutation_evidence
        out["mutation_stats"] = {
            "before18": before_mut18, "after18": after_mut18,
            "before21": before_mut21, "after21": after_mut21,
            "before_scene": before_scene, "after_scene": after_scene,
        }
        out["scene_drain_zero"] = bool(
            after_mut18["scene_drain_wait_calls"] == before_mut18["scene_drain_wait_calls"])
        out["device_wait_idle_zero"] = bool(
            after_mut21["device_wait_idle_calls"] == before_mut21["device_wait_idle_calls"])
        out["as_retirement_ok"] = bool(
            after_mut21["blas_replacement_retires"] - before_mut21["blas_replacement_retires"] >= 6
            and after_mut21["tlas_replacement_retires"] - before_mut21["tlas_replacement_retires"] >= 6
            and after_scene["blas_builds"] - before_scene["blas_builds"] >= 6
            and after_scene["tlas_builds"] - before_scene["tlas_builds"] >= 6)

        # Warm steady-state generations. No producer payload readback and no
        # P18/P19 pool allocation growth are allowed.
        warm18 = backend.stats18()
        warm19 = backend.stats19()
        warm21 = backend.stats21()
        steady = []
        steady_count = int(os.environ.get("P21_STEADY_IMPORTS", "24"))
        for i in range(steady_count):
            z = 1.0 + 0.003 * math.sin(i * 0.27)
            frame = adapter.submit_pointcloud_frame(
                (0.0, 0.0, z), azimuth_samples=512,
                vertical_angles=pattern, max_distance=30.0,
                frame_index=2400 + i, simulation_time=24.0 + i * 0.01,
                sensor_pose=(0.0, 0.0, z, 0.0, 0.0, 0.0, 1.0))
            loose_frames.append(frame)
            lease = backend.export_pointcloud_frame(frame)
            result = lease.consume()
            steady.append({"slot": lease.slot, "generation": lease.generation,
                           "count": result["count"], "checksum": result["checksum"],
                           "retire_value": result["retire_value"]})
            final_iter = await drain_retirement(backend, app)
            if getattr(frame, "_released", False) and frame in loose_frames:
                loose_frames.remove(frame)
            if final_iter["active_external_loans"] != 0:
                raise RuntimeError(f"P21 steady lease did not retire at {i}: {final_iter}")
        final18 = backend.stats18()
        final19 = backend.stats19()
        final21 = backend.stats21()
        out["steady"] = steady
        out["steady_count"] = steady_count
        out["final_stats18"] = final18
        out["final_stats19"] = final19
        out["final_stats21"] = final21

        out["p18_raw_readback_zero"] = bool(
            final18["full_readback_frames"] == 0 and final18["full_readback_bytes"] == 0)
        out["p19_point_readback_zero"] = bool(
            final19["point_readback_frames"] == 0 and final19["point_readback_bytes"] == 0)
        out["allocation_stable"] = bool(
            final18["frame_pool_allocated_bytes"] == warm18["frame_pool_allocated_bytes"]
            and final19["point_pool_allocated_bytes"] == warm19["point_pool_allocated_bytes"])
        out["bounded_retire_ok"] = bool(
            held21["active_external_loans"] == held21["slot_count"] == 3
            and final21["peak_retire_count"] <= final21["max_retire_records"]
            and final21["peak_retire_bytes"] <= final21["max_retire_bytes"]
            and final21["backpressure_events"] == 0)
        out["final_retirement_empty"] = bool(
            final21["active_external_loans"] == 0
            and final21["pending_retire_count"] == 0
            and final21["pending_retire_bytes"] == 0
            and final18["active_loans"] == 0
            and final19["active_loans"] == 0)
        out["device_wait_idle_zero"] = bool(
            out["device_wait_idle_zero"]
            and final21["device_wait_idle_calls"] == initial21["device_wait_idle_calls"]
            and final21["forced_drain_count"] == 0)
        out["scene_drain_zero"] = bool(
            out["scene_drain_zero"]
            and final18["scene_drain_wait_calls"] == initial18["scene_drain_wait_calls"])

    except BaseException as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        for frame in reversed(loose_frames):
            try:
                if not getattr(frame, "_released", True):
                    if not frame.ready():
                        frame.wait()
                    frame.release()
            except Exception:
                pass
        if backend is not None:
            try:
                backend.close()
            except Exception as exc:
                out["backend_close_error"] = f"{type(exc).__name__}: {exc}"

    out["p21_retirement_ready"] = bool(
        out["app_ready"] and out["stage_created"] and out["external_caps_ok"]
        and out["three_external_loans_ok"] and out["pool_backpressure_ok"]
        and out["out_of_order_completion_ok"] and out["cancellation_retirement_ok"]
        and out["stale_generation_ok"] and out["as_retirement_ok"]
        and out["scene_drain_zero"] and out["device_wait_idle_zero"]
        and out["bounded_retire_ok"] and out["p18_raw_readback_zero"]
        and out["p19_point_readback_zero"] and out["allocation_stable"]
        and out["final_retirement_empty"]
        and "error" not in out and "backend_close_error" not in out)
    print("P21_DEFERRED_RETIREMENT=" + json.dumps(out, ensure_ascii=False, default=str), flush=True)
    app.post_uncancellable_quit(0 if out["p21_retirement_ready"] else 21)


def report_uncaught(task):
    if task.cancelled():
        payload = {"p21_retirement_ready": False, "error": "CancelledError"}
    else:
        exc = task.exception()
        if exc is None:
            return
        payload = {"p21_retirement_ready": False,
                   "error": f"{type(exc).__name__}: {exc}"}
    print("P21_DEFERRED_RETIREMENT=" + json.dumps(payload, ensure_ascii=False), flush=True)
    try:
        omni.kit.app.get_app().post_uncancellable_quit(21)
    except Exception:
        pass


task = asyncio.ensure_future(main())
task.add_done_callback(report_uncaught)
