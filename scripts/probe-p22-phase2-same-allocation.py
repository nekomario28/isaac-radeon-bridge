#!/usr/bin/env python3
import asyncio
import json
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
        "caps_ok": False,
        "failure_recovery_safe": False,
        "three_loans": False,
        "out_of_order_2_0_1": False,
        "same_allocation_dual_export": False,
        "point_exact": False,
        "meta_exact": False,
        "dma_summary_parity": False,
        "reuse_before_collect_blocked": False,
        "producer_payload_readback_zero": False,
        "allocation_stable": False,
        "device_wait_idle_zero": False,
        "final_retirement_empty": False,
        "p22_phase2_ready": False,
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
        from experiments.sensory_lite.p22_transport_backend import configure_transport_stage_backend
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

        for index, (xyz, sid) in enumerate((
            ((10.0, 0.0, 1.0), 2201), ((-10.0, 0.0, 1.0), 2202),
            ((0.0, 10.0, 1.0), 2203), ((0.0, -10.0, 1.0), 2204),
        )):
            cube(f"/World/P22Wall{index}", xyz, sid)

        os.environ["ISAAC_RADEON_RAY_BACKEND"] = "vulkan"
        os.environ["ISAAC_RADEON_RAY_BACKEND_STRICT"] = "1"
        backend, metadata = configure_transport_stage_backend(
            stage, slot_count=3, max_rays=4096)
        adapter = RaySensorAdapter()
        out["initial_metadata"] = metadata
        caps = backend.interop_caps()
        out["caps"] = caps
        out["caps_ok"] = bool(
            caps["opaque_memory_exportable"] and caps["opaque_memory_importable"]
            and caps["opaque_semaphore_exportable"] and caps["opaque_semaphore_importable"]
            and caps["dma_buf_extension"] and caps["dma_buf_exportable"]
            and caps["dma_buf_importable"])
        if not out["caps_ok"]:
            raise RuntimeError(f"required P22 dual transport capabilities missing: {caps}")

        before18 = backend.stats18()
        before19 = backend.stats19()
        before21 = backend.stats21()
        pattern = (-12.0, -8.0, -4.0, 0.0, 4.0, 8.0, 12.0, 16.0)

        # Transactional failure-safety Gate: force a failure only after the
        # OPAQUE capture has completed and released ownership back to EXTERNAL.
        # Native P22 must hand the reached timeline value to canonical P21,
        # which performs cancellation/reacquire/retirement. No duplicate P22
        # lifetime state is allowed.
        failure_frame = adapter.submit_pointcloud_frame(
            (0.0, 0.0, 1.0), azimuth_samples=512,
            vertical_angles=pattern, max_distance=30.0,
            frame_index=3199, simulation_time=31.99,
            sensor_pose=(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
        loose_frames.append(failure_frame)
        failure_lease = backend.export_pointcloud_frame(failure_frame)
        failure_observed = False
        os.environ["ISAAC_RADEON_P22_FAIL_AFTER_STAGE"] = "opaque"
        try:
            failure_lease.consume()
        except RuntimeError as exc:
            failure_observed = "P22 injected failure after OPAQUE capture" in str(exc)
            out["failure_error"] = str(exc)
        finally:
            os.environ.pop("ISAAC_RADEON_P22_FAIL_AFTER_STAGE", None)
        if not failure_observed:
            raise RuntimeError("P22 transactional failure injection was not observed")
        failure_lease.close()
        failure_final = await drain_retirement(backend, app)
        failure_after21 = backend.stats21()
        if getattr(failure_frame, "_released", False) and failure_frame in loose_frames:
            loose_frames.remove(failure_frame)
        out["failure_stats21"] = failure_after21
        out["failure_recovery_safe"] = bool(
            failure_observed
            and getattr(failure_frame, "_released", False)
            and failure_final["active_external_loans"] == 0
            and failure_final["pending_retire_count"] == 0
            and failure_final["pending_retire_bytes"] == 0
            and failure_after21["cancellations"] == before21["cancellations"] + 1
            and failure_after21["reacquire_submissions"] == before21["reacquire_submissions"] + 1
            and failure_after21["device_wait_idle_calls"] == before21["device_wait_idle_calls"])
        if not out["failure_recovery_safe"]:
            raise RuntimeError("P22 transactional failure recovery invariant failed")

        frames = []
        leases = []
        for i in range(3):
            frame = adapter.submit_pointcloud_frame(
                (0.0, 0.0, 1.0), azimuth_samples=512,
                vertical_angles=pattern, max_distance=30.0,
                frame_index=3200 + i, simulation_time=32.0 + i * 0.01,
                sensor_pose=(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
            frames.append(frame)
            loose_frames.append(frame)
            leases.append(backend.export_pointcloud_frame(frame))
        held = backend.stats21()
        out["three_loans"] = bool(
            held["active_external_loans"] == 3
            and len({lease.slot for lease in leases}) == 3
            and len({lease.generation for lease in leases}) >= 1)

        try:
            adapter.submit_pointcloud_frame(
                (0.0, 0.0, 1.0), azimuth_samples=512,
                vertical_angles=pattern, max_distance=30.0)
            out["fourth_blocked"] = False
        except FramePoolFull:
            out["fourth_blocked"] = True

        order = [2, 0, 1]
        results = []
        semantic_ok = True
        exact_ok = True
        total_consumer_readback = 0
        for index in order:
            result = leases[index].consume()
            meta = frames[index].meta()
            source = frames[index]._source_frame.summary()
            semantic_ok = semantic_ok and bool(
                result["count"] == meta["hit_count"] == source["hit_count"]
                and result["checksum"] == source["checksum"]
                and abs(result["min_range"] - source["min_distance"]) <= 1e-5)
            exact_ok = exact_ok and bool(
                result["same_allocation_dual_export"]
                and result["point_exact"] and result["meta_exact"]
                and result["dma_summary_ok"]
                and result["producer_payload_readback_bytes"] == 0)
            total_consumer_readback += result["consumer_evidence_readback_bytes"]
            results.append({
                "producer_index": index,
                "slot": leases[index].slot,
                "generation": leases[index].generation,
                "count": result["count"],
                "checksum": result["checksum"],
                "point_bytes_compared": result["point_bytes_compared"],
                "meta_bytes_compared": result["meta_bytes_compared"],
                "consumer_evidence_readback_bytes": result["consumer_evidence_readback_bytes"],
                "retire_value": result["retire_value"],
            })

        out["transport_results"] = results
        out["consumer_evidence_readback_bytes"] = total_consumer_readback
        out["out_of_order_2_0_1"] = bool([x["producer_index"] for x in results] == order)
        out["same_allocation_dual_export"] = exact_ok
        out["point_exact"] = exact_ok
        out["meta_exact"] = exact_ok
        out["dma_summary_parity"] = semantic_ok

        try:
            adapter.submit_pointcloud_frame(
                (0.0, 0.0, 1.0), azimuth_samples=512,
                vertical_angles=pattern, max_distance=30.0)
            out["reuse_before_collect_blocked"] = False
        except FramePoolFull:
            out["reuse_before_collect_blocked"] = True

        final21 = await drain_retirement(backend, app)
        for frame in frames:
            if getattr(frame, "_released", False) and frame in loose_frames:
                loose_frames.remove(frame)
        after18 = backend.stats18()
        after19 = backend.stats19()
        after21 = backend.stats21()
        out["before_stats18"] = before18
        out["after_stats18"] = after18
        out["before_stats19"] = before19
        out["after_stats19"] = after19
        out["before_stats21"] = before21
        out["after_stats21"] = after21
        out["final_stats21"] = final21

        out["producer_payload_readback_zero"] = bool(
            after18["full_readback_frames"] == before18["full_readback_frames"]
            and after18["full_readback_bytes"] == before18["full_readback_bytes"]
            and after19["point_readback_frames"] == before19["point_readback_frames"]
            and after19["point_readback_bytes"] == before19["point_readback_bytes"])
        out["allocation_stable"] = bool(
            after18["frame_pool_allocated_bytes"] == before18["frame_pool_allocated_bytes"]
            and after19["point_pool_allocated_bytes"] == before19["point_pool_allocated_bytes"])
        out["device_wait_idle_zero"] = bool(
            after21["device_wait_idle_calls"] == before21["device_wait_idle_calls"])
        out["final_retirement_empty"] = bool(
            final21["active_external_loans"] == 0
            and final21["pending_retire_count"] == 0
            and final21["pending_retire_bytes"] == 0)

        out["p22_phase2_ready"] = all((
            out["app_ready"], out["stage_created"], out["caps_ok"],
            out["failure_recovery_safe"], out["three_loans"],
            out["fourth_blocked"], out["out_of_order_2_0_1"],
            out["same_allocation_dual_export"], out["point_exact"], out["meta_exact"],
            out["dma_summary_parity"], out["reuse_before_collect_blocked"],
            out["producer_payload_readback_zero"], out["allocation_stable"],
            out["device_wait_idle_zero"], out["final_retirement_empty"],
        ))
        if not out["p22_phase2_ready"]:
            raise RuntimeError("P22 Phase 2 invariant failed")
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        os.environ.pop("ISAAC_RADEON_P22_FAIL_AFTER_STAGE", None)
        if backend is not None:
            for frame in list(loose_frames):
                try:
                    if not getattr(frame, "_released", True):
                        frame.release()
                except Exception:
                    pass
            try:
                backend.close()
            except Exception as exc:
                out["close_error"] = f"{type(exc).__name__}: {exc}"
        print("P22_PHASE2_PARITY=" + json.dumps(out, sort_keys=True))
        print("PASS_P22_PHASE2_SAME_ALLOCATION_PARITY" if out.get("p22_phase2_ready")
              else "FAIL_P22_PHASE2_SAME_ALLOCATION_PARITY")
        await app.next_update_async()
        app.post_quit(0 if out.get("p22_phase2_ready") else 2)


asyncio.ensure_future(main())
