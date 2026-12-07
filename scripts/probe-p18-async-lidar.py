#!/usr/bin/env python3
import asyncio
import json
import math
import os
import struct
import sys
import time
from pathlib import Path

import omni.kit.app
import omni.usd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _bits(value):
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def _checksum(hits):
    value = 0
    for item in hits:
        if not item.get("hit"):
            continue
        object_id = int(item.get("object_id", 0))
        value ^= ((object_id * 0x9E3779B9) & 0xFFFFFFFF) ^ _bits(item["distance"])
        value &= 0xFFFFFFFF
    return value


async def main():
    app = omni.kit.app.get_app()
    out = {
        "app_ready": False,
        "stage_created": False,
        "timeline_pool_ok": False,
        "nonblocking_submit_ok": False,
        "pool_backpressure_ok": False,
        "gpu_output_ok": False,
        "gpu_consumer_ok": False,
        "explicit_readback_ok": False,
        "stale_handle_ok": False,
        "steady_state_ok": False,
        "p18_async_gpu_lidar_ready": False,
    }
    backend = None
    frames = []
    try:
        for _ in range(600):
            if app.is_app_ready():
                break
            await app.next_update_async()
        out["app_ready"] = bool(app.is_app_ready())

        from pxr import Gf, Sdf, UsdGeom, UsdPhysics
        from experiments.sensory_lite.ray_sensor_adapter import RaySensorAdapter
        from experiments.sensory_lite.vulkan_ray_backend import configure_async_stage_backend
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
            obj.GetPrim().CreateAttribute("semantic:label", Sdf.ValueTypeNames.String).Set(path.rsplit("/", 1)[-1])

        for index, (xyz, sid) in enumerate((
            ((10.0, 0.0, 1.0), 901), ((-10.0, 0.0, 1.0), 902),
            ((0.0, 10.0, 1.0), 903), ((0.0, -10.0, 1.0), 904),
        )):
            cube(f"/World/LidarWall{index}", xyz, sid)

        os.environ["ISAAC_RADEON_RAY_BACKEND"] = "vulkan"
        os.environ["ISAAC_RADEON_RAY_BACKEND_STRICT"] = "1"
        backend, metadata = configure_async_stage_backend(
            stage, slot_count=3, max_rays=4096)
        adapter = RaySensorAdapter()
        out["initial_metadata"] = metadata
        initial = backend.stats18()
        out["initial_stats18"] = initial
        out["timeline_pool_ok"] = bool(
            initial["slot_count"] == 3 and initial["max_rays"] == 4096
            and initial["submitted_sequence"] == 0
            and initial["frame_pool_allocated_bytes"] > 0
        )

        # P17-compatible synchronous path still exists on the P18-derived backend.
        known = adapter.cast((0, 0, 1), (1, 0, 0), max_distance=30.0)
        out["known_ray"] = known
        if not known.get("hit") or abs(float(known.get("distance")) - 9.0) > 0.08:
            raise RuntimeError(f"P18 inherited P17 ray path mismatch: {known}")

        pattern = (-12.0, -8.0, -4.0, 0.0, 4.0, 8.0, 12.0, 16.0)
        for z in (1.0, 1.01, 0.99):
            frames.append(adapter.submit_lidar_frame(
                (0.0, 0.0, z), azimuth_samples=512,
                vertical_angles=pattern, max_distance=30.0))

        after_submit = backend.stats18()
        out["after_submit_stats18"] = after_submit
        out["submitted_frames"] = [f.metadata() for f in frames]
        seqs = [f.sequence for f in frames]
        addresses = [f.result_device_address for f in frames]
        out["nonblocking_submit_ok"] = bool(
            seqs == sorted(seqs) and len(set(seqs)) == 3
            and len(set(f.slot for f in frames)) == 3
            and after_submit["submissions"] == 3
            and after_submit["nonblocking_submissions"] == 3
            and after_submit["timeline_wait_calls"] == 0
            and after_submit["full_readback_frames"] == 0
            and after_submit["full_readback_bytes"] == 0
            and after_submit["active_loans"] == 3
            and after_submit["peak_loans"] == 3
        )
        out["gpu_output_ok"] = bool(
            all(address > 0 for address in addresses)
            and len(set(addresses)) == 3
            and all(f.result_bytes == 4096 * 16 for f in frames)
            and after_submit["frame_pool_allocated_bytes"] == initial["frame_pool_allocated_bytes"]
        )

        try:
            adapter.submit_lidar_frame(
                (0.0, 0.0, 1.0), azimuth_samples=512,
                vertical_angles=pattern, max_distance=30.0)
            fourth_blocked = False
        except FramePoolFull:
            fourth_blocked = True
        after_full = backend.stats18()
        out["pool_backpressure_ok"] = bool(
            fourth_blocked and after_full["pool_full_events"] >= 1
            and after_full["active_loans"] == 3
        )

        summaries = []
        for frame in frames:
            if not frame.wait():
                raise RuntimeError("P18 frame wait unexpectedly timed out")
            summaries.append(frame.summary())
        out["summaries"] = summaries
        out["gpu_consumer_ok"] = bool(
            all(s["ray_count"] == 4096 and s["hit_count"] > 0
                and math.isfinite(s["min_distance"]) and s["min_distance"] > 0.0
                and not s["full_result_readback"] for s in summaries)
        )

        selected = frames[-1]
        scan = selected.readback()
        selected_summary = summaries[-1]
        hit_items = [item for item in scan["hits"] if item.get("hit")]
        min_distance = min(float(item["distance"]) for item in hit_items)
        readback_checksum = _checksum(scan["hits"])
        out["readback_compare"] = {
            "hit_count": len(hit_items),
            "min_distance": min_distance,
            "checksum": readback_checksum,
            "summary": selected_summary,
        }
        after_readback = backend.stats18()
        out["after_readback_stats18"] = after_readback
        out["explicit_readback_ok"] = bool(
            len(hit_items) == selected_summary["hit_count"]
            and abs(min_distance - selected_summary["min_distance"]) <= 1e-5
            and readback_checksum == selected_summary["checksum"]
            and after_readback["full_readback_frames"] == 1
            and after_readback["full_readback_bytes"] == selected.result_bytes
            and after_readback["summary_readback_bytes"] == 3 * 16
        )

        old_slot, old_sequence = frames[0].slot, frames[0].sequence
        frames[0].release()
        replacement = adapter.submit_lidar_frame(
            (0.0, 0.0, 1.02), azimuth_samples=512,
            vertical_angles=pattern, max_distance=30.0)
        if not replacement.wait():
            raise RuntimeError("replacement P18 frame wait failed")
        ready = __import__("ctypes").c_uint32(0)
        stale_rc = backend._lib.irv18_poll(
            backend._handle, old_slot, old_sequence, __import__("ctypes").byref(ready))
        out["stale_probe"] = {
            "old_slot": old_slot,
            "old_sequence": old_sequence,
            "replacement": replacement.metadata(),
            "native_rc": int(stale_rc),
        }
        out["stale_handle_ok"] = bool(
            replacement.slot == old_slot and replacement.sequence > old_sequence
            and int(stale_rc) != 0
        )
        replacement.release()
        frames = frames[1:]

        # Windowed steady state: maintain a bounded number of loans and only wait
        # when a slot is intentionally retired by the consumer.
        for frame in frames:
            frame.release()
        frames = []
        before_steady = backend.stats18()
        steady_frames = int(os.environ.get("P18_STEADY_FRAMES", "96"))
        window = []
        t0 = time.perf_counter()
        for i in range(steady_frames):
            while len(window) >= 3:
                oldest = window.pop(0)
                if not oldest.wait():
                    raise RuntimeError("steady-state oldest frame wait failed")
                oldest.release()
            frame = adapter.submit_lidar_frame(
                (0.0, 0.0, 1.0 + 0.005 * math.sin(i * 0.1)),
                azimuth_samples=512, vertical_angles=pattern,
                max_distance=30.0)
            window.append(frame)
        for frame in window:
            if not frame.wait():
                raise RuntimeError("steady-state drain wait failed")
            frame.release()
        elapsed = time.perf_counter() - t0
        after_steady = backend.stats18()
        out["steady_state"] = {
            "frames": steady_frames,
            "elapsed_s": elapsed,
            "frames_per_s": steady_frames / elapsed if elapsed > 0 else None,
            "stats_before": before_steady,
            "stats_after": after_steady,
            "full_readback_delta": after_steady["full_readback_bytes"] - before_steady["full_readback_bytes"],
            "allocation_delta": after_steady["frame_pool_allocated_bytes"] - before_steady["frame_pool_allocated_bytes"],
            "submission_delta": after_steady["submissions"] - before_steady["submissions"],
        }
        out["steady_state_ok"] = bool(
            steady_frames >= 64
            and out["steady_state"]["submission_delta"] == steady_frames
            and out["steady_state"]["full_readback_delta"] == 0
            and out["steady_state"]["allocation_delta"] == 0
            and after_steady["active_loans"] == 0
            and after_steady["nonblocking_submissions"] == after_steady["submissions"]
        )
        out["final_stats18"] = after_steady

    except BaseException as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        for frame in list(frames):
            try:
                frame.release()
            except Exception:
                pass
        if backend is not None:
            try:
                backend.close()
            except Exception as exc:
                out["backend_close_error"] = f"{type(exc).__name__}: {exc}"

    out["p18_async_gpu_lidar_ready"] = bool(
        out["app_ready"] and out["stage_created"] and out["timeline_pool_ok"]
        and out["nonblocking_submit_ok"] and out["pool_backpressure_ok"]
        and out["gpu_output_ok"] and out["gpu_consumer_ok"]
        and out["explicit_readback_ok"] and out["stale_handle_ok"]
        and out["steady_state_ok"]
        and "error" not in out and "backend_close_error" not in out
    )
    print("P18_ASYNC_GPU_LIDAR=" + json.dumps(out, ensure_ascii=False, default=str), flush=True)
    app.post_uncancellable_quit(0 if out["p18_async_gpu_lidar_ready"] else 20)


def report_uncaught(task):
    if task.cancelled():
        payload = {"p18_async_gpu_lidar_ready": False, "error": "CancelledError"}
    else:
        exc = task.exception()
        if exc is None:
            return
        payload = {"p18_async_gpu_lidar_ready": False,
                   "error": f"{type(exc).__name__}: {exc}"}
    print("P18_ASYNC_GPU_LIDAR=" + json.dumps(payload, ensure_ascii=False), flush=True)
    try:
        omni.kit.app.get_app().post_uncancellable_quit(20)
    except Exception:
        pass


task = asyncio.ensure_future(main())
task.add_done_callback(report_uncaught)
