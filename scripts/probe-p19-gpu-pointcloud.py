#!/usr/bin/env python3
import asyncio
import ctypes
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


def _checksum_points(points):
    value = 0
    for item in points:
        value ^= ((int(item["instance_id"]) * 0x9E3779B9) & 0xFFFFFFFF) ^ _bits(item["range"])
        value &= 0xFFFFFFFF
    return value


def _expected_xyz(origin, ray_index, azimuth_samples, vertical_angles, yaw_offset_deg, distance):
    vertical_index = int(ray_index) // int(azimuth_samples)
    azimuth_index = int(ray_index) - vertical_index * int(azimuth_samples)
    pitch = math.radians(float(vertical_angles[vertical_index]))
    yaw = math.radians(float(yaw_offset_deg)) + 2.0 * math.pi * azimuth_index / azimuth_samples
    cp = math.cos(pitch)
    direction = (cp * math.cos(yaw), cp * math.sin(yaw), math.sin(pitch))
    return tuple(float(origin[i]) + direction[i] * float(distance) for i in range(3))


async def main():
    app = omni.kit.app.get_app()
    out = {
        "app_ready": False,
        "stage_created": False,
        "point_pool_ok": False,
        "nonblocking_chain_ok": False,
        "pool_backpressure_ok": False,
        "gpu_compaction_ok": False,
        "frame_metadata_ok": False,
        "explicit_compact_readback_ok": False,
        "stale_handle_ok": False,
        "steady_state_ok": False,
        "p18_raw_readback_zero": False,
        "p19_gpu_pointcloud_ready": False,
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
        from experiments.sensory_lite.p19_pointcloud_backend import configure_pointcloud_stage_backend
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
        backend, metadata = configure_pointcloud_stage_backend(
            stage, slot_count=3, max_rays=4096)
        adapter = RaySensorAdapter()
        out["initial_metadata"] = metadata
        initial18 = backend.stats18()
        initial19 = backend.stats19()
        out["initial_stats18"] = initial18
        out["initial_stats19"] = initial19
        out["point_pool_ok"] = bool(
            initial19["slot_count"] == 3
            and initial19["max_rays"] == 4096
            and initial19["submitted_sequence"] == 0
            and initial19["point_pool_allocated_bytes"] > 0
        )

        pattern = (-12.0, -8.0, -4.0, 0.0, 4.0, 8.0, 12.0, 16.0)
        yaw_offset = 0.0
        metadata_expected = []
        for i, z in enumerate((1.0, 1.01, 0.99)):
            pose = (0.0, 0.0, z, 0.0, 0.0, 0.0, 1.0)
            frame_index = 100 + i
            sim_time = 2.0 + i * 0.01
            metadata_expected.append((frame_index, sim_time, pose))
            frames.append(adapter.submit_pointcloud_frame(
                (0.0, 0.0, z), azimuth_samples=512,
                vertical_angles=pattern, max_distance=30.0,
                yaw_offset_deg=yaw_offset, frame_index=frame_index,
                simulation_time=sim_time, sensor_pose=pose))

        after_submit18 = backend.stats18()
        after_submit19 = backend.stats19()
        out["after_submit_stats18"] = after_submit18
        out["after_submit_stats19"] = after_submit19
        frame_metadata = [f.metadata() for f in frames]
        out["submitted_frames"] = frame_metadata
        out["nonblocking_chain_ok"] = bool(
            [f.sequence for f in frames] == sorted(f.sequence for f in frames)
            and len(set(f.sequence for f in frames)) == 3
            and len(set(f.source_sequence for f in frames)) == 3
            and len(set(f.slot for f in frames)) == 3
            and len(set(f.point_device_address for f in frames)) == 3
            and len(set(f.valid_mask_device_address for f in frames)) == 3
            and all(f.point_device_address > 0 and f.valid_mask_device_address > 0 for f in frames)
            and all(f.point_stride == 32 and f.point_capacity == 4096 for f in frames)
            and after_submit18["submissions"] == 3
            and after_submit18["full_readback_frames"] == 0
            and after_submit18["full_readback_bytes"] == 0
            and after_submit19["submissions"] == 3
            and after_submit19["nonblocking_submissions"] == 3
            and after_submit19["gpu_dispatches"] == 3
            and after_submit19["point_readback_frames"] == 0
            and after_submit19["point_readback_bytes"] == 0
            and after_submit19["active_loans"] == 3
            and after_submit19["peak_loans"] == 3
        )
        out["frame_metadata_ok"] = all(
            m["frame_index"] == expected[0]
            and abs(m["simulation_time"] - expected[1]) <= 1e-12
            and tuple(m["sensor_pose"]) == expected[2]
            and m["representation"] == "compact-xyz-range-instance-ray-intensity-flags"
            and "result_device_address" not in m
            for m, expected in zip(frame_metadata, metadata_expected)
        )

        try:
            adapter.submit_pointcloud_frame(
                (0.0, 0.0, 1.0), azimuth_samples=512,
                vertical_angles=pattern, max_distance=30.0)
            fourth_blocked = False
        except FramePoolFull:
            fourth_blocked = True
        after_full18 = backend.stats18()
        out["pool_backpressure_ok"] = bool(
            fourth_blocked and after_full18["pool_full_events"] >= 1
            and after_full18["active_loans"] == 3
        )

        metas = []
        source_summaries = []
        for frame in frames:
            if not frame.wait():
                raise RuntimeError("P19 point frame wait unexpectedly timed out")
            metas.append(frame.meta())
            source_summaries.append(frame._source_frame.summary())
        out["point_meta"] = metas
        out["source_summaries"] = source_summaries
        out["gpu_compaction_ok"] = bool(
            all(m["ray_count"] == 4096 and m["hit_count"] > 0 and m["dropped"] == 0
                and not m["full_raw_readback"] for m in metas)
            and all(m["hit_count"] == s["hit_count"] for m, s in zip(metas, source_summaries))
        )

        selected = frames[-1]
        selected_source_summary = source_summaries[-1]
        compact = selected.readback()
        points = compact["points"]
        max_xyz_error = 0.0
        for point in points:
            expected = _expected_xyz(
                selected._source_frame.origin, point["ray_index"],
                selected._source_frame.azimuth_samples,
                selected._source_frame.vertical_angles,
                yaw_offset, point["range"])
            err = math.sqrt(sum((point[key] - expected[i]) ** 2
                                for i, key in enumerate(("x", "y", "z"))))
            max_xyz_error = max(max_xyz_error, err)
        min_range = min(float(p["range"]) for p in points)
        checksum = _checksum_points(points)
        out["compact_readback_compare"] = {
            "point_count": len(points),
            "min_range": min_range,
            "checksum": checksum,
            "max_xyz_error": max_xyz_error,
            "source_summary": selected_source_summary,
        }
        after_readback18 = backend.stats18()
        after_readback19 = backend.stats19()
        out["after_readback_stats18"] = after_readback18
        out["after_readback_stats19"] = after_readback19
        out["explicit_compact_readback_ok"] = bool(
            len(points) == selected_source_summary["hit_count"]
            and abs(min_range - selected_source_summary["min_distance"]) <= 1e-5
            and checksum == selected_source_summary["checksum"]
            and max_xyz_error <= 2e-4
            and all(p["flags"] & 1 for p in points)
            and all(abs(float(p["intensity"]) - 1.0) <= 1e-6 for p in points)
            and after_readback18["full_readback_frames"] == 0
            and after_readback18["full_readback_bytes"] == 0
            and after_readback19["point_readback_frames"] == 1
            and after_readback19["point_readback_bytes"] == len(points) * 32
        )

        old_slot = frames[0].slot
        old_sequence = frames[0].sequence
        frames[0].release()
        replacement = adapter.submit_pointcloud_frame(
            (0.0, 0.0, 1.02), azimuth_samples=512,
            vertical_angles=pattern, max_distance=30.0,
            frame_index=200, simulation_time=3.0,
            sensor_pose=(0.0, 0.0, 1.02, 0.0, 0.0, 0.0, 1.0))
        if not replacement.wait():
            raise RuntimeError("replacement P19 point frame wait failed")
        ready = ctypes.c_uint32(0)
        stale_rc = backend._lib.irv19_poll(
            backend._handle, old_slot, old_sequence, ctypes.byref(ready))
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

        for frame in frames:
            frame.release()
        frames = []

        before_steady18 = backend.stats18()
        before_steady19 = backend.stats19()
        steady_frames = int(os.environ.get("P19_STEADY_FRAMES", "96"))
        window = []
        t0 = time.perf_counter()
        for i in range(steady_frames):
            while len(window) >= 3:
                oldest = window.pop(0)
                if not oldest.wait():
                    raise RuntimeError("steady-state P19 oldest frame wait failed")
                oldest.release()
            z = 1.0 + 0.005 * math.sin(i * 0.1)
            frame = adapter.submit_pointcloud_frame(
                (0.0, 0.0, z), azimuth_samples=512,
                vertical_angles=pattern, max_distance=30.0,
                frame_index=1000 + i, simulation_time=10.0 + i / 60.0,
                sensor_pose=(0.0, 0.0, z, 0.0, 0.0, 0.0, 1.0))
            window.append(frame)
        for frame in window:
            if not frame.wait():
                raise RuntimeError("steady-state P19 drain wait failed")
            frame.release()
        elapsed = time.perf_counter() - t0
        after_steady18 = backend.stats18()
        after_steady19 = backend.stats19()
        out["steady_state"] = {
            "frames": steady_frames,
            "elapsed_s": elapsed,
            "frames_per_s": steady_frames / elapsed if elapsed > 0 else None,
            "p18_full_raw_readback_delta": after_steady18["full_readback_bytes"] - before_steady18["full_readback_bytes"],
            "p18_allocation_delta": after_steady18["frame_pool_allocated_bytes"] - before_steady18["frame_pool_allocated_bytes"],
            "p19_point_readback_delta": after_steady19["point_readback_bytes"] - before_steady19["point_readback_bytes"],
            "p19_allocation_delta": after_steady19["point_pool_allocated_bytes"] - before_steady19["point_pool_allocated_bytes"],
            "p19_submission_delta": after_steady19["submissions"] - before_steady19["submissions"],
        }
        out["steady_state_ok"] = bool(
            steady_frames >= 64
            and out["steady_state"]["p19_submission_delta"] == steady_frames
            and out["steady_state"]["p18_full_raw_readback_delta"] == 0
            and out["steady_state"]["p18_allocation_delta"] == 0
            and out["steady_state"]["p19_point_readback_delta"] == 0
            and out["steady_state"]["p19_allocation_delta"] == 0
            and after_steady18["active_loans"] == 0
            and after_steady19["active_loans"] == 0
            and after_steady19["nonblocking_submissions"] == after_steady19["submissions"]
            and after_steady19["gpu_dispatches"] == after_steady19["submissions"]
            and after_steady19["release_before_ready"] == 0
        )
        out["final_stats18"] = after_steady18
        out["final_stats19"] = after_steady19
        out["p18_raw_readback_zero"] = bool(
            after_steady18["full_readback_frames"] == 0
            and after_steady18["full_readback_bytes"] == 0
        )

    except BaseException as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        for frame in list(frames):
            try:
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

    out["p19_gpu_pointcloud_ready"] = bool(
        out["app_ready"] and out["stage_created"] and out["point_pool_ok"]
        and out["nonblocking_chain_ok"] and out["pool_backpressure_ok"]
        and out["gpu_compaction_ok"] and out["frame_metadata_ok"]
        and out["explicit_compact_readback_ok"] and out["stale_handle_ok"]
        and out["steady_state_ok"] and out["p18_raw_readback_zero"]
        and "error" not in out and "backend_close_error" not in out
    )
    print("P19_GPU_POINTCLOUD=" + json.dumps(out, ensure_ascii=False, default=str), flush=True)
    app.post_uncancellable_quit(0 if out["p19_gpu_pointcloud_ready"] else 21)


def report_uncaught(task):
    if task.cancelled():
        payload = {"p19_gpu_pointcloud_ready": False, "error": "CancelledError"}
    else:
        exc = task.exception()
        if exc is None:
            return
        payload = {"p19_gpu_pointcloud_ready": False,
                   "error": f"{type(exc).__name__}: {exc}"}
    print("P19_GPU_POINTCLOUD=" + json.dumps(payload, ensure_ascii=False), flush=True)
    try:
        omni.kit.app.get_app().post_uncancellable_quit(21)
    except Exception:
        pass


task = asyncio.ensure_future(main())
task.add_done_callback(report_uncaught)
