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


async def main():
    app = omni.kit.app.get_app()
    out = {
        "app_ready": False,
        "stage_created": False,
        "external_caps_ok": False,
        "export_descriptor_ok": False,
        "gpu_timeline_chain_ok": False,
        "imported_summary_ok": False,
        "ros_descriptor_ok": False,
        "closed_descriptor_rejected": False,
        "released_frame_rejected": False,
        "repeat_import_ok": False,
        "p18_raw_readback_zero": False,
        "p19_point_readback_zero": False,
        "allocation_stable": False,
        "p20_zero_copy_ready": False,
    }
    backend = None
    live = []
    try:
        for _ in range(600):
            if app.is_app_ready():
                break
            await app.next_update_async()
        out["app_ready"] = bool(app.is_app_ready())

        from pxr import Gf, Sdf, UsdGeom, UsdPhysics
        from experiments.sensory_lite.ray_sensor_adapter import RaySensorAdapter
        from experiments.sensory_lite.p20_zero_copy_backend import configure_zero_copy_stage_backend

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
            obj.GetPrim().CreateAttribute("semantic:label", Sdf.ValueTypeNames.String).Set(
                path.rsplit("/", 1)[-1])

        for index, (xyz, sid) in enumerate((
            ((10.0, 0.0, 1.0), 901), ((-10.0, 0.0, 1.0), 902),
            ((0.0, 10.0, 1.0), 903), ((0.0, -10.0, 1.0), 904),
        )):
            cube(f"/World/P20Wall{index}", xyz, sid)

        os.environ["ISAAC_RADEON_RAY_BACKEND"] = "vulkan"
        os.environ["ISAAC_RADEON_RAY_BACKEND_STRICT"] = "1"
        backend, metadata = configure_zero_copy_stage_backend(
            stage, slot_count=3, max_rays=4096)
        adapter = RaySensorAdapter()
        out["initial_metadata"] = metadata
        caps = backend.interop_caps()
        out["caps"] = caps
        out["external_caps_ok"] = bool(
            caps["opaque_memory_exportable"] and caps["opaque_memory_importable"]
            and caps["opaque_semaphore_exportable"]
            and caps["opaque_semaphore_importable"]
        )
        if not out["external_caps_ok"]:
            raise RuntimeError(f"required OPAQUE_FD interop capabilities missing: {caps}")

        initial18 = backend.stats18()
        initial19 = backend.stats19()
        out["initial_stats18"] = initial18
        out["initial_stats19"] = initial19
        pattern = (-12.0, -8.0, -4.0, 0.0, 4.0, 8.0, 12.0, 16.0)

        # Export immediately after submit: no producer wait/meta/readback is
        # allowed before the distinct logical-device consumer is submitted.
        frame = adapter.submit_pointcloud_frame(
            (0.0, 0.0, 1.0), azimuth_samples=512,
            vertical_angles=pattern, max_distance=30.0,
            frame_index=500, simulation_time=5.0,
            sensor_pose=(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
        live.append(frame)
        before_export18 = backend.stats18()
        exported = backend.export_pointcloud_frame(frame)
        live.append(exported)
        after_export18 = backend.stats18()

        fd_ok = True
        fd_stats = {}
        for name, fd in (("point", exported.point_fd), ("meta", exported.meta_fd),
                         ("semaphore", exported.semaphore_fd)):
            st = os.fstat(fd)
            fd_stats[name] = {"fd": int(fd), "mode": int(st.st_mode), "inode": int(st.st_ino)}
            fd_ok = fd_ok and fd >= 0
        export_meta = exported.metadata(include_fd_numbers=False)
        ros_desc = exported.rosidl_descriptor()
        encoded_desc = json.dumps(ros_desc, sort_keys=True).encode("utf-8")
        out["export"] = export_meta
        out["fd_stats"] = fd_stats
        out["rosidl_descriptor"] = ros_desc
        out["export_descriptor_ok"] = bool(
            fd_ok and export_meta["handle_type"] == "OPAQUE_FD"
            and export_meta["point_stride"] == 32
            and export_meta["point_buffer_bytes"] == 4096 * 32
            and export_meta["meta_buffer_bytes"] == 16
            and export_meta["payload_host_copy"] is False
        )
        out["ros_descriptor_ok"] = bool(
            len(encoded_desc) <= 4096 and "point_fd" not in ros_desc
            and "meta_fd" not in ros_desc and "semaphore_fd" not in ros_desc
            and ros_desc["handle_transport"] == "unix-scm-rights"
        )

        imported = exported.consume()
        out["imported_summary"] = imported
        after_consume18 = backend.stats18()
        after_consume19 = backend.stats19()
        out["after_consume_stats18"] = after_consume18
        out["after_consume_stats19"] = after_consume19

        # Only after the imported-device consumer has completed do we inspect
        # the tiny producer summaries for equivalence evidence.
        producer_meta = frame.meta()
        source_summary = frame._source_frame.summary()
        out["producer_meta"] = producer_meta
        out["source_summary"] = source_summary
        out["imported_summary_ok"] = bool(
            imported["count"] == producer_meta["hit_count"] == source_summary["hit_count"]
            and imported["source_ray_count"] == producer_meta["ray_count"] == 4096
            and abs(imported["min_range"] - source_summary["min_distance"]) <= 1e-5
            and imported["checksum"] == source_summary["checksum"]
            and imported["payload_host_copy"] is False
            and imported["consumer_device"] == "distinct-vulkan-logical-device"
        )
        out["gpu_timeline_chain_ok"] = bool(
            before_export18["timeline_wait_calls"] == initial18["timeline_wait_calls"]
            and after_export18["timeline_wait_calls"] == initial18["timeline_wait_calls"]
            and after_consume18["timeline_wait_calls"] == initial18["timeline_wait_calls"]
            and after_consume18["full_readback_bytes"] == 0
            and after_consume19["point_readback_bytes"] == 0
        )

        exported.close()
        live.remove(exported)
        try:
            exported.consume()
            closed_rejected = False
        except RuntimeError:
            closed_rejected = True
        out["closed_descriptor_rejected"] = closed_rejected
        frame.release()
        live.remove(frame)
        try:
            backend.export_pointcloud_frame(frame)
            released_rejected = False
        except RuntimeError:
            released_rejected = True
        out["released_frame_rejected"] = released_rejected

        # Repeated real export/import on fresh P19 frames. No compact-point or
        # raw-ray payload readback is performed in this loop.
        repeat_count = int(os.environ.get("P20_REPEAT_IMPORTS", "8"))
        before_repeat18 = backend.stats18()
        before_repeat19 = backend.stats19()
        repeat = []
        for i in range(repeat_count):
            z = 1.0 + 0.003 * math.sin(i * 0.3)
            f = adapter.submit_pointcloud_frame(
                (0.0, 0.0, z), azimuth_samples=512,
                vertical_angles=pattern, max_distance=30.0,
                frame_index=600 + i, simulation_time=6.0 + i * 0.01,
                sensor_pose=(0.0, 0.0, z, 0.0, 0.0, 0.0, 1.0))
            e = backend.export_pointcloud_frame(f)
            imported_i = e.consume()
            source_i = f._source_frame.summary()
            repeat.append({
                "count": imported_i["count"],
                "min_range": imported_i["min_range"],
                "checksum": imported_i["checksum"],
                "source_checksum": source_i["checksum"],
            })
            if imported_i["count"] <= 0 or imported_i["checksum"] != source_i["checksum"]:
                raise RuntimeError(f"P20 repeated imported summary mismatch at {i}: {repeat[-1]}")
            e.close()
            f.release()
        after_repeat18 = backend.stats18()
        after_repeat19 = backend.stats19()
        out["repeat"] = repeat
        out["repeat_stats"] = {
            "count": repeat_count,
            "p18_before": before_repeat18,
            "p18_after": after_repeat18,
            "p19_before": before_repeat19,
            "p19_after": after_repeat19,
        }
        out["repeat_import_ok"] = bool(
            repeat_count >= 4 and len(repeat) == repeat_count
            and all(item["count"] > 0 and item["checksum"] == item["source_checksum"]
                    for item in repeat)
        )
        out["p18_raw_readback_zero"] = bool(
            after_repeat18["full_readback_frames"] == 0
            and after_repeat18["full_readback_bytes"] == 0
        )
        out["p19_point_readback_zero"] = bool(
            after_repeat19["point_readback_frames"] == 0
            and after_repeat19["point_readback_bytes"] == 0
        )
        out["allocation_stable"] = bool(
            after_repeat18["frame_pool_allocated_bytes"] == before_repeat18["frame_pool_allocated_bytes"]
            and after_repeat19["point_pool_allocated_bytes"] == before_repeat19["point_pool_allocated_bytes"]
            and after_repeat18["active_loans"] == 0
            and after_repeat19["active_loans"] == 0
        )
        out["final_stats18"] = after_repeat18
        out["final_stats19"] = after_repeat19

    except BaseException as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        for item in reversed(live):
            try:
                if hasattr(item, "close"):
                    item.close()
                elif hasattr(item, "release"):
                    if not item.ready():
                        item.wait()
                    item.release()
            except Exception:
                pass
        if backend is not None:
            try:
                backend.close()
            except Exception as exc:
                out["backend_close_error"] = f"{type(exc).__name__}: {exc}"

    out["p20_zero_copy_ready"] = bool(
        out["app_ready"] and out["stage_created"] and out["external_caps_ok"]
        and out["export_descriptor_ok"] and out["gpu_timeline_chain_ok"]
        and out["imported_summary_ok"] and out["ros_descriptor_ok"]
        and out["closed_descriptor_rejected"] and out["released_frame_rejected"]
        and out["repeat_import_ok"] and out["p18_raw_readback_zero"]
        and out["p19_point_readback_zero"] and out["allocation_stable"]
        and "error" not in out and "backend_close_error" not in out
    )
    print("P20_ZERO_COPY_INTEROP=" + json.dumps(out, ensure_ascii=False, default=str), flush=True)
    app.post_uncancellable_quit(0 if out["p20_zero_copy_ready"] else 20)


def report_uncaught(task):
    if task.cancelled():
        payload = {"p20_zero_copy_ready": False, "error": "CancelledError"}
    else:
        exc = task.exception()
        if exc is None:
            return
        payload = {"p20_zero_copy_ready": False,
                   "error": f"{type(exc).__name__}: {exc}"}
    print("P20_ZERO_COPY_INTEROP=" + json.dumps(payload, ensure_ascii=False), flush=True)
    try:
        omni.kit.app.get_app().post_uncancellable_quit(20)
    except Exception:
        pass


task = asyncio.ensure_future(main())
task.add_done_callback(report_uncaught)
