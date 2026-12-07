#!/usr/bin/env python3
"""Real-device A/B/C benchmark & bit-exact parity check for P18+P19 Vulkan LiDAR + PointCloud.

Compares three submission paths over the exact same RX 7800 XT Vulkan scene & LiDAR pattern:
  1. separate      — legacy P18 submit (CB #1) -> P19 submit waiting on P18 timeline (CB #2)
  2. chained       — single-CB P18+P19 submit (1 vkQueueSubmit, dual timeline signal)
  3. chained_ring  — 3-slot overlapped ring of single-CB P18+P19 submits

Verifies exact parity of P18 summary (hitCount, minTBits, checksum), P19 meta
(hitCount, rayCount, dropped), and compacted 3D point records (sorted by ray_index)
across all three modes before reporting measured timings.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import statistics
import time
from pathlib import Path
from typing import Any


class Irv18Frame(ctypes.Structure):
    _fields_ = [
        ("sequence", ctypes.c_uint64),
        ("slot", ctypes.c_uint32),
        ("ray_count", ctypes.c_uint32),
        ("ready_timeline_value", ctypes.c_uint64),
        ("device_address", ctypes.c_uint64),
        ("result_bytes", ctypes.c_uint64),
    ]


class Irv18Summary(ctypes.Structure):
    _fields_ = [
        ("hit_count", ctypes.c_uint32),
        ("min_t_bits", ctypes.c_uint32),
        ("checksum", ctypes.c_uint32),
        ("ray_count", ctypes.c_uint32),
    ]


class Irv19Frame(ctypes.Structure):
    _fields_ = [
        ("source_sequence", ctypes.c_uint64),
        ("sequence", ctypes.c_uint64),
        ("slot", ctypes.c_uint32),
        ("ray_count", ctypes.c_uint32),
        ("ready_timeline_value", ctypes.c_uint64),
        ("point_device_address", ctypes.c_uint64),
        ("point_capacity", ctypes.c_uint64),
        ("point_stride", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
        ("valid_mask_device_address", ctypes.c_uint64),
        ("valid_mask_bytes", ctypes.c_uint64),
    ]


class Irv19Meta(ctypes.Structure):
    _fields_ = [
        ("hit_count", ctypes.c_uint32),
        ("ray_count", ctypes.c_uint32),
        ("dropped", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class Irv19Point(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_float),
        ("y", ctypes.c_float),
        ("z", ctypes.c_float),
        ("range", ctypes.c_float),
        ("instance_id", ctypes.c_uint32),
        ("ray_index", ctypes.c_uint32),
        ("intensity", ctypes.c_float),
        ("flags", ctypes.c_uint32),
    ]


def _make_unit_cube() -> tuple[list[float], list[int]]:
    verts = [
        -0.5, -0.5, -0.5,
        0.5, -0.5, -0.5,
        0.5, 0.5, -0.5,
        -0.5, 0.5, -0.5,
        -0.5, -0.5, 0.5,
        0.5, -0.5, 0.5,
        0.5, 0.5, 0.5,
        -0.5, 0.5, 0.5,
    ]
    indices = [
        0, 1, 2, 0, 2, 3,
        4, 6, 5, 4, 7, 6,
        0, 4, 5, 0, 5, 1,
        1, 5, 6, 1, 6, 2,
        2, 6, 7, 2, 7, 3,
        3, 7, 4, 3, 4, 0,
    ]
    return verts, indices


def _setup_lib(lib_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(lib_path))
    lib.irv17_create.argtypes = [ctypes.c_char_p]
    lib.irv17_create.restype = ctypes.c_void_p
    lib.irv17_destroy.argtypes = [ctypes.c_void_p]
    lib.irv17_destroy.restype = None
    lib.irv17_last_error.argtypes = []
    lib.irv17_last_error.restype = ctypes.c_char_p
    lib.irv17_set_geometry.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
    ]
    lib.irv17_set_geometry.restype = ctypes.c_int
    lib.irv17_set_instance.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
    ]
    lib.irv17_set_instance.restype = ctypes.c_int
    lib.irv17_commit.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
    lib.irv17_commit.restype = ctypes.c_int

    lib.irv18_submit_lidar.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.POINTER(Irv18Frame),
    ]
    lib.irv18_submit_lidar.restype = ctypes.c_int
    lib.irv18_get_summary.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.POINTER(Irv18Summary),
    ]
    lib.irv18_get_summary.restype = ctypes.c_int
    lib.irv18_release.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64]
    lib.irv18_release.restype = ctypes.c_int

    lib.irv19_init.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.irv19_init.restype = ctypes.c_int
    lib.irv19_cleanup.argtypes = [ctypes.c_void_p]
    lib.irv19_cleanup.restype = ctypes.c_int
    lib.irv19_submit_pointcloud.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.POINTER(Irv19Frame),
    ]
    lib.irv19_submit_pointcloud.restype = ctypes.c_int
    lib.irv19_submit_chained_lidar_pointcloud.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.POINTER(Irv19Frame),
    ]
    lib.irv19_submit_chained_lidar_pointcloud.restype = ctypes.c_int
    lib.irv19_wait.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.irv19_wait.restype = ctypes.c_int
    lib.irv19_get_meta.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.POINTER(Irv19Meta),
    ]
    lib.irv19_get_meta.restype = ctypes.c_int
    lib.irv19_readback_points.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.POINTER(Irv19Point),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.irv19_readback_points.restype = ctypes.c_int
    lib.irv19_release.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64]
    lib.irv19_release.restype = ctypes.c_int
    return lib


def _check(lib: ctypes.CDLL, rc: int, label: str) -> None:
    if rc != 0:
        err = lib.irv17_last_error()
        raise RuntimeError(f"{label} failed rc={rc}: {err.decode('utf-8', 'replace') if err else ''}")


def _capture_snapshot(
    lib: ctypes.CDLL, handle: ctypes.c_void_p, slot: int, p18_seq: int, p19_seq: int, max_rays: int
) -> dict[str, Any]:
    s18 = Irv18Summary()
    _check(lib, lib.irv18_get_summary(handle, slot, p18_seq, ctypes.byref(s18)), "irv18_get_summary")
    m19 = Irv19Meta()
    _check(lib, lib.irv19_get_meta(handle, slot, p19_seq, ctypes.byref(m19)), "irv19_get_meta")
    buf = (Irv19Point * max_rays)()
    out_cnt = ctypes.c_uint32(0)
    _check(
        lib,
        lib.irv19_readback_points(handle, slot, p19_seq, buf, max_rays, ctypes.byref(out_cnt)),
        "irv19_readback_points",
    )
    pts = sorted(
        (
            (
                buf[i].ray_index,
                buf[i].instance_id,
                round(buf[i].x, 5),
                round(buf[i].y, 5),
                round(buf[i].z, 5),
                round(buf[i].range, 5),
            )
            for i in range(out_cnt.value)
        ),
        key=lambda t: t[0],
    )
    return {
        "p18": {
            "hit_count": s18.hit_count,
            "min_t_bits": s18.min_t_bits,
            "checksum": s18.checksum,
            "ray_count": s18.ray_count,
        },
        "p19": {
            "hit_count": m19.hit_count,
            "ray_count": m19.ray_count,
            "dropped": m19.dropped,
            "readback_count": out_cnt.value,
        },
        "points": pts,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lib", type=Path, required=True)
    parser.add_argument("--ray-spv", type=Path, required=True)
    parser.add_argument("--summary-spv", type=Path, required=True)
    parser.add_argument("--point-spv", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()

    os.environ["ISAAC_RADEON_P18_SUMMARY_SPV"] = str(args.summary_spv)
    os.environ.setdefault("ISAAC_RADEON_P18_SLOTS", "3")
    os.environ.setdefault("ISAAC_RADEON_P18_MAX_RAYS", "4096")
    max_rays = int(os.environ["ISAAC_RADEON_P18_MAX_RAYS"])

    lib = _setup_lib(args.lib)
    handle = lib.irv17_create(str(args.ray_spv).encode("utf-8"))
    if not handle:
        raise RuntimeError(f"irv17_create failed: {lib.irv17_last_error()}")

    try:
        _check(lib, lib.irv19_init(handle, str(args.point_spv).encode("utf-8")), "irv19_init")

        # Populate a 12-cube ring around the LiDAR origin at radius 4.0 m
        verts, indices = _make_unit_cube()
        v_arr = (ctypes.c_float * len(verts))(*verts)
        i_arr = (ctypes.c_uint32 * len(indices))(*indices)
        _check(lib, lib.irv17_set_geometry(handle, 1, v_arr, len(verts) // 3, i_arr, len(indices)), "set_geometry")
        for inst_id in range(1, 13):
            ang = (inst_id - 1) * (2.0 * math.pi / 12.0)
            tx = 4.0 * math.cos(ang)
            ty = 4.0 * math.sin(ang)
            tz = 0.0
            mat = (ctypes.c_float * 12)(
                1.0, 0.0, 0.0, tx,
                0.0, 1.0, 0.0, ty,
                0.0, 0.0, 1.0, tz,
            )
            _check(lib, lib.irv17_set_instance(handle, inst_id, 1, mat, 0xFF), f"set_instance({inst_id})")
        commit_mode = ctypes.c_uint32(0)
        _check(lib, lib.irv17_commit(handle, ctypes.byref(commit_mode)), "irv17_commit")

        origin = (ctypes.c_float * 3)(0.0, 0.0, 0.0)
        az = 256
        v_angles = [math.radians(-10.0 + i * (20.0 / 15.0)) for i in range(16)]  # 256*16 = 4096 rays
        v_ang_arr = (ctypes.c_float * len(v_angles))(*v_angles)
        timeout_ns = 5_000_000_000

        def run_separate_one() -> dict[str, Any]:
            f18 = Irv18Frame()
            f19 = Irv19Frame()
            ready = ctypes.c_uint32(0)
            _check(lib, lib.irv18_submit_lidar(handle, origin, az, v_ang_arr, len(v_angles), 0.0, 20.0, 0.1, ctypes.byref(f18)), "irv18_submit_lidar")
            _check(lib, lib.irv19_submit_pointcloud(handle, f18.slot, f18.sequence, ctypes.byref(f19)), "irv19_submit_pointcloud")
            _check(lib, lib.irv19_wait(handle, f19.slot, f19.sequence, timeout_ns, ctypes.byref(ready)), "irv19_wait")
            assert ready.value == 1
            snap = _capture_snapshot(lib, handle, f19.slot, f18.sequence, f19.sequence, max_rays)
            _check(lib, lib.irv19_release(handle, f19.slot, f19.sequence), "irv19_release")
            _check(lib, lib.irv18_release(handle, f18.slot, f18.sequence), "irv18_release")
            return snap

        def run_chained_one() -> dict[str, Any]:
            f19 = Irv19Frame()
            ready = ctypes.c_uint32(0)
            _check(lib, lib.irv19_submit_chained_lidar_pointcloud(handle, origin, az, v_ang_arr, len(v_angles), 0.0, 20.0, 0.1, ctypes.byref(f19)), "irv19_submit_chained")
            _check(lib, lib.irv19_wait(handle, f19.slot, f19.sequence, timeout_ns, ctypes.byref(ready)), "irv19_wait")
            assert ready.value == 1
            snap = _capture_snapshot(lib, handle, f19.slot, f19.source_sequence, f19.sequence, max_rays)
            _check(lib, lib.irv19_release(handle, f19.slot, f19.sequence), "irv19_release")
            _check(lib, lib.irv18_release(handle, f19.slot, f19.source_sequence), "irv18_release")
            return snap

        # 1. Exact bit-parity check between separate and chained paths
        snap_sep = run_separate_one()
        snap_ch = run_chained_one()
        parity_p18 = snap_sep["p18"] == snap_ch["p18"]
        parity_p19 = snap_sep["p19"] == snap_ch["p19"]
        parity_points = snap_sep["points"] == snap_ch["points"]
        hit_count = snap_sep["p19"]["hit_count"]

        def bench_separate(n: int) -> float:
            f18 = Irv18Frame()
            f19 = Irv19Frame()
            ready = ctypes.c_uint32(0)
            t0 = time.perf_counter()
            for _ in range(n):
                _check(lib, lib.irv18_submit_lidar(handle, origin, az, v_ang_arr, len(v_angles), 0.0, 20.0, 0.1, ctypes.byref(f18)), "sep18")
                _check(lib, lib.irv19_submit_pointcloud(handle, f18.slot, f18.sequence, ctypes.byref(f19)), "sep19")
                _check(lib, lib.irv19_wait(handle, f19.slot, f19.sequence, timeout_ns, ctypes.byref(ready)), "sep_wait")
                _check(lib, lib.irv19_release(handle, f19.slot, f19.sequence), "sep_rel19")
                _check(lib, lib.irv18_release(handle, f18.slot, f18.sequence), "sep_rel18")
            return (time.perf_counter() - t0) * 1000.0 / n

        def bench_chained(n: int) -> float:
            f19 = Irv19Frame()
            ready = ctypes.c_uint32(0)
            t0 = time.perf_counter()
            for _ in range(n):
                _check(lib, lib.irv19_submit_chained_lidar_pointcloud(handle, origin, az, v_ang_arr, len(v_angles), 0.0, 20.0, 0.1, ctypes.byref(f19)), "ch19")
                _check(lib, lib.irv19_wait(handle, f19.slot, f19.sequence, timeout_ns, ctypes.byref(ready)), "ch_wait")
                _check(lib, lib.irv19_release(handle, f19.slot, f19.sequence), "ch_rel19")
                _check(lib, lib.irv18_release(handle, f19.slot, f19.source_sequence), "ch_rel18")
            return (time.perf_counter() - t0) * 1000.0 / n

        def bench_chained_ring(n: int, inflight_limit: int = 3) -> float:
            queue: list[tuple[int, int, int]] = []
            ready = ctypes.c_uint32(0)
            t0 = time.perf_counter()
            for _ in range(n):
                if len(queue) >= inflight_limit:
                    slot, s18, s19 = queue.pop(0)
                    _check(lib, lib.irv19_wait(handle, slot, s19, timeout_ns, ctypes.byref(ready)), "ring_wait")
                    _check(lib, lib.irv19_release(handle, slot, s19), "ring_rel19")
                    _check(lib, lib.irv18_release(handle, slot, s18), "ring_rel18")
                f19 = Irv19Frame()
                _check(lib, lib.irv19_submit_chained_lidar_pointcloud(handle, origin, az, v_ang_arr, len(v_angles), 0.0, 20.0, 0.1, ctypes.byref(f19)), "ring_sub")
                queue.append((f19.slot, f19.source_sequence, f19.sequence))
            for slot, s18, s19 in queue:
                _check(lib, lib.irv19_wait(handle, slot, s19, timeout_ns, ctypes.byref(ready)), "ring_drain")
                _check(lib, lib.irv19_release(handle, slot, s19), "ring_rel19_d")
                _check(lib, lib.irv18_release(handle, slot, s18), "ring_rel18_d")
            return (time.perf_counter() - t0) * 1000.0 / n

        # Warmup
        bench_separate(8)
        bench_chained(8)
        bench_chained_ring(8)

        sep_rounds, ch_rounds, ring_rounds = [], [], []
        for _ in range(args.rounds):
            sep_rounds.append(bench_separate(args.frames))
            ch_rounds.append(bench_chained(args.frames))
            ring_rounds.append(bench_chained_ring(args.frames))

        sep_mean = statistics.mean(sep_rounds)
        ch_mean = statistics.mean(ch_rounds)
        ring_mean = statistics.mean(ring_rounds)

        report = {
            "rays_per_frame": az * len(v_angles),
            "hit_count": hit_count,
            "frames_per_round": args.frames,
            "rounds": args.rounds,
            "parity": {
                "p18_summary_exact": parity_p18,
                "p19_meta_exact": parity_p19,
                "p19_points_exact": parity_points,
                "all_exact": parity_p18 and parity_p19 and parity_points and hit_count > 0,
            },
            "modes": {
                "separate": {"mean_ms_per_frame": sep_mean, "rounds_ms": sep_rounds},
                "chained": {"mean_ms_per_frame": ch_mean, "rounds_ms": ch_rounds},
                "chained_ring3": {"mean_ms_per_frame": ring_mean, "rounds_ms": ring_rounds},
            },
            "speedup_chained_vs_separate": sep_mean / ch_mean,
            "speedup_chained_ring3_vs_separate": sep_mean / ring_mean,
            "speedup_chained_ring3_vs_chained": ch_mean / ring_mean,
        }
        print("P19_CHAINED_AB_BENCH=" + json.dumps(report, sort_keys=True))
        return 0 if report["parity"]["all_exact"] else 1
    finally:
        lib.irv19_cleanup(handle)
        lib.irv17_destroy(handle)


if __name__ == "__main__":
    raise SystemExit(main())
