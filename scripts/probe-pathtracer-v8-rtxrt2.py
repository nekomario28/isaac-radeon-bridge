#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Live AMD Radeon verification probe for Path Tracer v8.0 RTX-RT 2.0 Parity Tracks.

Exercises all four v8.0 tracks live on the local AMD Radeon GPU via the
zero-Kit `libradeon_pathtracer_engine.so` C ABI:
  - Track 1: World-Space Radiance Hash-Grid Cache (infinite-bounce GI) + Post-FX
    (Physical HDR Bloom, 64-bin Histogram Auto-Exposure, Velocity Motion Blur)
  - Track 2: Motion-Vector Temporal Upscaling (TAAU 0.67x -> 1080p)
  - Track 3: Wavefront Path Tracing with 16-bucket Material/Direction Sorting (SER)
  - Track 4: Specular ReSTIR (Pass 1.6) + Vulkan VK_KHR_cooperative_matrix FP16
    WMMA Neural Denoiser (with portable RDNA2 ALU parity check)

Usage:
    PYTHONDONTWRITEBYTECODE=1 python3 scripts/probe-pathtracer-v8-rtxrt2.py
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PLUGIN_DIR = REPO_ROOT / "build" / "hd-radeon-pathtracer" / "plugin"

sys.path.insert(0, str(REPO_ROOT / "compat" / "python"))

from rpt_primitives import (  # noqa: E402  (canonical C ABI structs + mesh/camera helpers)
    RptLightDesc,
    RptMaterialDesc,
    RptMeshDesc,
    bind_rpt_core_api,
    make_camera_matrices,
    make_material,
    make_quad,
    make_sphere,
)


def _build_showcase_scene():
    mats = [
        make_material((0.75, 0.75, 0.75), 0.85),
        make_material((0.78, 0.12, 0.10), 0.80),
        make_material((0.12, 0.72, 0.18), 0.80),
        make_material((0.88, 0.70, 0.28), 0.14, 1.0),
        make_material((0.92, 0.94, 0.96), 0.06, 1.0),
        make_material((0.95, 0.98, 1.00), 0.02, 0.0, 1.0, 1.5),
        make_material((0.25, 0.30, 0.38), 0.18, 0.25, coat=0.6),
        make_material((1.0, 0.95, 0.85), 1.0, emissive=(1.0, 0.95, 0.85), estr=18.0),
    ]
    geoms = [
        (make_quad([-3, 0, -3], [3, 0, -3], [3, 0, 3], [-3, 0, 3], [0, 1, 0]), 6),
        (make_quad([-3, 4, -3], [-3, 4, 3], [3, 4, 3], [3, 4, -3], [0, -1, 0]), 0),
        (make_quad([-3, 0, -3], [-3, 4, -3], [3, 4, -3], [3, 0, -3], [0, 0, 1]), 0),
        (make_quad([-3, 0, 3], [-3, 4, 3], [-3, 4, -3], [-3, 0, -3], [1, 0, 0]), 1),
        (make_quad([3, 0, -3], [3, 4, -3], [3, 4, 3], [3, 0, 3], [-1, 0, 0]), 2),
        (make_quad([-1, 3.98, -1], [-1, 3.98, 1], [1, 3.98, 1], [1, 3.98, -1], [0, -1, 0]), 7),
        (make_sphere(-1.35, 0.85, -0.5, 0.85), 3),
        (make_sphere(0.0, 0.75, -1.2, 0.75), 4),
        (make_sphere(1.35, 0.85, -0.3, 0.85), 5),
    ]
    light = RptLightDesc()
    light.pos_dir[:] = [0, 3.92, 0]
    light.type = 2.0
    light.color[:] = [1.0, 0.95, 0.85]
    light.intensity = 18.0
    light.size_params[:] = [2.0, 2.0, 0.0, 1.0]
    light.right_vec[:] = [1, 0, 0, 0]
    light.up_vec[:] = [0, 0, 1, 0]
    return mats, geoms, [light]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plugin-dir", type=Path, default=DEFAULT_PLUGIN_DIR)
    ap.add_argument("--save-dir", type=Path, default=None)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--profile", action="store_true", help="Enable Vulkan vkCmdWriteTimestamp per-pass GPU breakdown")
    args = ap.parse_args()

    so_path = args.plugin_dir / "libradeon_pathtracer_engine.so"
    lib = ctypes.CDLL(str(so_path))
    bound = bind_rpt_core_api(lib)
    has_gpu_profile = hasattr(lib, "rpt_get_pass_timings_json") and hasattr(lib, "rpt_set_profile_enabled")
    if has_gpu_profile:
        lib.rpt_set_profile_enabled.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.rpt_set_profile_enabled.restype = ctypes.c_int
        lib.rpt_get_pass_timings_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
        lib.rpt_get_pass_timings_json.restype = ctypes.c_int
    profile_results: dict[str, dict] = {}
    required = {
        "rpt_create", "rpt_destroy", "rpt_device_name", "rpt_upload_scene",
        "rpt_render_frame", "rpt_render_frame_aovs", "rpt_reset_accumulation", "rpt_get_stats",
    }
    missing = required - bound
    assert not missing, f"{so_path.name} is missing core ABI entry points: {sorted(missing)}"

    mats, geoms, lights = _build_showcase_scene()
    inv_v, inv_p, vp = make_camera_matrices(
        args.width, args.height, eye=(0.0, 1.8, 5.2), target=(0.0, 1.2, -0.8), fovy_deg=48.0
    )
    if args.save_dir:
        args.save_dir.mkdir(parents=True, exist_ok=True)

    def run_cfg(label: str, env: dict[str, str], bounces: int = 4, frames: int = 12, denoise: int = 1, png_name: str | None = None):
        saved = {k: os.environ.get(k) for k in env}
        for k, v in env.items():
            os.environ[k] = v
        try:
            eng = lib.rpt_create(
                str(args.plugin_dir / "radeon-pathtracer.comp.spv").encode(),
                str(args.plugin_dir / "radeon-pathtracer-denoise.comp.spv").encode(),
                str(args.plugin_dir / "radeon-pathtracer-aa.comp.spv").encode(),
                str(args.plugin_dir / "radeon-pathtracer-restir-gi.comp.spv").encode(),
            )
            assert eng, f"rpt_create failed for {label}"
            dev = lib.rpt_device_name(eng).decode("utf-8", errors="replace")
            ma = (RptMaterialDesc * len(mats))(*mats)
            la = (RptLightDesc * len(lights))(*lights)
            ga = (RptMeshDesc * len(geoms))()
            keep = []
            for i, ((v, n, uv, idx), mid) in enumerate(geoms):
                keep.extend([v, n, uv, idx])
                ga[i].geometry_key = i + 1
                ga[i].positions = v.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                ga[i].normals = n.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                ga[i].uvs = uv.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                ga[i].num_verts = len(v)
                ga[i].indices = idx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
                ga[i].num_indices = len(idx)
                ga[i].material_id = mid
                ga[i].material_bound = 1
                ga[i].prim_id = i + 1
                ga[i].instance_id = i + 1
                ga[i].transform[:] = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]
            dome = (ctypes.c_float * 3)(0.05, 0.05, 0.06)
            assert lib.rpt_upload_scene(eng, len(geoms), ga, len(mats), ma, len(lights), la, dome) != 0

            ms = ctypes.c_double()
            bb, tu_, tc = ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint32()
            ts = []
            pdata = None
            for f in range(frames - 1):
                if f == 0:
                    lib.rpt_reset_accumulation(eng, 1)
                # Enable hardware GPU timestamps on the final warmed loop frame so clocks are at full boost P-state
                if args.profile and has_gpu_profile and f == frames - 2:
                    lib.rpt_set_profile_enabled(eng, 1)
                rc = lib.rpt_render_frame(
                    eng, args.width, args.height,
                    inv_v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    inv_p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    vp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    1, bounces, 1.0, denoise, 0, 0,
                )
                assert rc != 0
                lib.rpt_get_stats(eng, ctypes.byref(ms), ctypes.byref(bb), ctypes.byref(tu_), ctypes.byref(tc))
                if f >= 3:
                    ts.append(ms.value)
            if args.profile and has_gpu_profile:
                jbuf = ctypes.create_string_buffer(4096)
                n = lib.rpt_get_pass_timings_json(eng, jbuf, 4096)
                if n > 0:
                    pdata = json.loads(jbuf.value.decode("utf-8"))
                    profile_results[label] = pdata
                lib.rpt_set_profile_enabled(eng, 0)
            out = np.zeros((args.height, args.width, 4), np.uint8)
            assert lib.rpt_render_frame_aovs(
                eng, args.width, args.height,
                inv_v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                inv_p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                vp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                1, bounces, 1.0, denoise, 0, 0,
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                None, None, None, None,
            ) != 0
            avg_ms = sum(ts) / max(1, len(ts))
            rgb = out[:, :, :3].astype(np.float32)
            crop = rgb[args.height // 8 : args.height // 2, args.width // 6 : 5 * args.width // 6]
            lap = float(np.abs(4 * crop[1:-1, 1:-1] - crop[:-2, 1:-1] - crop[2:, 1:-1] - crop[1:-1, :-2] - crop[1:-1, 2:]).mean())
            print(f"{label:32s} | {dev} | {avg_ms:6.2f} ms ({1000.0/avg_ms:5.1f} FPS) | mean={rgb.mean():6.2f} | lap={lap:5.2f}", flush=True)
            if pdata is not None:
                parts = "  ".join(f"{p['name']}={p['ms']:.2f}ms({p['pct']:.0f}%)" for p in pdata.get("passes", []))
                print(f"    [GPU {pdata.get('gpu_total_ms', 0.0):.2f} ms] {parts}", flush=True)
            if args.save_dir and png_name:
                from PIL import Image
                Image.fromarray(out[:, :, :3]).save(args.save_dir / png_name)
            lib.rpt_destroy(eng)
            return rgb, avg_ms, lap
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    base = {
        "ISAAC_RADEON_PT_BLOOM": "0",
        "ISAAC_RADEON_PT_AUTO_EXPOSURE": "0",
        "ISAAC_RADEON_PT_MOTION_BLUR": "0",
        "ISAAC_RADEON_PT_RENDER_SCALE": "1.0",
        "ISAAC_RADEON_PT_UPSCALER": "taau",
        "ISAAC_RADEON_PT_WAVEFRONT": "0",
        "ISAAC_RADEON_PT_RESTIR_SPEC": "1",
        "ISAAC_RADEON_PT_RADIANCE_CACHE": "1",
    }

    # Track 1: Radiance Cache GI gain (2 bounces) + PostFX
    rc_off_img, rc_off_ms, _ = run_cfg("T1: RC_OFF (2b)", {**base, "ISAAC_RADEON_PT_RADIANCE_CACHE": "0", "ISAAC_RADEON_PT_DENOISER": "atrous"}, bounces=2)
    rc_on_img, rc_on_ms, _ = run_cfg("T1: RC_ON  (2b)", {**base, "ISAAC_RADEON_PT_RADIANCE_CACHE": "1", "ISAAC_RADEON_PT_DENOISER": "atrous"}, bounces=2)
    post_img, post_ms, _ = run_cfg(
        "T1: PostFX (Bloom+AutoExp+MB)",
        {**base, "ISAAC_RADEON_PT_BLOOM": "0.18", "ISAAC_RADEON_PT_AUTO_EXPOSURE": "1", "ISAAC_RADEON_PT_MOTION_BLUR": "0.5", "ISAAC_RADEON_PT_DENOISER": "neural"},
        bounces=4, png_name="t1_postfx_wmma.png",
    )

    # Track 4: Raw Noisy vs Atrous vs Trained Neural WMMA vs Neural ALU
    raw_img, _, raw_lap = run_cfg("T4: Raw Noisy (denoiser=off)", {**base, "ISAAC_RADEON_PT_DENOISER": "off"}, bounces=4, denoise=0)
    atr_img, atr_ms, atr_lap = run_cfg("T4: Split-NRD Atrous 5-pass", {**base, "ISAAC_RADEON_PT_DENOISER": "atrous"}, bounces=4, png_name="t4_atrous.png")
    wmma_img, wmma_ms, wmma_lap = run_cfg("T4: Trained Neural WMMA", {**base, "ISAAC_RADEON_PT_DENOISER": "neural"}, bounces=4, png_name="t4_neural_wmma.png")
    alu_img, alu_ms, alu_lap = run_cfg("T4: Trained Neural ALU", {**base, "ISAAC_RADEON_PT_DENOISER": "neural-alu"}, bounces=4)

    # Track 3: Wavefront Path Tracing (16-bucket SER)
    wf_img, wf_ms, wf_lap = run_cfg("T3: Wavefront SER + Atrous", {**base, "ISAAC_RADEON_PT_WAVEFRONT": "1", "ISAAC_RADEON_PT_DENOISER": "atrous"}, bounces=4, png_name="t3_wavefront.png")
    wf_wmma_img, wf_wmma_ms, _ = run_cfg("T3+T4: Wavefront + Neural WMMA", {**base, "ISAAC_RADEON_PT_WAVEFRONT": "1", "ISAAC_RADEON_PT_DENOISER": "neural"}, bounces=4)

    # Track 2: Motion-Vector TAAU (0.67x -> 1080p) + Trained Neural WMMA
    taau_img, taau_ms, taau_lap = run_cfg(
        "T2+T4: TAAU 0.67x + Neural WMMA",
        {**base, "ISAAC_RADEON_PT_RENDER_SCALE": "0.67", "ISAAC_RADEON_PT_UPSCALER": "taau", "ISAAC_RADEON_PT_DENOISER": "neural"},
        bounces=4, png_name="t2_taau_wmma.png",
    )

    # Track 5: High-FPS RL / VLA Vision Preset (3-pass 3x3 atrous-fast + SHaRC 2b, no secondary ReSTIR/bloom)
    rl_env = {k: v for k, v in base.items() if k not in ("ISAAC_RADEON_PT_RESTIR_SPEC", "ISAAC_RADEON_PT_BLOOM")}
    rl_env["ISAAC_RADEON_PT_RL_FAST"] = "1"
    rl_img, rl_ms, rl_lap = run_cfg("T5: RL-Fast (atrous-fast+2b)", rl_env, bounces=4)

    def _roi_lap(img: np.ndarray, fy0: float, fy1: float, fx0: float, fx1: float) -> tuple[float, float]:
        h, w, _ = img.shape
        sub = img[int(h * fy0) : int(h * fy1), int(w * fx0) : int(w * fx1)]
        l_arr = np.abs(4.0 * sub[1:-1, 1:-1] - sub[:-2, 1:-1] - sub[2:, 1:-1] - sub[1:-1, :-2] - sub[1:-1, 2:])
        return float(l_arr.mean()), float(np.percentile(l_arr, 95))

    rc_gain = float(rc_on_img.mean() - rc_off_img.mean())
    wmma_alu_rmse = float(np.sqrt(np.mean((wmma_img - alu_img) ** 2)))
    taau_speedup = atr_ms / max(taau_ms, 1e-3)
    rl_speedup = atr_ms / max(rl_ms, 1e-3)
    taau_mean_diff = abs(float(taau_img.mean() - wmma_img.mean()))
    wmma_noise_ratio = raw_lap / max(wmma_lap, 1e-3)
    wf_speedup = atr_ms / max(wf_ms, 1e-3)
    wf_mk_mse = float(np.mean((wf_img - atr_img) ** 2))
    wf_mk_psnr = float(10.0 * np.log10((255.0 * 255.0) / max(wf_mk_mse, 1e-9)))
    wmma_glass_lap, wmma_glass_p95 = _roi_lap(wmma_img, 0.46, 0.68, 0.59, 0.72)
    wf_glass_lap, wf_glass_p95 = _roi_lap(wf_wmma_img, 0.46, 0.68, 0.59, 0.72)
    post_glass_lap, post_glass_p95 = _roi_lap(post_img, 0.46, 0.68, 0.59, 0.72)

    print("\n--- v8.0 RTX-RT 2.0 Parity Summary ---")
    print(f"T1 Radiance Cache GI gain (2b): {rc_gain:+.2f} sRGB (RC_OFF={rc_off_img.mean():.2f}, RC_ON={rc_on_img.mean():.2f})")
    print(f"T1 PostFX AutoExp mean        : {post_img.mean():.2f} (vs unexposed {wmma_img.mean():.2f}; glass lap={post_glass_lap:.2f}, p95={post_glass_p95:.1f})")
    print(f"T2 TAAU 0.67x->1080p speedup  : {taau_speedup:.2f}x ({taau_ms:.2f} ms = {1000.0/taau_ms:.1f} FPS, |mean diff|={taau_mean_diff:.2f})")
    print(f"T3 Wavefront SER parity/speed : {wf_mk_psnr:.2f} dB vs MK ({wf_speedup:.2f}x, {wf_ms:.2f} ms vs MK {atr_ms:.2f} ms; WF+WMMA={wf_wmma_ms:.2f} ms, glass lap={wf_glass_lap:.2f})")
    print(f"T4 WMMA vs ALU RMSE           : {wmma_alu_rmse:.4f} / 255")
    print(f"T4 Trained WMMA noise drop    : {wmma_noise_ratio:.2f}x (raw lap={raw_lap:.2f} -> WMMA lap={wmma_lap:.2f}, glass lap={wmma_glass_lap:.2f} p95={wmma_glass_p95:.1f}; {wmma_ms:.2f} ms vs Atrous {atr_ms:.2f} ms)")
    print(f"T5 RL-Fast (3p 3x3 + SHaRC 2b): {rl_speedup:.2f}x vs Atrous ({rl_ms:.2f} ms = {1000.0/rl_ms:.1f} FPS, mean={rl_img.mean():.2f}, lap={rl_lap:.2f})")

    assert rc_gain >= 0.8, f"Expected positive Radiance Cache GI gain, got {rc_gain}"
    assert np.isfinite(post_img).all() and post_img.mean() > 20.0, "PostFX output invalid"
    assert wmma_alu_rmse < 0.50, f"WMMA vs ALU parity exceeded 0.50 LSB: {wmma_alu_rmse}"
    assert wmma_noise_ratio >= 8.0, f"Trained WMMA denoiser did not suppress noise enough: {wmma_noise_ratio}"
    assert wmma_glass_lap < 2.5 and wmma_glass_p95 < 8.0, f"WMMA glass noisy: lap={wmma_glass_lap:.2f}, p95={wmma_glass_p95:.1f}"
    assert post_glass_lap < 2.5 and post_glass_p95 < 8.0, f"PostFX WMMA glass noisy: lap={post_glass_lap:.2f}, p95={post_glass_p95:.1f}"
    assert wf_glass_lap < 2.5 and wf_glass_p95 < 8.0, f"Wavefront glass noisy: lap={wf_glass_lap:.2f}, p95={wf_glass_p95:.1f}"
    assert taau_speedup >= 1.5 and taau_mean_diff < 5.0, f"TAAU failed speedup/parity: {taau_speedup}x, diff={taau_mean_diff}"
    assert wf_mk_psnr >= 28.0 and wf_img.mean() > 140.0 and wf_wmma_img.mean() > 140.0, (
        f"Wavefront physical parity regression: PSNR={wf_mk_psnr:.2f} dB, mean={wf_img.mean():.2f}"
    )
    assert rl_speedup >= 1.25 and rl_img.mean() > 140.0, (
        f"RL-Fast preset failed speedup/brightness check: {rl_speedup:.2f}x, mean={rl_img.mean():.2f}"
    )
    if args.profile and profile_results:
        print(f"HD_RADEON_GPU_PROFILE={json.dumps(profile_results, sort_keys=True)}", flush=True)
    print("PATHTRACER_V8_RTXRT2=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
