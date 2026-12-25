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
import math
import os
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PLUGIN_DIR = REPO_ROOT / "build" / "hd-radeon-pathtracer" / "plugin"


class RptMeshDesc(ctypes.Structure):
    _fields_ = [
        ("geometry_key", ctypes.c_uint64),
        ("positions", ctypes.POINTER(ctypes.c_float)),
        ("normals", ctypes.POINTER(ctypes.c_float)),
        ("uvs", ctypes.POINTER(ctypes.c_float)),
        ("uvs1", ctypes.POINTER(ctypes.c_float)),
        ("display_colors", ctypes.POINTER(ctypes.c_float)),
        ("num_verts", ctypes.c_uint32),
        ("indices", ctypes.POINTER(ctypes.c_uint32)),
        ("num_indices", ctypes.c_uint32),
        ("material_id", ctypes.c_uint32),
        ("material_bound", ctypes.c_int32),
        ("prim_id", ctypes.c_int32),
        ("instance_id", ctypes.c_int32),
        ("transform", ctypes.c_float * 12),
    ]


class RptMaterialDesc(ctypes.Structure):
    _fields_ = [
        ("albedo", ctypes.c_float * 3),
        ("metallic", ctypes.c_float),
        ("roughness", ctypes.c_float),
        ("ior", ctypes.c_float),
        ("transmission", ctypes.c_float),
        ("clearcoat", ctypes.c_float),
        ("emissive", ctypes.c_float * 3),
        ("emissive_strength", ctypes.c_float),
        ("tex_ids", ctypes.c_int32 * 4),
        ("opacity_tex_id", ctypes.c_int32),
        ("emissive_tex_id", ctypes.c_int32),
        ("ao_tex_id", ctypes.c_int32),
        ("opacity_flags", ctypes.c_uint32),
        ("opacity_const", ctypes.c_float),
        ("opacity_threshold", ctypes.c_float),
        ("bump_factor", ctypes.c_float),
        ("ao_strength", ctypes.c_float),
    ]


class RptLightDesc(ctypes.Structure):
    _fields_ = [
        ("pos_dir", ctypes.c_float * 3),
        ("type", ctypes.c_float),
        ("color", ctypes.c_float * 3),
        ("intensity", ctypes.c_float),
        ("size_params", ctypes.c_float * 4),
        ("right_vec", ctypes.c_float * 4),
        ("up_vec", ctypes.c_float * 4),
    ]


def _make_mat(rgb, rough=0.6, metal=0.0, trans=0.0, ior=1.5, coat=0.0, emissive=(0, 0, 0), estr=0.0):
    m = RptMaterialDesc()
    m.albedo[:] = rgb
    m.metallic = metal
    m.roughness = rough
    m.ior = ior
    m.transmission = trans
    m.clearcoat = coat
    m.emissive[:] = emissive
    m.emissive_strength = estr
    m.opacity_const = 1.0
    m.tex_ids[:] = [-1, -1, -1, -1]
    m.opacity_tex_id = -1
    m.emissive_tex_id = -1
    m.ao_tex_id = -1
    return m


def _make_quad(p0, p1, p2, p3, n):
    return (
        np.array([p0, p1, p2, p3], np.float32),
        np.array([n, n, n, n], np.float32),
        np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32),
        np.array([0, 1, 2, 0, 2, 3], np.uint32),
    )


def _make_sphere(cx, cy, cz, r, segs=24, rings=16):
    verts, norms, uvs, idx = [], [], [], []
    for j in range(rings + 1):
        theta = (j / rings) * math.pi
        for i in range(segs + 1):
            phi = (i / segs) * 2.0 * math.pi
            nx, ny, nz = math.sin(theta) * math.cos(phi), math.cos(theta), math.sin(theta) * math.sin(phi)
            verts.append([cx + r * nx, cy + r * ny, cz + r * nz])
            norms.append([nx, ny, nz])
            uvs.append([i / segs, j / rings])
    for j in range(rings):
        for i in range(segs):
            a = j * (segs + 1) + i
            b = a + 1
            c = a + (segs + 1)
            d = c + 1
            idx.extend([a, b, d, a, d, c])
    return (
        np.array(verts, np.float32),
        np.array(norms, np.float32),
        np.array(uvs, np.float32),
        np.array(idx, np.uint32),
    )


def _build_showcase_scene():
    mats = [
        _make_mat((0.75, 0.75, 0.75), 0.85),
        _make_mat((0.78, 0.12, 0.10), 0.80),
        _make_mat((0.12, 0.72, 0.18), 0.80),
        _make_mat((0.88, 0.70, 0.28), 0.14, 1.0),
        _make_mat((0.92, 0.94, 0.96), 0.06, 1.0),
        _make_mat((0.95, 0.98, 1.00), 0.02, 0.0, 1.0, 1.5),
        _make_mat((0.25, 0.30, 0.38), 0.18, 0.25, coat=0.6),
        _make_mat((1.0, 0.95, 0.85), 1.0, emissive=(1.0, 0.95, 0.85), estr=18.0),
    ]
    geoms = [
        (_make_quad([-3, 0, -3], [3, 0, -3], [3, 0, 3], [-3, 0, 3], [0, 1, 0]), 6),
        (_make_quad([-3, 4, -3], [-3, 4, 3], [3, 4, 3], [3, 4, -3], [0, -1, 0]), 0),
        (_make_quad([-3, 0, -3], [-3, 4, -3], [3, 4, -3], [3, 0, -3], [0, 0, 1]), 0),
        (_make_quad([-3, 0, 3], [-3, 4, 3], [-3, 4, -3], [-3, 0, -3], [1, 0, 0]), 1),
        (_make_quad([3, 0, -3], [3, 4, -3], [3, 4, 3], [3, 0, 3], [-1, 0, 0]), 2),
        (_make_quad([-1, 3.98, -1], [-1, 3.98, 1], [1, 3.98, 1], [1, 3.98, -1], [0, -1, 0]), 7),
        (_make_sphere(-1.35, 0.85, -0.5, 0.85), 3),
        (_make_sphere(0.0, 0.75, -1.2, 0.75), 4),
        (_make_sphere(1.35, 0.85, -0.3, 0.85), 5),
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


def _make_cam(w: int, h: int):
    eye = np.array([0.0, 1.8, 5.2], np.float64)
    tgt = np.array([0.0, 1.2, -0.8], np.float64)
    up = np.array([0.0, 1.0, 0.0], np.float64)
    fwd = tgt - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    tu = np.cross(right, fwd)
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, 0] = right
    c2w[:3, 1] = tu
    c2w[:3, 2] = -fwd
    c2w[:3, 3] = eye
    t = 1.0 / math.tan(math.radians(24.0))
    proj = np.zeros((4, 4), dtype=np.float64)
    proj[0, 0] = t / (w / h)
    proj[1, 1] = t
    proj[2, 2] = -1.001
    proj[2, 3] = -0.1
    proj[3, 2] = -1.0
    return (
        np.ascontiguousarray(c2w.T, np.float32),
        np.ascontiguousarray(np.linalg.inv(proj).T, np.float32),
        np.ascontiguousarray((proj @ np.linalg.inv(c2w)).T, np.float32),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plugin-dir", type=Path, default=DEFAULT_PLUGIN_DIR)
    ap.add_argument("--save-dir", type=Path, default=None)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    args = ap.parse_args()

    so_path = args.plugin_dir / "libradeon_pathtracer_engine.so"
    lib = ctypes.CDLL(str(so_path))
    lib.rpt_create.restype = ctypes.c_void_p
    lib.rpt_create.argtypes = [ctypes.c_char_p] * 4
    lib.rpt_destroy.argtypes = [ctypes.c_void_p]
    lib.rpt_device_name.restype = ctypes.c_char_p
    lib.rpt_device_name.argtypes = [ctypes.c_void_p]
    lib.rpt_upload_scene.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32, ctypes.POINTER(RptMeshDesc),
        ctypes.c_uint32, ctypes.POINTER(RptMaterialDesc),
        ctypes.c_uint32, ctypes.POINTER(RptLightDesc),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.rpt_render_frame.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.rpt_render_frame_aovs.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.rpt_reset_accumulation.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.rpt_get_stats.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32),
    ]

    mats, geoms, lights = _build_showcase_scene()
    inv_v, inv_p, vp = _make_cam(args.width, args.height)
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
            for f in range(frames - 1):
                if f == 0:
                    lib.rpt_reset_accumulation(eng, 1)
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

    rc_gain = float(rc_on_img.mean() - rc_off_img.mean())
    wmma_alu_rmse = float(np.sqrt(np.mean((wmma_img - alu_img) ** 2)))
    taau_speedup = atr_ms / max(taau_ms, 1e-3)
    taau_mean_diff = abs(float(taau_img.mean() - wmma_img.mean()))
    wmma_noise_ratio = raw_lap / max(wmma_lap, 1e-3)
    wf_speedup = atr_ms / max(wf_ms, 1e-3)

    print("\n--- v8.0 RTX-RT 2.0 Parity Summary ---")
    print(f"T1 Radiance Cache GI gain (2b): {rc_gain:+.2f} sRGB (RC_OFF={rc_off_img.mean():.2f}, RC_ON={rc_on_img.mean():.2f})")
    print(f"T1 PostFX AutoExp mean        : {post_img.mean():.2f} (vs unexposed {wmma_img.mean():.2f})")
    print(f"T2 TAAU 0.67x->1080p speedup  : {taau_speedup:.2f}x ({taau_ms:.2f} ms = {1000.0/taau_ms:.1f} FPS, |mean diff|={taau_mean_diff:.2f})")
    print(f"T3 Wavefront SER speedup      : {wf_speedup:.2f}x ({wf_ms:.2f} ms vs MK {atr_ms:.2f} ms; WF+WMMA={wf_wmma_ms:.2f} ms = {1000.0/wf_wmma_ms:.1f} FPS)")
    print(f"T4 WMMA vs ALU RMSE           : {wmma_alu_rmse:.4f} / 255")
    print(f"T4 Trained WMMA noise drop    : {wmma_noise_ratio:.2f}x (raw lap={raw_lap:.2f} -> WMMA lap={wmma_lap:.2f}; {wmma_ms:.2f} ms vs Atrous {atr_ms:.2f} ms)")

    assert rc_gain >= 0.8, f"Expected positive Radiance Cache GI gain, got {rc_gain}"
    assert np.isfinite(post_img).all() and post_img.mean() > 20.0, "PostFX output invalid"
    assert wmma_alu_rmse < 0.75, f"WMMA vs ALU parity exceeded 0.75 LSB: {wmma_alu_rmse}"
    assert wmma_noise_ratio >= 2.0, f"Trained WMMA denoiser did not suppress noise enough: {wmma_noise_ratio}"
    assert taau_speedup >= 1.5 and taau_mean_diff < 5.0, f"TAAU failed speedup/parity: {taau_speedup}x, diff={taau_mean_diff}"
    assert wf_img.mean() > 80.0 and wf_wmma_img.mean() > 80.0, "Wavefront output unexpectedly dark"
    print("PATHTRACER_V8_RTXRT2=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
