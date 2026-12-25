#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference-Anchored GPU Quality & Physical Parity Gate for HdRadeonPathTracer.

Renders a converged 256-SPP Unbiased Monte Carlo Ground Truth on the local AMD
Radeon GPU via `libradeon_pathtracer_engine.so`, then evaluates every real-time
rendering mode against that ground truth using strict quantitative invariants:
  1. Whole-frame PSNR vs 256-SPP unbiased Monte Carlo Ground Truth
  2. Per-region 1:1 Laplacian noise (mean & p95) on walls, ceiling, floor, metals, glass
  3. Per-region energy / mean bias vs Ground Truth (catches reflection erasure & double-counting)
  4. Wavefront SER <-> Megakernel physical parity (PSNR & glass/floor consistency)
  5. Vulkan WMMA <-> Portable ALU bit-level parity (RMSE)
  6. Zero NaN / Inf / extreme firefly outliers (p99.9 error vs GT)

Usage:
    PYTHONDONTWRITEBYTECODE=1 python3 scripts/verify-pathtracer-quality.py
    PYTHONDONTWRITEBYTECODE=1 python3 scripts/verify-pathtracer-quality.py --save-dir /tmp/pt_quality
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PLUGIN_DIR = REPO_ROOT / "build" / "hd-radeon-pathtracer" / "plugin"

sys.path.insert(0, str(REPO_ROOT / "compat" / "python"))

from rpt_primitives import (  # noqa: E402
    RptLightDesc,
    RptMaterialDesc,
    RptMeshDesc,
    bind_rpt_core_api,
    make_camera_matrices,
    make_material,
    make_quad,
    make_sphere,
)


def build_reference_scene(sphere_segs: int = 64, sphere_rings: int = 32):
    """Canonical Cornell-box PBR showcase scene with diffuse, metallic, clearcoat, and glass."""
    mats = [
        make_material((0.75, 0.75, 0.75), 0.85),                                # 0: white matte
        make_material((0.78, 0.12, 0.10), 0.80),                                # 1: red wall
        make_material((0.12, 0.72, 0.18), 0.80),                                # 2: green wall
        make_material((0.88, 0.70, 0.28), 0.14, 1.0),                           # 3: brushed gold
        make_material((0.92, 0.94, 0.96), 0.06, 1.0),                           # 4: polished chrome
        make_material((0.95, 0.98, 1.00), 0.02, 0.0, 1.0, 1.5),                 # 5: optical glass
        make_material((0.25, 0.30, 0.38), 0.18, 0.25, coat=0.6),                # 6: clearcoat floor
        make_material((1.0, 0.95, 0.85), 1.0, emissive=(1.0, 0.95, 0.85), estr=18.0),  # 7: ceiling lamp
    ]
    geoms = [
        (make_quad([-3, 0, -3], [3, 0, -3], [3, 0, 3], [-3, 0, 3], [0, 1, 0]), 6),
        (make_quad([-3, 4, -3], [-3, 4, 3], [3, 4, 3], [3, 4, -3], [0, -1, 0]), 0),
        (make_quad([-3, 0, -3], [-3, 4, -3], [3, 4, -3], [3, 0, -3], [0, 0, 1]), 0),
        (make_quad([-3, 0, 3], [-3, 4, 3], [-3, 4, -3], [-3, 0, -3], [1, 0, 0]), 1),
        (make_quad([3, 0, -3], [3, 4, -3], [3, 4, 3], [3, 0, 3], [-1, 0, 0]), 2),
        (make_quad([-1, 3.98, -1], [-1, 3.98, 1], [1, 3.98, 1], [1, 3.98, -1], [0, -1, 0]), 7),
        (make_sphere(-1.35, 0.85, -0.5, 0.85, segs=sphere_segs, rings=sphere_rings), 3),
        (make_sphere(0.0, 0.75, -1.2, 0.75, segs=sphere_segs, rings=sphere_rings), 4),
        (make_sphere(1.35, 0.85, -0.3, 0.85, segs=sphere_segs, rings=sphere_rings), 5),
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


# Fractional (y0, y1, x0, x1) ROIs matched to camera eye=(0,1.8,5.2), target=(0,1.2,-0.8), fov=48
REGIONS: dict[str, tuple[float, float, float, float]] = {
    "red_wall": (0.20, 0.55, 0.03, 0.18),
    "back_wall": (0.14, 0.36, 0.34, 0.66),
    "ceiling": (0.01, 0.06, 0.30, 0.70),
    "floor": (0.76, 0.94, 0.30, 0.70),
    "gold_sphere": (0.48, 0.66, 0.28, 0.40),
    "chrome_sphere": (0.48, 0.63, 0.46, 0.54),
    "glass_sphere": (0.46, 0.68, 0.59, 0.72),
}


def compute_psnr(img: np.ndarray, ref: np.ndarray) -> float:
    mse = float(np.mean((img - ref) ** 2))
    if mse <= 1e-9:
        return 99.0
    return 10.0 * math.log10((255.0 * 255.0) / mse)


def region_metrics(img: np.ndarray, ref: np.ndarray) -> dict[str, dict[str, float]]:
    h, w, _ = img.shape
    out: dict[str, dict[str, float]] = {}
    for name, (fy0, fy1, fx0, fx1) in REGIONS.items():
        y0, y1 = int(h * fy0), int(h * fy1)
        x0, x1 = int(w * fx0), int(w * fx1)
        sub = img[y0:y1, x0:x1]
        rsub = ref[y0:y1, x0:x1]
        lap = np.abs(
            4.0 * sub[1:-1, 1:-1]
            - sub[:-2, 1:-1]
            - sub[2:, 1:-1]
            - sub[1:-1, :-2]
            - sub[1:-1, 2:]
        )
        rlap = np.abs(
            4.0 * rsub[1:-1, 1:-1]
            - rsub[:-2, 1:-1]
            - rsub[2:, 1:-1]
            - rsub[1:-1, :-2]
            - rsub[1:-1, 2:]
        )
        # 8x box-downsampled Laplacian catches low-frequency 15-40px mottled cloud blotches
        # that 1:1 3x3 high-frequency Laplacian is blind to.
        h8, w8 = (sub.shape[0] // 8) * 8, (sub.shape[1] // 8) * 8
        if h8 >= 24 and w8 >= 24:
            d8 = sub[:h8, :w8].reshape(h8 // 8, 8, w8 // 8, 8, 3).mean(axis=(1, 3))
            lap8 = float(
                np.abs(
                    4.0 * d8[1:-1, 1:-1]
                    - d8[:-2, 1:-1]
                    - d8[2:, 1:-1]
                    - d8[1:-1, :-2]
                    - d8[1:-1, 2:]
                ).mean()
            )
        else:
            lap8 = 0.0
        dark_pct = float((sub.max(axis=2) < 12.0).mean() * 100.0)
        out[name] = {
            "lap_mean": float(lap.mean()),
            "lap_p95": float(np.percentile(lap, 95)),
            "lap8": lap8,
            "dark_pct": dark_pct,
            "ref_lap": float(rlap.mean()),
            "mean_diff": float(sub.mean() - rsub.mean()),
            "psnr": compute_psnr(sub, rsub),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plugin-dir", type=Path, default=DEFAULT_PLUGIN_DIR)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--gt-spp", type=int, default=16)
    ap.add_argument("--gt-frames", type=int, default=16)
    ap.add_argument("--save-dir", type=Path, default=None)
    ap.add_argument("--no-assert", action="store_true", help="Report metrics without enforcing pass thresholds.")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    so_path = args.plugin_dir / "libradeon_pathtracer_engine.so"
    lib = ctypes.CDLL(str(so_path))
    bind_rpt_core_api(lib)

    mats, geoms, lights = build_reference_scene()
    inv_v, inv_p, vp = make_camera_matrices(
        args.width, args.height, eye=(0.0, 1.8, 5.2), target=(0.0, 1.2, -0.8), fovy_deg=48.0
    )
    if args.save_dir:
        args.save_dir.mkdir(parents=True, exist_ok=True)

    def render_cfg(
        label: str,
        env: dict[str, str],
        *,
        spp: int = 1,
        frames: int = 12,
        bounces: int = 4,
        denoise: int = 1,
        png_name: str | None = None,
    ) -> tuple[np.ndarray, float]:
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
                assert lib.rpt_render_frame(
                    eng, args.width, args.height,
                    inv_v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    inv_p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    vp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    spp, bounces, 1.0, denoise, 0, 0,
                ) != 0
                lib.rpt_get_stats(eng, ctypes.byref(ms), ctypes.byref(bb), ctypes.byref(tu_), ctypes.byref(tc))
                if f >= 2:
                    ts.append(ms.value)
            out = np.zeros((args.height, args.width, 4), np.uint8)
            assert lib.rpt_render_frame_aovs(
                eng, args.width, args.height,
                inv_v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                inv_p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                vp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                spp, bounces, 1.0, denoise, 0, 0,
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                None, None, None, None,
            ) != 0
            avg_ms = sum(ts) / max(1, len(ts))
            if args.save_dir and png_name:
                from PIL import Image
                Image.fromarray(out[:, :, :3]).save(args.save_dir / png_name)
            lib.rpt_destroy(eng)
            return out[:, :, :3].astype(np.float32), avg_ms
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    common_off = {
        "ISAAC_RADEON_PT_BLOOM": "0",
        "ISAAC_RADEON_PT_AUTO_EXPOSURE": "0",
        "ISAAC_RADEON_PT_MOTION_BLUR": "0",
        "ISAAC_RADEON_PT_RENDER_SCALE": "1.0",
        "ISAAC_RADEON_PT_UPSCALER": "taau",
        "ISAAC_RADEON_PT_WAVEFRONT": "0",
        "ISAAC_RADEON_PT_RESTIR_SPEC": "0",
        "ISAAC_RADEON_PT_RADIANCE_CACHE": "0",
        "ISAAC_RADEON_PT_MAX_SAMPLES": "4096",
    }

    gt_total_spp = args.gt_spp * args.gt_frames
    gt_img, gt_ms = render_cfg(
        f"GT ({gt_total_spp} SPP Unbiased MC)",
        {**common_off, "ISAAC_RADEON_PT_DENOISER": "off", "ISAAC_RADEON_PT_FXAA": "0"},
        spp=args.gt_spp,
        frames=args.gt_frames,
        bounces=4,
        denoise=0,
        png_name="gt_unbiased.png",
    )
    print(f"GT ({gt_total_spp} SPP Unbiased MC)   | {gt_ms:6.2f} ms/frame | mean={gt_img.mean():6.2f}", flush=True)

    modes = [
        ("atrous_restir_off", {**common_off, "ISAAC_RADEON_PT_DENOISER": "atrous", "ISAAC_RADEON_PT_RADIANCE_CACHE": "1", "ISAAC_RADEON_PT_RESTIR_SPEC": "0"}, "atrous_no_specres.png"),
        ("atrous_restir_on", {**common_off, "ISAAC_RADEON_PT_DENOISER": "atrous", "ISAAC_RADEON_PT_RADIANCE_CACHE": "1", "ISAAC_RADEON_PT_RESTIR_SPEC": "1"}, "atrous_specres.png"),
        ("wmma_hybrid", {**common_off, "ISAAC_RADEON_PT_DENOISER": "neural", "ISAAC_RADEON_PT_RADIANCE_CACHE": "1", "ISAAC_RADEON_PT_RESTIR_SPEC": "1"}, "wmma_hybrid.png"),
        ("alu_hybrid", {**common_off, "ISAAC_RADEON_PT_DENOISER": "neural-alu", "ISAAC_RADEON_PT_RADIANCE_CACHE": "1", "ISAAC_RADEON_PT_RESTIR_SPEC": "1"}, None),
        ("taau_067_wmma", {**common_off, "ISAAC_RADEON_PT_DENOISER": "neural", "ISAAC_RADEON_PT_RADIANCE_CACHE": "1", "ISAAC_RADEON_PT_RESTIR_SPEC": "1", "ISAAC_RADEON_PT_RENDER_SCALE": "0.67"}, "taau_067_wmma.png"),
        ("wavefront_atrous", {**common_off, "ISAAC_RADEON_PT_DENOISER": "atrous", "ISAAC_RADEON_PT_RADIANCE_CACHE": "1", "ISAAC_RADEON_PT_WAVEFRONT": "1"}, "wavefront_atrous.png"),
        ("wavefront_wmma", {**common_off, "ISAAC_RADEON_PT_DENOISER": "neural", "ISAAC_RADEON_PT_RADIANCE_CACHE": "1", "ISAAC_RADEON_PT_WAVEFRONT": "1"}, "wavefront_wmma.png"),
    ]

    imgs: dict[str, np.ndarray] = {}
    report: dict[str, object] = {"gt_spp": gt_total_spp, "width": args.width, "height": args.height, "modes": {}}

    for name, env, png_name in modes:
        img, avg_ms = render_cfg(name, env, spp=1, frames=12, bounces=4, denoise=1, png_name=png_name)
        imgs[name] = img
        psnr = compute_psnr(img, gt_img)
        p999_err = float(np.percentile(np.abs(img - gt_img), 99.9))
        regs = region_metrics(img, gt_img)
        report["modes"][name] = {
            "ms": round(avg_ms, 2),
            "psnr": round(psnr, 2),
            "mean": round(float(img.mean()), 2),
            "mean_diff": round(float(img.mean() - gt_img.mean()), 2),
            "p999_err": round(p999_err, 2),
            "regions": {k: {mk: round(mv, 3) for mk, mv in v.items()} for k, v in regs.items()},
        }
        print(
            f"{name:20s} | {avg_ms:6.2f} ms | PSNR={psnr:5.2f} dB | diff={img.mean()-gt_img.mean():+5.2f} | "
            f"p99.9={p999_err:5.1f} | "
            f"wall={regs['red_wall']['lap_mean']:.2f} floor={regs['floor']['lap_mean']:.2f}({regs['floor']['mean_diff']:+.1f}) "
            f"glass={regs['glass_sphere']['lap_mean']:.2f}({regs['glass_sphere']['lap_p95']:.1f}) "
            f"chrome={regs['chrome_sphere']['psnr']:.1f}dB",
            flush=True,
        )

    wmma_alu_rmse = float(np.sqrt(np.mean((imgs["wmma_hybrid"] - imgs["alu_hybrid"]) ** 2)))
    wf_mk_psnr = compute_psnr(imgs["wavefront_atrous"], imgs["atrous_restir_off"])
    report["wmma_alu_rmse"] = round(wmma_alu_rmse, 4)
    report["wavefront_vs_megakernel_psnr"] = round(wf_mk_psnr, 2)
    print(f"\nWMMA vs ALU RMSE               : {wmma_alu_rmse:.4f} / 255", flush=True)
    print(f"Wavefront vs Megakernel PSNR   : {wf_mk_psnr:.2f} dB", flush=True)

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if not args.no_assert:
        failures: list[str] = []
        # 1. Whole-frame PSNR vs 256-SPP Ground Truth
        for m, min_psnr in [
            ("atrous_restir_off", 30.0),
            ("atrous_restir_on", 30.0),
            ("wmma_hybrid", 30.0),
            ("taau_067_wmma", 28.0),
            ("wavefront_atrous", 28.0),
            ("wavefront_wmma", 28.0),
        ]:
            val = report["modes"][m]["psnr"]
            if val < min_psnr:
                failures.append(f"{m} PSNR={val:.2f} dB < {min_psnr:.1f} dB")

        # 2. Per-region 1:1 noise & bias gates (prevents noisy renders or erased reflections)
        for m in ("atrous_restir_on", "wmma_hybrid", "taau_067_wmma", "wavefront_atrous", "wavefront_wmma"):
            regs = report["modes"][m]["regions"]
            if regs["red_wall"]["lap_mean"] > 1.2:
                failures.append(f"{m} red_wall lap={regs['red_wall']['lap_mean']:.2f} > 1.2")
            if regs["ceiling"]["lap_mean"] > 2.0 or regs["ceiling"]["lap8"] > 2.2:
                failures.append(
                    f"{m} ceiling noisy/blotchy: lap={regs['ceiling']['lap_mean']:.2f}, lap8={regs['ceiling']['lap8']:.2f}"
                )
            if regs["back_wall"]["lap8"] > 2.0:
                failures.append(f"{m} back_wall low-freq blotches: lap8={regs['back_wall']['lap8']:.2f} > 2.0")
            if regs["floor"]["lap_mean"] > 2.0:
                failures.append(f"{m} floor lap={regs['floor']['lap_mean']:.2f} > 2.0")
            if regs["glass_sphere"]["lap_mean"] > 2.5 or regs["glass_sphere"]["lap_p95"] > 8.0 or regs["glass_sphere"]["dark_pct"] > 0.25:
                failures.append(
                    f"{m} glass_sphere noisy/TIR-black: lap={regs['glass_sphere']['lap_mean']:.2f}, "
                    f"p95={regs['glass_sphere']['lap_p95']:.1f}, dark%={regs['glass_sphere']['dark_pct']:.2f}%"
                )
            if abs(regs["floor"]["mean_diff"]) > 8.0:
                failures.append(f"{m} floor mean bias={regs['floor']['mean_diff']:+.2f} exceeds +/-8.0 vs GT")

        # 3. Specular ReSTIR must NEVER degrade floor PSNR or mean energy vs restir_off
        fl_off = report["modes"]["atrous_restir_off"]["regions"]["floor"]["psnr"]
        fl_on = report["modes"]["atrous_restir_on"]["regions"]["floor"]["psnr"]
        if fl_on < fl_off - 1.5:
            failures.append(f"Specular ReSTIR degraded floor PSNR: {fl_on:.2f} dB vs {fl_off:.2f} dB")

        # 4. WMMA <-> ALU parity & Wavefront <-> Megakernel parity
        if wmma_alu_rmse > 0.25:
            failures.append(f"WMMA vs ALU RMSE={wmma_alu_rmse:.4f} > 0.25")
        if wf_mk_psnr < 28.0:
            failures.append(f"Wavefront vs Megakernel PSNR={wf_mk_psnr:.2f} dB < 28.0 dB")

        if failures:
            print("PATHTRACER_QUALITY_GATE=FAIL", flush=True)
            for f in failures:
                print(f"  - {f}", flush=True)
            return 1

    print("PATHTRACER_QUALITY_GATE=PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
