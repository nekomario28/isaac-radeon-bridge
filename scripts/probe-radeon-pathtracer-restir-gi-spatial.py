#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Benchmark & verify ReSTIR-GI Spatial Reuse on AMD Radeon hardware.

Runs an indirect-only multi-room scene (with denoiser OFF so raw Monte Carlo
variance is measured directly, plus a thin opaque partition wall to test
zero light-leakage) across:
  - Reference: 128-SPP unbiased Monte Carlo (RESTIR_GI=0)
  - Mode A:    Low-SPP baseline MC (RESTIR_GI=0)
  - Mode B:    Temporal-only ReSTIR-GI (RESTIR_GI=1, SPATIAL=0)
  - Mode C:    Spatiotemporal ReSTIR-GI + Spatial Reuse (RESTIR_GI=1, SPATIAL=1)

Usage:
  ./python.sh -B scripts/probe-radeon-pathtracer-restir-gi-spatial.py
  # Or invoke a single mode worker:
  ./python.sh -B scripts/probe-radeon-pathtracer-restir-gi-spatial.py --mode spatial --frames 1 --out /tmp/spatial.npz
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np


def _extract_bytes(buf: object, buf_size: int) -> bytes:
    import ctypes

    if not buf or buf_size <= 0:
        return b""
    if isinstance(buf, (bytes, bytearray)):
        return bytes(buf[:buf_size])
    if isinstance(buf, memoryview):
        return bytes(buf[:buf_size])
    get_ptr = ctypes.pythonapi.PyCapsule_GetPointer
    get_ptr.argtypes = [ctypes.py_object, ctypes.c_char_p]
    get_ptr.restype = ctypes.c_void_p
    ptr = get_ptr(buf, None)
    return ctypes.string_at(ptr, buf_size) if ptr else b""


def _run_worker(mode: str, width: int, height: int, frames: int, spp: int, out_path: Path) -> int:
    os.environ["ISAAC_RADEON_PT_DENOISER"] = "off"
    os.environ["ISAAC_RADEON_PT_DENOISE"] = "0"
    os.environ["ISAAC_RADEON_PT_FXAA"] = "0"
    os.environ["ISAAC_RADEON_PT_SPP_PER_FRAME"] = str(spp)
    os.environ["ISAAC_RADEON_PT_MAX_SAMPLES"] = "512"
    if mode == "ref" or mode == "mc":
        os.environ["ISAAC_RADEON_PT_RESTIR_GI"] = "0"
        os.environ["ISAAC_RADEON_PT_RESTIR_GI_SPATIAL"] = "0"
    elif mode == "temporal":
        os.environ["ISAAC_RADEON_PT_RESTIR_GI"] = "1"
        os.environ["ISAAC_RADEON_PT_RESTIR_GI_SPATIAL"] = "0"
    elif mode == "spatial":
        os.environ["ISAAC_RADEON_PT_RESTIR_GI"] = "1"
        os.environ["ISAAC_RADEON_PT_RESTIR_GI_SPATIAL"] = "1"
    else:
        raise ValueError(f"Unknown mode: {mode}")

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "renderer": "RadeonPathTracer", "width": width, "height": height})

    import omni.kit.viewport.utility as vp_util
    import omni.usd
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

    ctx = omni.usd.get_context()
    ctx.new_stage()
    stage = ctx.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    def make_mat(path: str, diffuse: tuple[float, float, float], roughness: float = 0.92) -> UsdShade.Material:
        mat = UsdShade.Material.Define(stage, path)
        sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*diffuse))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        return mat

    def make_quad(path: str, p0, p1, p2, p3, mat: UsdShade.Material) -> None:
        m = UsdGeom.Mesh.Define(stage, path)
        m.CreatePointsAttr([Gf.Vec3f(*p0), Gf.Vec3f(*p1), Gf.Vec3f(*p2), Gf.Vec3f(*p3)])
        m.CreateFaceVertexCountsAttr([4])
        m.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)

    def make_box(path: str, x0, x1, y0, y1, z0, z1, mat: UsdShade.Material) -> None:
        pts = [
            Gf.Vec3f(x0, y0, z0), Gf.Vec3f(x1, y0, z0), Gf.Vec3f(x1, y1, z0), Gf.Vec3f(x0, y1, z0),
            Gf.Vec3f(x0, y0, z1), Gf.Vec3f(x1, y0, z1), Gf.Vec3f(x1, y1, z1), Gf.Vec3f(x0, y1, z1),
        ]
        idx = [
            0, 3, 2, 1,  # bottom
            4, 5, 6, 7,  # top
            0, 1, 5, 4,  # front (-y)
            2, 3, 7, 6,  # back (+y)
            0, 4, 7, 3,  # left (-x)
            1, 2, 6, 5,  # right (+x)
        ]
        m = UsdGeom.Mesh.Define(stage, path)
        m.CreatePointsAttr(pts)
        m.CreateFaceVertexCountsAttr([4] * 6)
        m.CreateFaceVertexIndicesAttr(idx)
        UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)

    m_floor = make_mat("/World/FloorMat", (0.85, 0.85, 0.85))
    m_red = make_mat("/World/RedBounceWall", (0.95, 0.22, 0.08))
    m_ceil = make_mat("/World/WarmBounceCeil", (0.95, 0.55, 0.25))
    m_baffle = make_mat("/World/DarkBaffle", (0.02, 0.02, 0.02))
    m_wall = make_mat("/World/PartitionWall", (0.45, 0.45, 0.45))

    # Left half (x in [-2.6, 0.0], y in [-1.6, 2.2]): indirect uplight bay lit ONLY via bounce off Ceiling & BackRedWall
    # Right half (x in [0.06, 2.6], y in [-1.6, 2.2]): completely dark chamber separated by thin 6 cm opaque wall
    make_quad("/World/FloorLeft", (-2.6, -1.6, 0.0), (0.0, -1.6, 0.0), (0.0, 2.2, 0.0), (-2.6, 2.2, 0.0), m_floor)
    make_quad("/World/FloorRight", (0.06, -1.6, 0.0), (2.6, -1.6, 0.0), (2.6, 2.2, 0.0), (0.06, 2.2, 0.0), m_floor)

    # Thin opaque partition wall (6 cm thick -> ~8 px wide on screen, well inside spatial radius 30 px!)
    make_box("/World/DividerWall", 0.0, 0.06, -1.6, 2.2, 0.0, 2.8, m_wall)

    # Left bay bright bounce walls & ceiling (normal facing into room)
    make_quad("/World/BackRedWall", (-2.6, 2.2, 0.0), (0.0, 2.2, 0.0), (0.0, 2.2, 2.8), (-2.6, 2.2, 2.8), m_red)
    make_quad("/World/LeftRedWall", (-2.6, -1.6, 0.0), (-2.6, 2.2, 0.0), (-2.6, 2.2, 2.8), (-2.6, -1.6, 2.8), m_red)
    make_quad("/World/LeftCeiling", (-2.6, -1.6, 2.8), (-2.6, 2.2, 2.8), (0.0, 2.2, 2.8), (0.0, -1.6, 2.8), m_ceil)

    # Right bay dark walls & ceiling
    make_quad("/World/RightDarkBack", (0.06, 2.2, 0.0), (2.6, 2.2, 0.0), (2.6, 2.2, 2.8), (0.06, 2.2, 2.8), m_baffle)
    make_quad("/World/RightDarkCeil", (0.06, -1.6, 2.8), (0.06, 2.2, 2.8), (2.6, 2.2, 2.8), (2.6, -1.6, 2.8), m_baffle)

    # Opaque uplight cove baffle in upper-back of left bay (y in [0.9, 2.2], z = 1.45) + front lip (y = 0.9, z in [1.45, 2.05]):
    # Blocks 100% of direct light from reaching ANY point on FloorLeft -> pure 1-bounce indirect GI across entire FloorLeft!
    make_quad("/World/CoveBottom", (-2.6, 0.9, 1.45), (0.0, 0.9, 1.45), (0.0, 2.2, 1.45), (-2.6, 2.2, 1.45), m_baffle)
    make_quad("/World/CoveLip", (-2.6, 0.9, 1.45), (0.0, 0.9, 1.45), (0.0, 0.9, 2.05), (-2.6, 0.9, 2.05), m_baffle)

    # Zero sky light
    dome = UsdLux.DomeLight.Define(stage, "/World/DarkDome")
    dome.CreateIntensityAttr(0.0)

    # Uplight tucked inside the cove (x=-1.3, y=1.55, z=1.80) blasting LeftCeiling & upper BackRedWall!
    sph = UsdLux.SphereLight.Define(stage, "/World/IndirectSource")
    sph.CreateRadiusAttr(0.22)
    sph.CreateIntensityAttr(180.0)
    sph.CreateColorAttr(Gf.Vec3f(1.0, 0.96, 0.90))
    UsdGeom.Xformable(sph).AddTranslateOp().Set(Gf.Vec3d(-1.3, 1.55, 1.80))

    # Camera looking cleanly into BOTH bays from front-center (x=0.03, y=-3.6, z=1.55)
    cam = UsdGeom.Camera.Define(stage, "/World/BenchCam")
    cam.CreateFocalLengthAttr(24.0)
    cam.CreateHorizontalApertureAttr(36.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 100.0))
    eye = Gf.Vec3d(0.03, -3.6, 1.55)
    target = Gf.Vec3d(0.03, 0.3, 0.35)
    look = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0.0, 0.0, 1.0))
    UsdGeom.Xformable(cam).AddTransformOp().Set(look.GetInverse())

    vp = vp_util.get_active_viewport()
    vp.camera_path = "/World/BenchCam"
    vp.set_texture_resolution((width, height))

    # Warm up thoroughly so Kit Hydra viewport & camera switch are 100% settled
    for _ in range(8):
        app.update()

    # Reset camera accumulation cleanly by nudging focal length once and restoring
    cam.GetFocalLengthAttr().Set(24.01)
    app.update()
    cam.GetFocalLengthAttr().Set(24.0)

    t0 = time.perf_counter()
    for _ in range(frames):
        app.update()
    t1 = time.perf_counter()
    avg_frame_ms = ((t1 - t0) * 1000.0) / max(frames, 1)

    cap: dict[str, object] = {}

    def _cb(buf: object, buf_size: int, w: int, h: int, fmt: object) -> None:
        raw = _extract_bytes(buf, buf_size)
        if raw:
            cap["w"] = w
            cap["h"] = h
            cap["rgba"] = raw

    vp_util.capture_viewport_to_buffer(vp, _cb, is_hdr=False)
    cap_steps = 0
    for _ in range(12):
        app.update()
        cap_steps += 1
        if "rgba" in cap:
            break

    rgba = cap.get("rgba", b"")
    w, h = int(cap.get("w", 0)), int(cap.get("h", 0))
    img = np.frombuffer(rgba, dtype=np.uint8).reshape((h, w, 4))[:, :, :3].astype(np.float32)

    # Save debug PNG if requested via env var
    save_dir = os.environ.get("RESTIR_GI_SAVE_DIR", "")
    if save_dir:
        from PIL import Image

        Path(save_dir).mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(Path(save_dir) / f"{mode}.png")

    # Also measure steady-state throughput over 20 frames at full resolution
    t2 = time.perf_counter()
    bench_frames = 20 if mode != "ref" else 4
    for _ in range(bench_frames):
        app.update()
    t3 = time.perf_counter()
    steady_ms = ((t3 - t2) * 1000.0) / bench_frames

    np.savez_compressed(
        str(out_path),
        img=img,
        avg_frame_ms=np.array([avg_frame_ms], dtype=np.float64),
        steady_ms=np.array([steady_ms], dtype=np.float64),
        cap_steps=np.array([cap_steps], dtype=np.int64),
    )
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def _highfreq_noise(patch: np.ndarray) -> float:
    """Laplacian-based pixel-to-pixel high-frequency noise std (immune to smooth lighting gradients)."""
    lap = (
        4.0 * patch[1:-1, 1:-1]
        - patch[:-2, 1:-1]
        - patch[2:, 1:-1]
        - patch[1:-1, :-2]
        - patch[1:-1, 2:]
    ) / math.sqrt(20.0)
    return float(np.std(lap))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["ref", "mc", "temporal", "spatial"], default="")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--spp", type=int, default=2)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    if args.mode:
        return _run_worker(args.mode, args.width, args.height, args.frames, args.spp, Path(args.out))

    repo_root = Path(__file__).resolve().parent.parent
    python_sh = repo_root / "python.sh"
    script_self = Path(__file__).resolve()

    with tempfile.TemporaryDirectory(prefix="restir_gi_bench_") as tmpdir:
        tmp = Path(tmpdir)
        runs = [
            ("ref", 640, 360, 32, 4),      # 128 SPP unbiased reference
            ("mc", 640, 360, 2, 2),        # 4 SPP raw MC
            ("temporal", 640, 360, 2, 2),  # 4 SPP temporal-only ReSTIR-GI
            ("spatial", 640, 360, 2, 2),   # 4 SPP spatiotemporal + Spatial Reuse ReSTIR-GI
        ]
        loaded: dict[str, dict[str, object]] = {}
        for mode, w, h, fr, sp in runs:
            out_npz = tmp / f"{mode}.npz"
            cmd = [
                str(python_sh),
                "-B",
                str(script_self),
                "--mode",
                mode,
                "--width",
                str(w),
                "--height",
                str(h),
                "--frames",
                str(fr),
                "--spp",
                str(sp),
                "--out",
                str(out_npz),
            ]
            env = dict(os.environ)
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
            if proc.returncode != 0 or not out_npz.exists():
                print(f"Worker {mode} failed (rc={proc.returncode}):", file=sys.stderr)
                print(proc.stderr[-2000:], file=sys.stderr)
                return 1
            data = np.load(str(out_npz))
            loaded[mode] = {
                "img": data["img"],
                "avg_frame_ms": float(data["avg_frame_ms"][0]),
                "steady_ms": float(data["steady_ms"][0]),
                "log_has_spatial_spv": "ReSTIR-GI-Spatial:" in (proc.stderr + proc.stdout),
            }

        ref_img = loaded["ref"]["img"]
        # Image is 360x640 (y, x) centered on the divider wall at x=320:
        # Left indirect-lit floor (y in [200:320], x in [70:260])
        # Right sealed dark floor right across the thin divider wall (y in [200:320], x in [365:560])
        ly0, ly1, lx0, lx1 = 200, 320, 70, 260
        ry0, ry1, rx0, rx1 = 200, 320, 365, 560

        ref_left = ref_img[ly0:ly1, lx0:lx1]
        ref_right = ref_img[ry0:ry1, rx0:rx1]
        ref_left_mean = float(ref_left.mean())
        ref_left_r = float(ref_left[:, :, 0].mean())

        metrics: dict[str, dict[str, object]] = {
            "ref_128spp": {
                "left_floor_mean": round(ref_left_mean, 2),
                "left_floor_red": round(ref_left_r, 2),
                "left_hf_noise": round(_highfreq_noise(ref_left), 3),
                "right_dark_mean": round(float(ref_right.mean()), 3),
                "right_dark_max": round(float(ref_right.max()), 3),
            }
        }
        for mode in ("mc", "temporal", "spatial"):
            img = loaded[mode]["img"]
            left = img[ly0:ly1, lx0:lx1]
            right = img[ry0:ry1, rx0:rx1]
            mse = float(np.mean((left - ref_left) ** 2))
            rmse = math.sqrt(mse)
            psnr = 20.0 * math.log10(255.0 / max(rmse, 1e-6))
            hf = _highfreq_noise(left)
            energy_ratio = float(left.mean()) / max(ref_left_mean, 1e-4)
            metrics[mode] = {
                "left_floor_mean": round(float(left.mean()), 2),
                "left_floor_red": round(float(left[:, :, 0].mean()), 2),
                "energy_ratio_vs_ref": round(energy_ratio, 3),
                "rmse_vs_ref": round(rmse, 3),
                "psnr_vs_ref_db": round(psnr, 2),
                "left_hf_noise": round(hf, 3),
                "right_dark_mean": round(float(right.mean()), 3),
                "right_dark_max": round(float(right.max()), 3),
                "steady_ms": round(float(loaded[mode]["steady_ms"]), 2),
                "fps": round(1000.0 / max(float(loaded[mode]["steady_ms"]), 0.01), 1),
                "finite": bool(np.isfinite(img).all()),
                "spatial_spv_loaded": bool(loaded[mode]["log_has_spatial_spv"]),
            }

        sp = metrics["spatial"]
        mc = metrics["mc"]
        tm = metrics["temporal"]
        noise_drop_vs_mc = 1.0 - (float(sp["left_hf_noise"]) / max(float(mc["left_hf_noise"]), 1e-6))
        noise_drop_vs_temporal = 1.0 - (float(sp["left_hf_noise"]) / max(float(tm["left_hf_noise"]), 1e-6))
        rmse_drop_vs_mc = 1.0 - (float(sp["rmse_vs_ref"]) / max(float(mc["rmse_vs_ref"]), 1e-6))

        checks = {
            "spatial_spv_loaded": bool(sp["spatial_spv_loaded"]),
            "finite": bool(sp["finite"]),
            "indirect_signal_present": ref_left_r > 20.0 and float(sp["left_floor_red"]) > 18.0,
            "noise_reduced_vs_mc": float(sp["left_hf_noise"]) < float(mc["left_hf_noise"]) * 0.65,
            "noise_reduced_vs_temporal": float(sp["left_hf_noise"]) < float(tm["left_hf_noise"]) * 0.80,
            "rmse_improved_vs_mc": float(sp["rmse_vs_ref"]) < float(mc["rmse_vs_ref"]) * 0.75,
            "energy_unbiased": 0.82 <= float(sp["energy_ratio_vs_ref"]) <= 1.18,
            "zero_light_leak": float(sp["right_dark_mean"]) <= float(metrics["ref_128spp"]["right_dark_mean"]) + 0.25 and float(sp["right_dark_mean"]) < 1.0,
        }
        all_pass = all(checks.values())
        result = {
            "all_pass": all_pass,
            "summary": {
                "hf_noise_reduction_vs_mc_pct": round(noise_drop_vs_mc * 100.0, 1),
                "hf_noise_reduction_vs_temporal_pct": round(noise_drop_vs_temporal * 100.0, 1),
                "rmse_reduction_vs_mc_pct": round(rmse_drop_vs_mc * 100.0, 1),
                "psnr_gain_vs_mc_db": round(float(sp["psnr_vs_ref_db"]) - float(mc["psnr_vs_ref_db"]), 2),
                "psnr_gain_vs_temporal_db": round(float(sp["psnr_vs_ref_db"]) - float(tm["psnr_vs_ref_db"]), 2),
                "spatial_overhead_ms": round(float(sp["steady_ms"]) - float(tm["steady_ms"]), 2),
            },
            "checks": checks,
            "metrics": metrics,
        }
        print("RESTIR_GI_SPATIAL_BENCH=" + json.dumps(result, sort_keys=True))
        return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
