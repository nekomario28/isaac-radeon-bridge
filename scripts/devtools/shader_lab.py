#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Fast Vulkan Shader & Denoiser Iteration Lab for HdRadeonPathTracer.

Eliminates repetitive overhead during shader / WMMA denoiser / TAAU / Wavefront R&D:
  - `compile`: parallel incremental `glslangValidator` + `spirv-val` validation, staging
    `.spv` directly into `build/hd-radeon-pathtracer/plugin/` in <0.5s (no C++ check).
  - `bench`: evaluates rendering presets across 3 scenes (`cornell`, `warehouse_like`,
    `robotics_table`) using a persistent 256-SPP unbiased MC Ground-Truth cache in
    `.dev-runs/gt-cache/` + optional 16-frame orbital moving-camera temporal stability
    (flicker / blotch / frame-time) metrics.
  - `ab`: renders two presets (or loads two PNGs) and emits a 4-panel visual A/B sheet
    (`A` | `B` | `4x |B-A| Diff Heatmap` | `2x ROI Zoom + Metric Delta`) plus JSON deltas.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUILD_DIR = REPO_ROOT / "build" / "hd-radeon-pathtracer"
DEFAULT_PLUGIN_DIR = DEFAULT_BUILD_DIR / "plugin"
DEFAULT_GT_CACHE_DIR = REPO_ROOT / ".dev-runs" / "gt-cache"

sys.path.insert(0, str(REPO_ROOT / "compat" / "python"))

from rpt_primitives import (  # noqa: E402
    RptLightDesc,
    RptMaterialDesc,
    RptMeshDesc,
    bind_rpt_core_api,
    make_box,
    make_camera_matrices,
    make_material,
    make_quad,
    make_sphere,
)

# Built-in quick presets for one-flag comparisons
PRESETS: dict[str, dict[str, Any]] = {
    "atrous": {"env": {"ISAAC_RADEON_PT_DENOISER": "atrous", "ISAAC_RADEON_PT_UPSCALER": "fxaa"}, "denoise": 1, "scale": 1.0},
    "wmma": {"env": {"ISAAC_RADEON_PT_DENOISER": "neural-wmma", "ISAAC_RADEON_PT_UPSCALER": "fxaa"}, "denoise": 1, "scale": 1.0},
    "alu": {"env": {"ISAAC_RADEON_PT_DENOISER": "neural-alu", "ISAAC_RADEON_PT_UPSCALER": "fxaa"}, "denoise": 1, "scale": 1.0},
    "taau": {"env": {"ISAAC_RADEON_PT_DENOISER": "neural-wmma", "ISAAC_RADEON_PT_UPSCALER": "taau"}, "denoise": 1, "scale": 0.67},
    "wf": {"env": {"ISAAC_RADEON_PT_DENOISER": "neural-wmma", "ISAAC_RADEON_PT_WAVEFRONT": "1"}, "denoise": 1, "scale": 1.0},
    "rl-fast": {"env": {"ISAAC_RADEON_PT_RL_FAST": "1"}, "denoise": 1, "scale": 1.0},
    "wmma-rr": {"env": {"ISAAC_RADEON_PT_DENOISER": "wmma-rr", "ISAAC_RADEON_PT_WAVEFRONT": "0"}, "denoise": 1, "scale": 0.5},
    "alu-rr": {"env": {"ISAAC_RADEON_PT_DENOISER": "alu-rr", "ISAAC_RADEON_PT_WAVEFRONT": "0"}, "denoise": 1, "scale": 0.5},
    "wmma-rr-wf": {"env": {"ISAAC_RADEON_PT_DENOISER": "wmma-rr", "ISAAC_RADEON_PT_WAVEFRONT": "1"}, "denoise": 1, "scale": 0.5},
    "raw": {"env": {"ISAAC_RADEON_PT_DENOISER": "off", "ISAAC_RADEON_PT_UPSCALER": "off"}, "denoise": 0, "scale": 1.0},
}


# ---------------------------------------------------------------------------
# 1. Parallel Incremental Shader Compilation & SPIR-V Validation
# ---------------------------------------------------------------------------


def find_stale_shaders(
    shaders_dir: Path,
    plugin_dir: Path,
    *,
    force_all: bool = False,
    only_substr: str = "",
) -> list[Path]:
    srcs = sorted(shaders_dir.glob("radeon-pathtracer*.comp"))
    if only_substr:
        srcs = [p for p in srcs if only_substr.lower() in p.name.lower()]
    inc_mtime = max((p.stat().st_mtime for p in (shaders_dir / "include").glob("*.glsl")), default=0.0)
    stale: list[Path] = []
    for src in srcs:
        spv = plugin_dir / f"{src.name}.spv"
        if force_all or not spv.is_file():
            stale.append(src)
            continue
        spv_m = spv.stat().st_mtime
        if src.stat().st_mtime > spv_m or inc_mtime > spv_m:
            stale.append(src)
    return stale


def compile_shaders_parallel(
    *,
    repo_root: Path = REPO_ROOT,
    build_dir: Path = DEFAULT_BUILD_DIR,
    plugin_dir: Path = DEFAULT_PLUGIN_DIR,
    force_all: bool = False,
    only_substr: str = "",
    validate: bool = True,
    workers: int | None = None,
) -> dict[str, Any]:
    shaders_dir = repo_root / "shaders"
    build_dir.mkdir(parents=True, exist_ok=True)
    plugin_dir.mkdir(parents=True, exist_ok=True)

    glslang = os.environ.get("GLSLANG_VALIDATOR") or shutil.which("glslangValidator")
    if not glslang:
        cand = repo_root / "build" / "glslang" / "StandAlone" / "glslangValidator"
        if cand.is_file():
            glslang = str(cand)
    if not glslang:
        raise RuntimeError("glslangValidator not found on PATH or build/glslang/")

    spirv_val = shutil.which("spirv-val") if validate else None
    stale = find_stale_shaders(shaders_dir, plugin_dir, force_all=force_all, only_substr=only_substr)
    t0 = time.perf_counter()

    def _compile_one(src: Path) -> dict[str, Any]:
        ts = time.perf_counter()
        spv_build = build_dir / f"{src.name}.spv"
        spv_plug = plugin_dir / f"{src.name}.spv"
        cmd = [glslang, "-V", "--target-env", "vulkan1.2", f"-I{shaders_dir}", str(src), "-o", str(spv_build)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            return {"shader": src.name, "ok": False, "stage": "glslang", "err": (r.stdout + r.stderr).strip()}
        if spirv_val:
            rv = subprocess.run([spirv_val, "--target-env", "vulkan1.2", str(spv_build)], capture_output=True, text=True)
            if rv.returncode != 0:
                return {"shader": src.name, "ok": False, "stage": "spirv-val", "err": (rv.stdout + rv.stderr).strip()}
        shutil.copy2(spv_build, spv_plug)
        return {
            "shader": src.name,
            "ok": True,
            "bytes": spv_plug.stat().st_size,
            "ms": round((time.perf_counter() - ts) * 1000.0, 1),
            "validated": bool(spirv_val),
        }

    results: list[dict[str, Any]] = []
    if stale:
        max_w = workers or min(len(stale), os.cpu_count() or 4, 8)
        with ThreadPoolExecutor(max_workers=max_w) as ex:
            futs = [ex.submit(_compile_one, s) for s in stale]
            for f in as_completed(futs):
                results.append(f.result())
        results.sort(key=lambda d: d["shader"])

    failed = [r for r in results if not r["ok"]]
    return {
        "ok": len(failed) == 0,
        "compiled": len(results),
        "failed": len(failed),
        "validated_with_spirv_val": bool(spirv_val),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "results": results,
    }


# ---------------------------------------------------------------------------
# 2. Multi-Scene Benchmark Suite (Cornell, Warehouse-Like, Robotics-Table)
# ---------------------------------------------------------------------------


def build_scene(name: str) -> dict[str, Any]:
    """Return scene geometry, materials, lights, dome RGB, camera pose, and ROIs."""
    if name == "cornell":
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
            (make_sphere(-1.35, 0.85, -0.5, 0.85, segs=48, rings=24), 3),
            (make_sphere(0.0, 0.75, -1.2, 0.75, segs=48, rings=24), 4),
            (make_sphere(1.35, 0.85, -0.3, 0.85, segs=48, rings=24), 5),
        ]
        l0 = RptLightDesc()
        l0.pos_dir[:] = [0.0, 3.92, 0.0]
        l0.type = 2.0
        l0.color[:] = [1.0, 0.95, 0.85]
        l0.intensity = 18.0
        l0.size_params[:] = [2.0, 2.0, 0.0, 1.0]
        l0.right_vec[:] = [1, 0, 0, 0]
        l0.up_vec[:] = [0, 0, 1, 0]
        return {
            "name": name,
            "mats": mats,
            "geoms": geoms,
            "lights": [l0],
            "dome": (0.05, 0.05, 0.06),
            "eye": (0.0, 1.8, 5.2),
            "target": (0.0, 1.2, -0.8),
            "fovy_deg": 48.0,
            "rois": {
                "back_wall": (0.14, 0.36, 0.34, 0.66),
                "floor": (0.76, 0.94, 0.30, 0.70),
                "gold": (0.48, 0.66, 0.28, 0.40),
                "glass": (0.46, 0.68, 0.59, 0.72),
            },
            "zoom_roi": (0.55, 0.92, 0.25, 0.75),
        }

    if name == "warehouse_like":
        # Low-light glossy concrete aisle + metallic racks + cardboard boxes + strip ceiling lights
        mats = [
            make_material((0.20, 0.22, 0.25), 0.22, 0.15, coat=0.55),  # 0: glossy epoxy concrete floor
            make_material((0.52, 0.54, 0.56), 0.88),                   # 1: matte concrete wall/ceiling
            make_material((0.68, 0.49, 0.30), 0.82),                   # 2: cardboard box
            make_material((0.14, 0.34, 0.62), 0.32, 0.85),             # 3: painted steel rack blue
            make_material((0.88, 0.34, 0.08), 0.45, 0.20),             # 4: safety orange pillar/cone
            make_material((0.84, 0.86, 0.88), 0.14, 0.95),             # 5: brushed aluminum
            make_material((1.0, 0.96, 0.90), 1.0, emissive=(1.0, 0.96, 0.90), estr=22.0),  # 6: strip lamp
        ]
        geoms = [
            (make_quad([-5, 0, -10], [5, 0, -10], [5, 0, 6], [-5, 0, 6], [0, 1, 0]), 0),
            (make_quad([-5, 5.2, -10], [-5, 5.2, 6], [5, 5.2, 6], [5, 5.2, -10], [0, -1, 0]), 1),
            (make_quad([-5, 0, -10], [-5, 5.2, -10], [5, 5.2, -10], [5, 0, -10], [0, 0, 1]), 1),
            (make_quad([-5, 0, 6], [-5, 5.2, 6], [-5, 5.2, -10], [-5, 0, -10], [1, 0, 0]), 1),
            (make_quad([5, 0, -10], [5, 5.2, -10], [5, 5.2, 6], [5, 0, 6], [-1, 0, 0]), 1),
            # Overhead strip fixtures
            (make_quad([-0.35, 5.15, -7.5], [-0.35, 5.15, -4.5], [0.35, 5.15, -4.5], [0.35, 5.15, -7.5], [0, -1, 0]), 6),
            (make_quad([-0.35, 5.15, -2.0], [-0.35, 5.15, 1.0], [0.35, 5.15, 1.0], [0.35, 5.15, -2.0], [0, -1, 0]), 6),
            # Left & right racks + pallets + cardboard boxes
            (make_box(-3.1, 1.6, -4.0, 1.2, 3.2, 6.0), 3),
            (make_box(3.1, 1.6, -4.0, 1.2, 3.2, 6.0), 3),
            (make_box(-1.85, 0.45, -2.4, 0.9, 0.9, 0.9), 2),
            (make_box(-1.85, 1.25, -2.35, 0.65, 0.7, 0.7), 2),
            (make_box(1.90, 0.50, -3.5, 1.0, 1.0, 1.0), 2),
            (make_box(1.85, 0.35, -1.2, 0.45, 0.7, 0.45), 4),
            (make_sphere(0.15, 0.55, -3.2, 0.55, segs=40, rings=20), 5),
        ]
        lights = []
        for zc in (-6.0, -0.5):
            lt = RptLightDesc()
            lt.pos_dir[:] = [0.0, 5.05, zc]
            lt.type = 2.0
            lt.color[:] = [1.0, 0.96, 0.90]
            lt.intensity = 22.0
            lt.size_params[:] = [0.7, 3.0, 0.0, 1.0]
            lt.right_vec[:] = [1, 0, 0, 0]
            lt.up_vec[:] = [0, 0, 1, 0]
            lights.append(lt)
        return {
            "name": name,
            "mats": mats,
            "geoms": geoms,
            "lights": lights,
            "dome": (0.02, 0.025, 0.035),
            "eye": (0.35, 1.75, 4.4),
            "target": (0.0, 1.15, -4.5),
            "fovy_deg": 52.0,
            "rois": {
                "aisle_floor": (0.68, 0.95, 0.30, 0.70),
                "ceiling_dark": (0.02, 0.16, 0.12, 0.42),
                "left_boxes": (0.45, 0.72, 0.16, 0.36),
                "metal_sphere": (0.50, 0.68, 0.45, 0.58),
            },
            "zoom_roi": (0.58, 0.95, 0.24, 0.76),
        }

    if name == "robotics_table":
        # High-contrast manipulation workspace (dark table, white robot proxy, vivid target cubes)
        mats = [
            make_material((0.15, 0.17, 0.21), 0.50, 0.10, coat=0.25),  # 0: dark slate table
            make_material((0.28, 0.31, 0.36), 0.85),                   # 1: lab floor
            make_material((0.90, 0.92, 0.94), 0.28, 0.10),             # 2: white Franka shell
            make_material((0.30, 0.32, 0.35), 0.24, 0.85),             # 3: dark metallic joint
            make_material((0.90, 0.14, 0.12), 0.32, 0.05),             # 4: red target cube
            make_material((0.14, 0.45, 0.88), 0.30, 0.05),             # 5: blue distractor cube
        ]
        geoms = [
            (make_quad([-4, 0, -4], [4, 0, -4], [4, 0, 4], [-4, 0, 4], [0, 1, 0]), 1),
            (make_box(0.0, 0.40, 0.0, 1.4, 0.80, 1.0), 0),
            # Robot base + shoulder + forearm proxy
            (make_box(-0.38, 0.95, 0.0, 0.18, 0.30, 0.18), 2),
            (make_sphere(-0.38, 1.15, 0.0, 0.10, segs=32, rings=16), 3),
            (make_box(-0.14, 1.24, 0.02, 0.42, 0.10, 0.10), 2),
            (make_sphere(0.10, 1.22, 0.02, 0.08, segs=32, rings=16), 3),
            (make_box(0.10, 1.04, 0.02, 0.09, 0.28, 0.09), 2),
            # Target cubes on table (top at y = 0.80)
            (make_box(0.10, 0.84, 0.04, 0.08, 0.08, 0.08), 4),
            (make_box(0.28, 0.84, -0.18, 0.08, 0.08, 0.08), 5),
        ]
        l0 = RptLightDesc()
        l0.pos_dir[:] = [0.6, 2.8, 1.2]
        l0.type = 2.0
        l0.color[:] = [1.0, 0.98, 0.95]
        l0.intensity = 16.0
        l0.size_params[:] = [1.6, 1.6, 0.0, 1.0]
        l0.right_vec[:] = [1, 0, 0, 0]
        l0.up_vec[:] = [0, 0, 1, 0]
        return {
            "name": name,
            "mats": mats,
            "geoms": geoms,
            "lights": [l0],
            "dome": (0.20, 0.24, 0.30),
            "eye": (0.95, 1.55, 1.05),
            "target": (0.02, 0.92, 0.0),
            "fovy_deg": 45.0,
            "rois": {
                "table_surface": (0.58, 0.86, 0.20, 0.65),
                "red_cube": (0.54, 0.68, 0.42, 0.56),
                "robot_arm": (0.24, 0.54, 0.26, 0.54),
            },
            "zoom_roi": (0.35, 0.80, 0.25, 0.72),
        }

    raise ValueError(f"Unknown scene {name!r}; expected one of: cornell, warehouse_like, robotics_table")


# ---------------------------------------------------------------------------
# 3. Quantitative Image & Temporal Metrics
# ---------------------------------------------------------------------------


def compute_psnr(img: np.ndarray, ref: np.ndarray) -> float:
    mse = float(np.mean((img.astype(np.float32) - ref.astype(np.float32)) ** 2))
    if mse <= 1e-9:
        return 99.0
    return 10.0 * math.log10((255.0 * 255.0) / mse)


def compute_laplacian_stats(img: np.ndarray) -> dict[str, float]:
    f = img.astype(np.float32)
    lap = np.abs(4.0 * f[1:-1, 1:-1] - f[:-2, 1:-1] - f[2:, 1:-1] - f[1:-1, :-2] - f[1:-1, 2:])
    h8, w8 = (f.shape[0] // 8) * 8, (f.shape[1] // 8) * 8
    lap8 = 0.0
    if h8 >= 24 and w8 >= 24:
        d8 = f[:h8, :w8].reshape(h8 // 8, 8, w8 // 8, 8, 3).mean(axis=(1, 3))
        lap8 = float(
            np.abs(4.0 * d8[1:-1, 1:-1] - d8[:-2, 1:-1] - d8[2:, 1:-1] - d8[1:-1, :-2] - d8[1:-1, 2:]).mean()
        )
    return {
        "lap_mean": float(lap.mean()),
        "lap_p95": float(np.percentile(lap, 95)),
        "lap8": lap8,
        "dark_pct": float((f.max(axis=2) < 12.0).mean() * 100.0),
    }


def compute_temporal_stability(frames: list[np.ndarray]) -> dict[str, float]:
    """Measure frame-to-frame noise boiling & luminance jitter across moving camera frames."""
    if len(frames) < 2:
        return {"temporal_l1": 0.0, "temporal_hf_delta": 0.0, "luma_jitter_std": 0.0}
    l1s: list[float] = []
    hf_deltas: list[float] = []
    lumas: list[float] = []
    prev_lap: np.ndarray | None = None
    for i, fr in enumerate(frames):
        f = fr.astype(np.float32)
        lumas.append(float(f.mean()))
        lap = np.abs(4.0 * f[1:-1, 1:-1] - f[:-2, 1:-1] - f[2:, 1:-1] - f[1:-1, :-2] - f[1:-1, 2:])
        if i > 0:
            prev = frames[i - 1].astype(np.float32)
            l1s.append(float(np.abs(f - prev).mean()))
            assert prev_lap is not None
            hf_deltas.append(float(np.abs(lap - prev_lap).mean()))
        prev_lap = lap
    # Detrended luminance std catches global exposure/denoiser pumping
    x = np.arange(len(lumas), dtype=np.float32)
    y = np.array(lumas, dtype=np.float32)
    if len(lumas) >= 3:
        slope, intercept = np.polyfit(x, y, 1)
        jitter = float(np.std(y - (slope * x + intercept)))
    else:
        jitter = 0.0
    return {
        "temporal_l1": round(float(np.mean(l1s)), 4),
        "temporal_hf_delta": round(float(np.mean(hf_deltas)), 4),
        "luma_jitter_std": round(jitter, 4),
    }


def evaluate_against_gt(img: np.ndarray, gt: np.ndarray, rois: dict[str, tuple[float, float, float, float]]) -> dict[str, Any]:
    diff = np.abs(img.astype(np.float32) - gt.astype(np.float32))
    whole = compute_laplacian_stats(img)
    h, w, _ = img.shape
    roi_out: dict[str, dict[str, float]] = {}
    for rname, (fy0, fy1, fx0, fx1) in rois.items():
        y0, y1 = int(h * fy0), int(h * fy1)
        x0, x1 = int(w * fx0), int(w * fx1)
        sub = img[y0:y1, x0:x1]
        rsub = gt[y0:y1, x0:x1]
        st = compute_laplacian_stats(sub)
        st["psnr"] = round(compute_psnr(sub, rsub), 3)
        st["mean_diff"] = round(float(sub.astype(np.float32).mean() - rsub.astype(np.float32).mean()), 3)
        roi_out[rname] = {k: round(v, 4) for k, v in st.items()}
    return {
        "psnr": round(compute_psnr(img, gt), 3),
        "p999_err": round(float(np.percentile(diff, 99.9)), 2),
        "mean_bias": round(float(img.astype(np.float32).mean() - gt.astype(np.float32).mean()), 3),
        "lap_mean": round(whole["lap_mean"], 4),
        "lap8": round(whole["lap8"], 4),
        "dark_pct": round(whole["dark_pct"], 3),
        "rois": roi_out,
    }


# ---------------------------------------------------------------------------
# 4. Vulkan Engine Execution + Persistent 256-SPP GT Cache
# ---------------------------------------------------------------------------


def _gt_cache_path(cache_dir: Path, scene_name: str, width: int, height: int, bounces: int, total_spp: int) -> Path:
    key = hashlib.sha256(f"{scene_name}:{width}x{height}:b{bounces}:spp{total_spp}:v1".encode()).hexdigest()[:12]
    return cache_dir / f"gt_{scene_name}_{width}x{height}_spp{total_spp}_{key}.npy"


def _render_with_engine(
    lib: ctypes.CDLL,
    plugin_dir: Path,
    scene: dict[str, Any],
    *,
    width: int,
    height: int,
    env_overrides: dict[str, str],
    spp: int = 1,
    frames: int = 12,
    bounces: int = 4,
    denoise: int = 1,
    render_scale: float = 1.0,
    moving: bool = False,
    profile_out: dict[str, Any] | None = None,
) -> tuple[np.ndarray, float, list[np.ndarray]]:
    saved = {k: os.environ.get(k) for k in env_overrides}
    for k, v in env_overrides.items():
        os.environ[k] = v
    eng = None
    try:
        eng = lib.rpt_create(
            str(plugin_dir / "radeon-pathtracer.comp.spv").encode(),
            str(plugin_dir / "radeon-pathtracer-denoise.comp.spv").encode(),
            str(plugin_dir / "radeon-pathtracer-aa.comp.spv").encode(),
            str(plugin_dir / "radeon-pathtracer-restir-gi.comp.spv").encode(),
        )
        if not eng:
            raise RuntimeError("rpt_create returned NULL")
        if hasattr(lib, "rpt_set_render_scale"):
            lib.rpt_set_render_scale(eng, ctypes.c_float(float(render_scale)))

        mats = scene["mats"]
        geoms = scene["geoms"]
        lights = scene["lights"]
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
        dome = (ctypes.c_float * 3)(*scene["dome"])
        if lib.rpt_upload_scene(eng, len(geoms), ga, len(mats), ma, len(lights), la, dome) == 0:
            raise RuntimeError("rpt_upload_scene failed")

        ms = ctypes.c_double()
        bb, tu_, tc = ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint32()
        buf = np.empty((height, width, 4), dtype=np.uint8)
        ts: list[float] = []
        captured: list[np.ndarray] = []

        base_eye = np.array(scene["eye"], dtype=np.float64)
        tgt = np.array(scene["target"], dtype=np.float64)
        rel = base_eye - tgt

        has_prof = hasattr(lib, "rpt_set_profile_enabled") and hasattr(lib, "rpt_get_pass_timings_json")
        if has_prof and profile_out is not None:
            lib.rpt_set_profile_enabled.argtypes = [ctypes.c_void_p, ctypes.c_int]
            lib.rpt_set_profile_enabled.restype = None
            lib.rpt_get_pass_timings_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
            lib.rpt_get_pass_timings_json.restype = ctypes.c_uint32

        for f in range(frames):
            if f == 0:
                lib.rpt_reset_accumulation(eng, 1)
            if has_prof and profile_out is not None and f == max(0, frames - 2):
                lib.rpt_set_profile_enabled(eng, 1)
            if moving:
                ang = math.radians((f - frames / 2.0) * 1.4)
                ca, sa = math.cos(ang), math.sin(ang)
                rx = rel[0] * ca - rel[2] * sa
                rz = rel[0] * sa + rel[2] * ca
                ry = rel[1] + 0.04 * math.sin(f * 0.5)
                eye_f = (float(tgt[0] + rx), float(tgt[1] + ry), float(tgt[2] + rz))
            else:
                eye_f = scene["eye"]
            inv_v, inv_p, vp = make_camera_matrices(
                width, height, eye=eye_f, target=scene["target"], fovy_deg=scene["fovy_deg"]
            )
            want_readback = moving or (f == frames - 1)
            if want_readback:
                ok = lib.rpt_render_frame_aovs(
                    eng,
                    width,
                    height,
                    inv_v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    inv_p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    vp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    spp,
                    bounces,
                    ctypes.c_float(1.0),
                    denoise,
                    0,
                    0,
                    buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    None,
                    None,
                    None,
                    None,
                )
                if ok == 0:
                    raise RuntimeError("rpt_render_frame_aovs failed")
                captured.append(buf[:, :, :3].copy())
            else:
                ok = lib.rpt_render_frame(
                    eng,
                    width,
                    height,
                    inv_v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    inv_p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    vp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    spp,
                    bounces,
                    ctypes.c_float(1.0),
                    denoise,
                    0,
                    0,
                )
                if ok == 0:
                    raise RuntimeError("rpt_render_frame failed")
            lib.rpt_get_stats(eng, ctypes.byref(ms), ctypes.byref(bb), ctypes.byref(tu_), ctypes.byref(tc))
            if f >= min(2, frames - 1):
                ts.append(float(ms.value))
            if has_prof and profile_out is not None and f == max(0, frames - 2):
                jbuf = ctypes.create_string_buffer(4096)
                n = lib.rpt_get_pass_timings_json(eng, jbuf, 4096)
                if n > 0:
                    profile_out.update(json.loads(jbuf.value.decode("utf-8")))
                lib.rpt_set_profile_enabled(eng, 0)

        median_ms = float(np.median(ts)) if ts else float(ms.value)
        return captured[-1], round(median_ms, 3), captured
    finally:
        if eng:
            lib.rpt_destroy(eng)
        for k, prev in saved.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


def load_or_render_gt(
    lib: ctypes.CDLL,
    plugin_dir: Path,
    scene: dict[str, Any],
    *,
    width: int,
    height: int,
    bounces: int,
    gt_spp: int,
    gt_frames: int,
    cache_dir: Path,
    refresh: bool = False,
) -> tuple[np.ndarray, bool]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = _gt_cache_path(cache_dir, scene["name"], width, height, bounces, gt_spp * gt_frames)
    if path.is_file() and not refresh:
        return np.load(path), True
    gt_img, _, _ = _render_with_engine(
        lib,
        plugin_dir,
        scene,
        width=width,
        height=height,
        env_overrides={
            "ISAAC_RADEON_PT_BLOOM": "0",
            "ISAAC_RADEON_PT_AUTO_EXPOSURE": "0",
            "ISAAC_RADEON_PT_MOTION_BLUR": "0",
            "ISAAC_RADEON_PT_DENOISER": "off",
            "ISAAC_RADEON_PT_FXAA": "0",
            "ISAAC_RADEON_PT_UPSCALER": "off",
            "ISAAC_RADEON_PT_RADIANCE_CACHE": "0",
            "ISAAC_RADEON_PT_RESTIR_SPEC": "0",
            "ISAAC_RADEON_PT_WAVEFRONT": "0",
            "ISAAC_RADEON_PT_MAX_SAMPLES": "4096",
        },
        spp=gt_spp,
        frames=gt_frames,
        bounces=bounces,
        denoise=0,
        render_scale=1.0,
        moving=False,
    )
    np.save(path, gt_img)
    return gt_img, False


# ---------------------------------------------------------------------------
# 5. Visual 4-Panel A/B Comparison Sheet Builder
# ---------------------------------------------------------------------------


def build_ab_comparison_sheet(
    img_a: np.ndarray,
    img_b: np.ndarray,
    *,
    label_a: str,
    label_b: str,
    zoom_roi: tuple[float, float, float, float],
    summary_lines: list[str],
    out_path: Path,
) -> Path:
    from PIL import Image, ImageDraw

    h, w, _ = img_a.shape
    diff = np.abs(img_b.astype(np.float32) - img_a.astype(np.float32))
    diff_amp = np.clip(diff * 8.0, 0.0, 255.0)
    # Inferno-like heat map with mild gamma so subtle denoiser deltas pop clearly
    mag = np.power(np.clip(diff_amp.max(axis=2) / 255.0, 0.0, 1.0), 0.75)
    heat = np.stack(
        [
            np.clip(mag * 2.2, 0.0, 1.0),
            np.clip((mag - 0.35) * 2.0, 0.0, 1.0),
            np.clip(0.35 * (1.0 - np.abs(mag - 0.25) * 3.0) + np.maximum(0.0, mag - 0.7) * 3.3, 0.0, 1.0),
        ],
        axis=-1,
    )
    heat_u8 = (heat * 255.0 + 0.5).astype(np.uint8)

    # 2x split zoom crop (left half A, right half B) on the zoom_roi
    fy0, fy1, fx0, fx1 = zoom_roi
    y0, y1 = int(h * fy0), int(h * fy1)
    x0, x1 = int(w * fx0), int(w * fx1)
    crop_a = Image.fromarray(img_a[y0:y1, x0:x1]).resize((w, h), Image.Resampling.NEAREST)
    crop_b = Image.fromarray(img_b[y0:y1, x0:x1]).resize((w, h), Image.Resampling.NEAREST)
    split = np.array(crop_a, dtype=np.uint8)
    split[:, w // 2 :, :] = np.array(crop_b, dtype=np.uint8)[:, w // 2 :, :]
    split[:, max(0, w // 2 - 1) : min(w, w // 2 + 2), :] = np.array([255, 220, 40], dtype=np.uint8)

    banner_h = 56 + 18 * max(1, len(summary_lines))
    canvas = Image.new("RGB", (w * 2, h * 2 + banner_h), (14, 17, 23))
    canvas.paste(Image.fromarray(img_a), (0, banner_h))
    canvas.paste(Image.fromarray(img_b), (w, banner_h))
    canvas.paste(Image.fromarray(heat_u8), (0, banner_h + h))
    canvas.paste(Image.fromarray(split), (w, banner_h + h))

    draw = ImageDraw.Draw(canvas)
    draw.text((16, 12), f"Shader Lab A/B: {label_a}  vs  {label_b}", fill=(245, 248, 255))
    for idx, line in enumerate(summary_lines):
        draw.text((16, 36 + idx * 18), line, fill=(195, 212, 235))

    def _tag(x: int, y: int, text: str) -> None:
        tw = min(w - 12, 16 + len(text) * 7)
        draw.rectangle([(x + 8, y + 8), (x + 8 + tw, y + 30)], fill=(12, 15, 22))
        draw.text((x + 14, y + 13), text, fill=(242, 246, 255))

    _tag(0, banner_h, f"A: {label_a}")
    _tag(w, banner_h, f"B: {label_b}")
    _tag(0, banner_h + h, "8x Amplified |B - A| Heatmap")
    _tag(w, banner_h + h, f"ROI Zoom Split (Left=A | Right=B)")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def _parse_spec(spec: str, extra_env: list[str] | None = None) -> tuple[str, dict[str, str], int, float]:
    """Parse preset name (`wmma`) or `preset+KEY=VAL,KEY2=VAL2` into (label, env, denoise, scale)."""
    parts = spec.split("+")
    base = parts[0]
    if base in PRESETS:
        env = dict(PRESETS[base]["env"])
        denoise = int(PRESETS[base]["denoise"])
        scale = float(PRESETS[base]["scale"])
    else:
        env = {}
        denoise = 1
        scale = 1.0
        parts = [spec]
    for seg in parts[1:] if base in PRESETS else parts:
        for kv in seg.split(","):
            if "=" in kv:
                k, v = kv.split("=", 1)
                if k == "SCALE":
                    scale = float(v)
                elif k == "DENOISE":
                    denoise = int(v)
                else:
                    env[k] = v
    for kv in extra_env or []:
        if "=" in kv:
            k, v = kv.split("=", 1)
            env[k] = v
    return spec, env, denoise, scale


def _load_engine_lib(plugin_dir: Path) -> ctypes.CDLL:
    so = plugin_dir / "libradeon_pathtracer_engine.so"
    if not so.is_file():
        raise FileNotFoundError(f"Engine library not found at {so}; run `./scripts/dev.sh build` first.")
    lib = ctypes.CDLL(str(so))
    bind_rpt_core_api(lib)
    if hasattr(lib, "rpt_set_render_scale"):
        lib.rpt_set_render_scale.argtypes = [ctypes.c_void_p, ctypes.c_float]
        lib.rpt_set_render_scale.restype = ctypes.c_int
    return lib


# ---------------------------------------------------------------------------
# 6. CLI Entrypoints
# ---------------------------------------------------------------------------


def _cmd_compile(args: argparse.Namespace) -> int:
    res = compile_shaders_parallel(
        force_all=args.all,
        only_substr=args.only,
        validate=not args.no_validate,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        val_tag = "+spirv-val" if res["validated_with_spirv_val"] else ""
        print(
            f"SHADER_LAB_COMPILE={'PASS' if res['ok'] else 'FAIL'} "
            f"compiled={res['compiled']} failed={res['failed']} ({res['elapsed_ms']} ms{val_tag})"
        )
        for r in res["results"]:
            if r["ok"]:
                print(f"  OK   {r['shader']:36s} {r['bytes']:7d} B  ({r['ms']:5.1f} ms)")
            else:
                print(f"  FAIL {r['shader']} [{r['stage']}]:\n{r['err']}")
    return 0 if res["ok"] else 1


def _cmd_bench(args: argparse.Namespace) -> int:
    if not args.no_compile:
        comp = compile_shaders_parallel(validate=True)
        if not comp["ok"]:
            print("Shader compile failed:", comp, file=sys.stderr)
            return 1

    lib = _load_engine_lib(args.plugin_dir)
    scene = build_scene(args.scene)
    gt_img, gt_cached = load_or_render_gt(
        lib,
        args.plugin_dir,
        scene,
        width=args.width,
        height=args.height,
        bounces=args.bounces,
        gt_spp=args.gt_spp,
        gt_frames=args.gt_frames,
        cache_dir=args.gt_cache_dir,
        refresh=args.refresh_gt,
    )

    specs = list(PRESETS.keys()) if args.preset == "all" else [s.strip() for s in args.preset.split(",") if s.strip()]
    results: dict[str, Any] = {}
    for sp in specs:
        label, env, denoise, scale = _parse_spec(sp, args.env)
        prof: dict[str, Any] = {}
        img, ms_static, _ = _render_with_engine(
            lib,
            args.plugin_dir,
            scene,
            width=args.width,
            height=args.height,
            env_overrides=env,
            spp=args.spp,
            frames=args.frames,
            bounces=args.bounces,
            denoise=denoise,
            render_scale=scale,
            moving=False,
            profile_out=prof if args.profile else None,
        )
        metrics = evaluate_against_gt(img, gt_img, scene["rois"])
        metrics["ms"] = ms_static
        if prof:
            metrics["gpu_profile"] = prof
        metrics["fps"] = round(1000.0 / max(ms_static, 1e-3), 2)
        if args.moving:
            mov_img, ms_mov, mov_frames = _render_with_engine(
                lib,
                args.plugin_dir,
                scene,
                width=args.width,
                height=args.height,
                env_overrides=env,
                spp=args.spp,
                frames=args.moving_frames,
                bounces=args.bounces,
                denoise=denoise,
                render_scale=scale,
                moving=True,
            )
            tstab = compute_temporal_stability(mov_frames)
            mlap = compute_laplacian_stats(mov_img)
            metrics["moving"] = {
                "ms": ms_mov,
                "fps": round(1000.0 / max(ms_mov, 1e-3), 2),
                "lap_mean": round(mlap["lap_mean"], 4),
                "lap8": round(mlap["lap8"], 4),
                **tstab,
            }
        if args.save_dir:
            from PIL import Image

            args.save_dir.mkdir(parents=True, exist_ok=True)
            safe = label.replace("/", "_").replace("=", "_").replace(",", "_")
            Image.fromarray(img).save(args.save_dir / f"{scene['name']}_{safe}.png")
        results[label] = metrics

    payload = {
        "scene": args.scene,
        "resolution": f"{args.width}x{args.height}",
        "spp": args.spp,
        "frames": args.frames,
        "bounces": args.bounces,
        "gt_cached": gt_cached,
        "presets": results,
    }
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"=== Shader Lab Bench: scene={args.scene} {args.width}x{args.height} "
            f"spp={args.spp} frames={args.frames} (gt_cached={gt_cached}) ==="
        )
        hdr = f"{'Preset':18s} {'PSNR':>7s} {'Lap1:1':>7s} {'Blotch8':>8s} {'Bias':>7s} {'ms':>7s} {'FPS':>7s}"
        if args.moving:
            hdr += f" {'MovMs':>7s} {'Flicker':>8s}"
        print(hdr)
        for name, m in results.items():
            line = (
                f"{name:18s} {m['psnr']:7.2f} {m['lap_mean']:7.3f} {m['lap8']:8.3f} "
                f"{m['mean_bias']:+7.2f} {m['ms']:7.2f} {m['fps']:7.1f}"
            )
            if args.moving and "moving" in m:
                mv = m["moving"]
                line += f" {mv['ms']:7.2f} {mv['temporal_hf_delta']:8.3f}"
            print(line)
            if args.profile and "gpu_profile" in m:
                gp = m["gpu_profile"]
                parts = "  ".join(f"{p['name']}={p['ms']:.2f}ms({p['pct']:.0f}%)" for p in gp.get("passes", []))
                print(f"    [GPU {gp.get('gpu_total_ms', 0.0):.2f} ms] {parts}")
        summary_presets: dict[str, Any] = {}
        for k, v in results.items():
            entry: dict[str, Any] = {
                "psnr": v["psnr"],
                "lap_mean": v["lap_mean"],
                "lap8": v["lap8"],
                "ms": v["ms"],
                "fps": v["fps"],
            }
            if "moving" in v:
                entry["moving_ms"] = v["moving"]["ms"]
                entry["flicker"] = v["moving"]["temporal_hf_delta"]
            summary_presets[k] = entry
        print("SHADER_LAB_BENCH=" + json.dumps({"scene": args.scene, "presets": summary_presets}))
    return 0


def _cmd_ab(args: argparse.Namespace) -> int:
    if not args.no_compile:
        comp = compile_shaders_parallel(validate=True)
        if not comp["ok"]:
            print("Shader compile failed:", comp, file=sys.stderr)
            return 1

    lib = _load_engine_lib(args.plugin_dir)
    scene = build_scene(args.scene)
    gt_img, gt_cached = load_or_render_gt(
        lib,
        args.plugin_dir,
        scene,
        width=args.width,
        height=args.height,
        bounces=args.bounces,
        gt_spp=args.gt_spp,
        gt_frames=args.gt_frames,
        cache_dir=args.gt_cache_dir,
        refresh=False,
    )

    la, env_a, dn_a, sc_a = _parse_spec(args.a)
    lb, env_b, dn_b, sc_b = _parse_spec(args.b)
    img_a, ms_a, _ = _render_with_engine(
        lib, args.plugin_dir, scene, width=args.width, height=args.height,
        env_overrides=env_a, spp=args.spp, frames=args.frames, bounces=args.bounces,
        denoise=dn_a, render_scale=sc_a, moving=False,
    )
    img_b, ms_b, _ = _render_with_engine(
        lib, args.plugin_dir, scene, width=args.width, height=args.height,
        env_overrides=env_b, spp=args.spp, frames=args.frames, bounces=args.bounces,
        denoise=dn_b, render_scale=sc_b, moving=False,
    )
    ma = evaluate_against_gt(img_a, gt_img, scene["rois"])
    mb = evaluate_against_gt(img_b, gt_img, scene["rois"])
    ma["ms"], ma["fps"] = ms_a, round(1000.0 / max(ms_a, 1e-3), 2)
    mb["ms"], mb["fps"] = ms_b, round(1000.0 / max(ms_b, 1e-3), 2)

    deltas = {
        "psnr_delta": round(mb["psnr"] - ma["psnr"], 3),
        "lap_mean_delta": round(mb["lap_mean"] - ma["lap_mean"], 4),
        "lap8_delta": round(mb["lap8"] - ma["lap8"], 4),
        "ms_delta": round(ms_b - ms_a, 3),
        "speedup_x": round(ms_a / max(ms_b, 1e-3), 3),
        "ab_rmse": round(float(np.sqrt(np.mean((img_b.astype(np.float32) - img_a.astype(np.float32)) ** 2))), 3),
    }
    summary_lines = [
        f"Scene: {args.scene} ({args.width}x{args.height}, {args.spp} SPP x {args.frames}f, GT cached={gt_cached})",
        f"PSNR: A={ma['psnr']:.2f} vs B={mb['psnr']:.2f} ({deltas['psnr_delta']:+.2f} dB) | "
        f"Lap1:1: {ma['lap_mean']:.3f}->{mb['lap_mean']:.3f} | Blotch8: {ma['lap8']:.3f}->{mb['lap8']:.3f}",
        f"Speed: A={ms_a:.2f}ms ({ma['fps']:.1f} FPS) vs B={ms_b:.2f}ms ({mb['fps']:.1f} FPS, {deltas['speedup_x']:.2f}x) | "
        f"A<->B RMSE={deltas['ab_rmse']:.2f}",
    ]
    out_png = build_ab_comparison_sheet(
        img_a, img_b, label_a=la, label_b=lb, zoom_roi=scene["zoom_roi"],
        summary_lines=summary_lines, out_path=args.out,
    )
    payload = {"scene": args.scene, "a": {"label": la, **ma}, "b": {"label": lb, **mb}, "deltas": deltas, "sheet": str(out_png)}
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        for line in summary_lines:
            print(" ", line)
        print(f"SHADER_LAB_AB_SHEET={out_png}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Fast Vulkan Shader & Denoiser Iteration Lab.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("compile", help="Parallel incremental GLSL->SPIR-V compile + spirv-val")
    pc.add_argument("--all", action="store_true", help="Recompile all pathtracer shaders")
    pc.add_argument("--only", default="", help="Compile shaders whose filename contains substring")
    pc.add_argument("--no-validate", action="store_true")
    pc.add_argument("--json", action="store_true")
    pc.set_defaults(func=_cmd_compile)

    pb = sub.add_parser("bench", help="Benchmark presets with cached 256-SPP GT & moving-camera stability")
    pb.add_argument("--preset", default="atrous,wmma", help="Comma-separated presets or 'all'")
    pb.add_argument("--scene", choices=["cornell", "warehouse_like", "robotics_table"], default="warehouse_like")
    pb.add_argument("--width", type=int, default=960)
    pb.add_argument("--height", type=int, default=540)
    pb.add_argument("--spp", type=int, default=1)
    pb.add_argument("--frames", type=int, default=12)
    pb.add_argument("--bounces", type=int, default=4)
    pb.add_argument("--gt-spp", type=int, default=16)
    pb.add_argument("--gt-frames", type=int, default=16)
    pb.add_argument("--moving", action="store_true", help="Also run orbital moving-camera temporal stability bench")
    pb.add_argument("--moving-frames", type=int, default=16)
    pb.add_argument("--profile", action="store_true", help="Print per-pass Vulkan hardware GPU timestamps per preset")
    pb.add_argument("--env", action="append", default=[], help="Extra KEY=VAL override")
    pb.add_argument("--gt-cache-dir", type=Path, default=DEFAULT_GT_CACHE_DIR)
    pb.add_argument("--refresh-gt", action="store_true")
    pb.add_argument("--plugin-dir", type=Path, default=DEFAULT_PLUGIN_DIR)
    pb.add_argument("--save-dir", type=Path, default=None)
    pb.add_argument("--json-out", type=Path, default=None)
    pb.add_argument("--no-compile", action="store_true")
    pb.add_argument("--json", action="store_true")
    pb.set_defaults(func=_cmd_bench)

    pa = sub.add_parser("ab", help="Render two presets side-by-side into a 4-panel diff & zoom PNG sheet")
    pa.add_argument("--a", required=True, help="Baseline preset/spec (e.g. atrous)")
    pa.add_argument("--b", required=True, help="Candidate preset/spec (e.g. wmma)")
    pa.add_argument("--scene", choices=["cornell", "warehouse_like", "robotics_table"], default="warehouse_like")
    pa.add_argument("--width", type=int, default=960)
    pa.add_argument("--height", type=int, default=540)
    pa.add_argument("--spp", type=int, default=1)
    pa.add_argument("--frames", type=int, default=12)
    pa.add_argument("--bounces", type=int, default=4)
    pa.add_argument("--gt-spp", type=int, default=16)
    pa.add_argument("--gt-frames", type=int, default=16)
    pa.add_argument("--gt-cache-dir", type=Path, default=DEFAULT_GT_CACHE_DIR)
    pa.add_argument("--plugin-dir", type=Path, default=DEFAULT_PLUGIN_DIR)
    pa.add_argument("--out", type=Path, default=REPO_ROOT / ".dev-runs" / "ab_sheet.png")
    pa.add_argument("--json-out", type=Path, default=None)
    pa.add_argument("--no-compile", action="store_true")
    pa.add_argument("--json", action="store_true")
    pa.set_defaults(func=_cmd_ab)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
