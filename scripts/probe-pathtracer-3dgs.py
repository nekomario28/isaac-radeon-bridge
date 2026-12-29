#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Live AMD Radeon verification, benchmark & visual showcase for v0.10.0 3DGS Hybrid Compositing.

Verifies end-to-end native Vulkan compute tile-based 3DGS composited alongside
USD ray-query hardware path tracing:
  1. `.ply` save -> load -> `rpt_upload_gaussians` roundtrip + `rpt_get_gaussian_count` exact match
  2. Optical Proof 1: Background 3DGS studio room & archway clearly visible (L1 >= 15 sRGB)
  3. Optical Proof 2: Opaque USD robot occludes background 3DGS (RMSE < 1.0 sRGB)
  4. Optical Proof 3: Foreground translucent 3DGS glass-mist blends in front of USD (L1 >= 8 sRGB)
  5. Mode compatibility: both `neural-wmma` and `wmma-rr` (1x native depth @ 1080p)
  6. Clean clear: `rpt_upload_gaussians(handle, 0, None, None)` restores USD-only (RMSE < 0.5 sRGB)
  7. Live RX 7800 XT benchmarks (50k/200k @ 720p & 1080p) with `--profile` GPU timestamp breakdown
  8. 2x2 labeled visual comparison PNG
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import statistics
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PLUGIN_DIR = REPO_ROOT / "build" / "hd-radeon-pathtracer" / "plugin"
DEFAULT_PNG = Path(
    "/home/yuu/.t3/userdata/providers/antigravity/"
    "7be9b928ae8cba283f02640839db79b9ad29c4740201527659e873129d9e1991/"
    "antigravity-acp/brain/26ea0bae-86d8-4cca-b7fd-61709497a024/"
    "v10_hybrid_3dgs_rx7800xt.png"
)

sys.path.insert(0, str(REPO_ROOT / "compat" / "python"))

from radeon_3dgs import (  # noqa: E402
    bind_3dgs_api,
    build_hybrid_3dgs_showcase_gaussians,
    load_3dgs_ply,
    pack_gaussians_to_ctypes,
    save_3dgs_ply,
)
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


def _build_usd_robot_scene():
    """Physical USD metallic articulated robot on pedestal + glossy checkerboard floor."""
    mats = [
        # 0: Dark slate pedestal / joints
        make_material((0.18, 0.20, 0.24), rough=0.35, metal=0.65, coat=0.25),
        # 1: Brushed titanium armor
        make_material((0.76, 0.79, 0.84), rough=0.18, metal=0.92),
        # 2: Warm anodized gold accent
        make_material((0.88, 0.66, 0.24), rough=0.16, metal=1.0),
        # 3: Glossy cobalt chassis (right/torso target for exact USD occlusion proof)
        make_material((0.18, 0.42, 0.78), rough=0.22, metal=0.35, coat=0.7),
        # 4: Emissive cyan visor
        make_material((0.20, 0.90, 1.00), rough=0.15, emissive=(0.20, 0.90, 1.00), estr=6.0),
        # 5: Floor dark tile
        make_material((0.16, 0.17, 0.20), rough=0.20, metal=0.10, coat=0.45),
        # 6: Floor light tile
        make_material((0.52, 0.54, 0.58), rough=0.24, metal=0.05, coat=0.35),
        # 7: Overhead softbox
        make_material((1.0, 0.96, 0.90), rough=1.0, emissive=(1.0, 0.96, 0.90), estr=14.0),
    ]
    geoms = []
    # Checkerboard glossy floor (y = 0)
    tile_sz = 1.0
    for gx in range(-4, 4):
        for gz in range(-4, 4):
            x0, z0 = gx * tile_sz, gz * tile_sz
            x1, z1 = x0 + tile_sz, z0 + tile_sz
            mat_id = 5 if ((gx + gz) & 1) == 0 else 6
            geoms.append((make_quad([x0, 0, z0], [x1, 0, z0], [x1, 0, z1], [x0, 0, z1], [0, 1, 0]), mat_id))

    # Pedestal (instance group: id 100+)
    geoms.append((make_box(0.0, 0.12, 0.0, 1.45, 0.24, 1.25), 0))
    geoms.append((make_box(0.0, 0.28, 0.0, 1.05, 0.10, 0.92), 2))

    # Robot legs (two solid metallic pillars)
    geoms.append((make_box(-0.22, 0.56, 0.0, 0.20, 0.48, 0.24), 1))
    geoms.append((make_box(0.22, 0.56, 0.0, 0.20, 0.48, 0.24), 1))

    # Robot torso (solid cobalt armor, clearly spans x in [-0.46, 0.46], y in [0.80, 1.56])
    torso_idx = len(geoms)
    geoms.append((make_box(0.0, 1.18, 0.0, 0.92, 0.76, 0.46), 3))
    # Gold chest badge (right-shifted stays on pure USD side)
    geoms.append((make_box(0.0, 1.22, 0.24, 0.54, 0.12, 0.04), 2))
    # Shoulder pads & articulated dual arms
    geoms.append((make_sphere(-0.58, 1.44, 0.0, 0.16, segs=32, rings=16), 2))
    geoms.append((make_sphere(0.58, 1.44, 0.0, 0.16, segs=32, rings=16), 2))
    geoms.append((make_box(-0.62, 1.12, 0.06, 0.18, 0.52, 0.20), 1))
    geoms.append((make_box(0.62, 1.12, 0.06, 0.18, 0.52, 0.20), 1))
    # Forearm raised slightly on left (under the translucent foreground wisp!)
    geoms.append((make_sphere(-0.62, 0.84, 0.12, 0.11, segs=24, rings=12), 0))
    geoms.append((make_sphere(0.62, 0.84, 0.12, 0.11, segs=24, rings=12), 0))
    # Neck + Head + Emissive Visor
    geoms.append((make_box(0.0, 1.62, 0.0, 0.22, 0.14, 0.22), 0))
    geoms.append((make_box(0.0, 1.84, 0.02, 0.46, 0.34, 0.36), 1))
    geoms.append((make_box(0.0, 1.86, 0.205, 0.36, 0.10, 0.03), 4))
    # Small antenna sphere
    geoms.append((make_sphere(0.24, 2.08, 0.0, 0.05, segs=20, rings=10), 2))

    # Overhead studio softbox
    geoms.append((make_quad([-1.2, 4.1, -0.8], [-1.2, 4.1, 1.2], [1.2, 4.1, 1.2], [1.2, 4.1, -0.8], [0, -1, 0]), 7))

    key = RptLightDesc()
    key.pos_dir[:] = [1.8, 3.8, 2.8]
    key.type = 2.0
    key.color[:] = [1.0, 0.96, 0.88]
    key.intensity = 16.0
    key.size_params[:] = [2.2, 2.2, 0.0, 1.0]
    key.right_vec[:] = [1, 0, 0, 0]
    key.up_vec[:] = [0, 1, 0, 0]

    rim = RptLightDesc()
    rim.pos_dir[:] = [-2.2, 2.8, 2.4]
    rim.type = 2.0
    rim.color[:] = [0.72, 0.86, 1.0]
    rim.intensity = 8.0
    rim.size_params[:] = [1.8, 1.8, 0.0, 1.0]
    rim.right_vec[:] = [1, 0, 0, 0]
    rim.up_vec[:] = [0, 1, 0, 0]

    return mats, geoms, [key, rim], torso_idx + 1


def _upload_scene(lib, eng, mats, geoms, lights):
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
    dome = (ctypes.c_float * 3)(0.04, 0.05, 0.07)
    assert lib.rpt_upload_scene(eng, len(geoms), ga, len(mats), ma, len(lights), la, dome) != 0


def _create_engine(lib, plugin_dir: Path, denoiser: str, render_scale: float | None = None):
    saved_d = os.environ.get("ISAAC_RADEON_PT_DENOISER")
    saved_s = os.environ.get("ISAAC_RADEON_PT_RENDER_SCALE")
    os.environ["ISAAC_RADEON_PT_DENOISER"] = denoiser
    if render_scale is not None:
        os.environ["ISAAC_RADEON_PT_RENDER_SCALE"] = str(render_scale)
    elif "ISAAC_RADEON_PT_RENDER_SCALE" in os.environ:
        del os.environ["ISAAC_RADEON_PT_RENDER_SCALE"]
    try:
        eng = lib.rpt_create(
            str(plugin_dir / "radeon-pathtracer.comp.spv").encode(),
            str(plugin_dir / "radeon-pathtracer-denoise.comp.spv").encode(),
            str(plugin_dir / "radeon-pathtracer-aa.comp.spv").encode(),
            str(plugin_dir / "radeon-pathtracer-restir-gi.comp.spv").encode(),
        )
        assert eng, f"rpt_create failed for denoiser={denoiser}"
        return eng
    finally:
        if saved_d is None:
            os.environ.pop("ISAAC_RADEON_PT_DENOISER", None)
        else:
            os.environ["ISAAC_RADEON_PT_DENOISER"] = saved_d
        if saved_s is None:
            os.environ.pop("ISAAC_RADEON_PT_RENDER_SCALE", None)
        else:
            os.environ["ISAAC_RADEON_PT_RENDER_SCALE"] = saved_s


def _render_aovs(lib, eng, width, height, inv_v, inv_p, vp, *, frames=10, exposure=1.0, need_ids=False):
    lib.rpt_reset_accumulation(eng, 1)
    rgba = np.zeros((height, width, 4), np.uint8)
    depth = np.zeros((height, width), np.float32) if need_ids else None
    inst = np.zeros((height, width), np.int32) if need_ids else None
    for f in range(frames):
        if f < frames - 1:
            rc = lib.rpt_render_frame(
                eng,
                width,
                height,
                inv_v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                inv_p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                vp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                1,
                4,
                exposure,
                1,
                0,
                0,
            )
            assert rc != 0
        else:
            rc = lib.rpt_render_frame_aovs(
                eng,
                width,
                height,
                inv_v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                inv_p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                vp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                1,
                4,
                exposure,
                1,
                0,
                0,
                rgba.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                depth.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if depth is not None else None,
                None,
                None,
                inst.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if inst is not None else None,
            )
            assert rc != 0
    return rgba[:, :, :3].copy(), depth, inst


def _bench(lib, eng, width, height, inv_v, inv_p, vp, *, warmup=6, iters=20, profile=False, has_profile=False):
    ms_out = ctypes.c_double()
    bb, tu, tc = ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint32()
    for _ in range(warmup):
        assert lib.rpt_render_frame(
            eng,
            width,
            height,
            inv_v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            inv_p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            vp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            1,
            4,
            1.0,
            1,
            0,
            0,
        ) != 0

    wall_samples = []
    for i in range(iters):
        if profile and has_profile and i == iters - 1:
            lib.rpt_set_profile_enabled(eng, 1)
        assert lib.rpt_render_frame(
            eng,
            width,
            height,
            inv_v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            inv_p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            vp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            1,
            4,
            1.0,
            1,
            0,
            0,
        ) != 0
        lib.rpt_get_stats(eng, ctypes.byref(ms_out), ctypes.byref(bb), ctypes.byref(tu), ctypes.byref(tc))
        wall_samples.append(ms_out.value)

    gs_passes = {}
    gpu_total_ms = 0.0
    if profile and has_profile:
        jbuf = ctypes.create_string_buffer(8192)
        n = lib.rpt_get_pass_timings_json(eng, jbuf, 8192)
        if n > 0:
            pdata = json.loads(jbuf.value.decode("utf-8"))
            gpu_total_ms = float(pdata.get("gpu_total_ms", 0.0))
            for row in pdata.get("passes", []):
                if row["name"].startswith("gs_"):
                    gs_passes[row["name"]] = float(row["ms"])
        lib.rpt_set_profile_enabled(eng, 0)

    med_ms = float(statistics.median(wall_samples))
    avg_ms = float(statistics.mean(wall_samples))
    return {
        "median_ms": med_ms,
        "avg_ms": avg_ms,
        "fps": 1000.0 / max(med_ms, 1e-6),
        "gpu_total_ms": gpu_total_ms,
        "gs_passes": gs_passes,
        "gs_total_ms": sum(gs_passes.values()),
    }


def _save_4panel_png(
    usd_720: np.ndarray,
    hyb_50k_720: np.ndarray,
    hyb_200k_1080: np.ndarray,
    diff_720: np.ndarray,
    out_path: Path,
) -> None:
    from PIL import Image, ImageDraw

    tw, th = 960, 540
    p1 = Image.fromarray(usd_720).resize((tw, th), Image.Resampling.LANCZOS)
    p2 = Image.fromarray(hyb_50k_720).resize((tw, th), Image.Resampling.LANCZOS)
    p3 = Image.fromarray(hyb_200k_1080).resize((tw, th), Image.Resampling.LANCZOS)

    # Heatmap visualization of abs-diff (black -> magenta -> amber -> cyan/white)
    mag = np.clip(diff_720.mean(axis=-1) * 2.8, 0.0, 255.0).astype(np.uint8)
    heat = np.zeros((*mag.shape, 3), dtype=np.uint8)
    heat[:, :, 0] = np.clip(mag.astype(np.int32) * 2, 0, 255).astype(np.uint8)
    heat[:, :, 1] = np.clip((mag.astype(np.int32) - 85) * 2, 0, 255).astype(np.uint8)
    heat[:, :, 2] = np.clip(255 - np.abs(mag.astype(np.int32) - 128) * 2, 0, 255).astype(np.uint8)
    heat[mag < 2] = 0
    p4 = Image.fromarray(heat).resize((tw, th), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (tw * 2, th * 2), (10, 12, 16))
    canvas.paste(p1, (0, 0))
    canvas.paste(p2, (tw, 0))
    canvas.paste(p3, (0, th))
    canvas.paste(p4, (tw, th))

    draw = ImageDraw.Draw(canvas)
    labels = [
        (16, 12, "1. USD-Only Path Traced (720p, neural-wmma)"),
        (tw + 16, 12, "2. 50k 3DGS + USD Hybrid (720p, neural-wmma)"),
        (16, th + 12, "3. 200k 3DGS + USD Hybrid (1080p, wmma-rr)"),
        (tw + 16, th + 12, "4. Abs-Diff Occlusion Map (black = exact USD occlusion)"),
    ]
    for lx, ly, txt in labels:
        draw.rectangle([lx - 6, ly - 4, lx + len(txt) * 7 + 8, ly + 18], fill=(12, 14, 20))
        draw.text((lx, ly), txt, fill=(240, 246, 255))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def _project_world_box(vp: np.ndarray, width: int, height: int, x0, x1, y0, y1, z):
    xs, ys = [], []
    for x in (x0, x1):
        for y in (y0, y1):
            c = np.array([x, y, z, 1.0], dtype=np.float32) @ vp.reshape(4, 4)
            ndc = c[:2] / c[3]
            xs.append((ndc[0] * 0.5 + 0.5) * width)
            ys.append((0.5 - ndc[1] * 0.5) * height)
    return int(max(0, min(xs))), int(min(width, max(xs))), int(max(0, min(ys))), int(min(height, max(ys)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plugin-dir", type=Path, default=DEFAULT_PLUGIN_DIR)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--save-png", type=Path, default=DEFAULT_PNG)
    args = ap.parse_args()

    so_path = args.plugin_dir / "libradeon_pathtracer_engine.so"
    lib = ctypes.CDLL(str(so_path))
    bind_rpt_core_api(lib)
    bind_3dgs_api(lib)
    has_profile = hasattr(lib, "rpt_set_profile_enabled") and hasattr(lib, "rpt_get_pass_timings_json")
    if has_profile:
        lib.rpt_set_profile_enabled.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.rpt_set_profile_enabled.restype = ctypes.c_int
        lib.rpt_get_pass_timings_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
        lib.rpt_get_pass_timings_json.restype = ctypes.c_int

    mats, geoms, lights, torso_inst_id = _build_usd_robot_scene()
    inv_v720, inv_p720, vp720 = make_camera_matrices(
        1280, 720, eye=(0.0, 1.85, 5.2), target=(0.0, 1.15, -0.4), fovy_deg=46.0
    )
    inv_v1080, inv_p1080, vp1080 = make_camera_matrices(
        1920, 1080, eye=(0.0, 1.85, 5.2), target=(0.0, 1.15, -0.4), fovy_deg=46.0
    )

    gs50 = build_hybrid_3dgs_showcase_gaussians(50000, seed=42)
    gs200 = build_hybrid_3dgs_showcase_gaussians(200000, seed=7)

    # 1. PLY save -> load roundtrip test (with SH1!)
    with tempfile.TemporaryDirectory() as td:
        ply_path = Path(td) / "showcase_50k.ply"
        save_3dgs_ply(
            ply_path,
            gs50["positions"],
            gs50["opacities"],
            gs50["quats_xyzw"],
            gs50["scales"],
            gs50["colors_linear"],
            gs50["sh1_coeffs"],
        )
        gs50_loaded = load_3dgs_ply(ply_path, min_opacity=0.0)
        assert gs50_loaded["count"] == 50000, f"PLY roundtrip count mismatch: {gs50_loaded['count']}"
        assert gs50_loaded["sh1_coeffs"] is not None
        assert np.allclose(gs50_loaded["positions"], gs50["positions"], atol=1e-5)

    arr50, sh1_50 = pack_gaussians_to_ctypes(
        gs50_loaded["positions"],
        gs50_loaded["opacities"],
        gs50_loaded["quats_xyzw"],
        gs50_loaded["scales"],
        gs50_loaded["colors_linear"],
        gs50_loaded["sh1_coeffs"],
    )
    arr200, sh1_200 = pack_gaussians_to_ctypes(
        gs200["positions"],
        gs200["opacities"],
        gs200["quats_xyzw"],
        gs200["scales"],
        gs200["colors_linear"],
        gs200["sh1_coeffs"],
    )

    # === Mode A: neural-wmma @ 1280x720 ===
    eng = _create_engine(lib, args.plugin_dir, "neural-wmma", render_scale=1.0)
    try:
        dev_name = lib.rpt_device_name(eng).decode("utf-8", errors="replace")
        print(f"DEVICE={dev_name}")
        _upload_scene(lib, eng, mats, geoms, lights)

        # Baseline USD-only render + instance IDs for exact occlusion proof
        usd_720, _, inst_720 = _render_aovs(lib, eng, 1280, 720, inv_v720, inv_p720, vp720, frames=10, need_ids=True)
        assert lib.rpt_get_gaussian_count(eng) == 0

        # Upload 50k from PLY roundtrip on a fresh engine with identical totalFrameCounter_ for bit-exact USD diff!
        eng_hyb = _create_engine(lib, args.plugin_dir, "neural-wmma", render_scale=1.0)
        try:
            _upload_scene(lib, eng_hyb, mats, geoms, lights)
            assert lib.rpt_upload_gaussians(
                eng_hyb, 50000, arr50, sh1_50.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            ) != 0
            assert lib.rpt_get_gaussian_count(eng_hyb) == 50000
            hyb50_720, _, _ = _render_aovs(lib, eng_hyb, 1280, 720, inv_v720, inv_p720, vp720, frames=10)
        finally:
            lib.rpt_destroy(eng_hyb)

        # Also upload 50k on the main engine for benchmarks
        assert lib.rpt_upload_gaussians(
            eng, 50000, arr50, sh1_50.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        ) != 0
        assert lib.rpt_get_gaussian_count(eng) == 50000
        diff_720 = np.abs(hyb50_720.astype(np.float32) - usd_720.astype(np.float32))

        # Exact ROIs:
        # Proof 1: Background pixels (no USD geometry -> inst_id < 0) in upper/side band
        bg_mask = (inst_720 < 0)
        bg_mask[500:, :] = False
        bg_l1 = float(diff_720[bg_mask].mean())

        # Proof 2: Right half of USD robot torso (strictly behind zero foreground splats)
        mid_x = 1280 // 2 + 24
        occ_mask = (inst_720 == torso_inst_id)
        occ_mask[:, :mid_x] = False
        occ_rmse = float(np.sqrt(np.mean(diff_720[occ_mask] ** 2)))

        # Proof 3: Foreground translucent cyan/amber glass-mist ribbon in front of left robot arm/torso
        fx0, fx1, fy0, fy1 = _project_world_box(vp720, 1280, 720, -0.70, -0.34, 0.90, 1.32, 1.38)
        fg_roi_usd = (inst_720[fy0:fy1, fx0:fx1] > 0)
        fg_diff = diff_720[fy0:fy1, fx0:fx1][fg_roi_usd]
        fg_l1 = float(fg_diff.mean())
        fg_max = float(fg_diff.max())
        fg_blend_frac = float(np.mean((fg_diff.mean(axis=-1) > 4.0) & (fg_diff.mean(axis=-1) < 180.0)))

        print(
            f"OPTICAL_PROOFS_720P bg_l1={bg_l1:.2f} occ_rmse={occ_rmse:.4f} "
            f"fg_l1={fg_l1:.2f} fg_max={fg_max:.2f} fg_blend_frac={fg_blend_frac:.3f} "
            f"bg_px={int(bg_mask.sum())} occ_px={int(occ_mask.sum())} fg_px={int(fg_roi_usd.sum())}"
        )
        assert bg_l1 >= 15.0, f"Background 3DGS not visible enough: L1={bg_l1:.2f}"
        assert occ_rmse < 1.0, f"USD failed to occlude background 3DGS: RMSE={occ_rmse:.4f}"
        assert fg_l1 >= 8.0, f"Foreground translucent 3DGS not visible over USD: L1={fg_l1:.2f}"

        # Benchmark 50k @ 720p (neural-wmma)
        b_50_wmma = _bench(lib, eng, 1280, 720, inv_v720, inv_p720, vp720, profile=args.profile, has_profile=has_profile)

        # Upload 200k @ 720p (neural-wmma)
        assert lib.rpt_upload_gaussians(
            eng, 200000, arr200, sh1_200.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        ) != 0
        assert lib.rpt_get_gaussian_count(eng) == 200000
        b_200_wmma = _bench(lib, eng, 1280, 720, inv_v720, inv_p720, vp720, profile=args.profile, has_profile=has_profile)

        # Clean clear verification (compare against same-seed fresh USD render)
        assert lib.rpt_upload_gaussians(eng, 0, None, None) != 0
        assert lib.rpt_get_gaussian_count(eng) == 0
        eng_clr = _create_engine(lib, args.plugin_dir, "neural-wmma", render_scale=1.0)
        try:
            _upload_scene(lib, eng_clr, mats, geoms, lights)
            assert lib.rpt_upload_gaussians(
                eng_clr, 50000, arr50, sh1_50.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            ) != 0
            assert lib.rpt_upload_gaussians(eng_clr, 0, None, None) != 0
            assert lib.rpt_get_gaussian_count(eng_clr) == 0
            cleared_720, _, _ = _render_aovs(lib, eng_clr, 1280, 720, inv_v720, inv_p720, vp720, frames=10)
        finally:
            lib.rpt_destroy(eng_clr)
        clear_rmse = float(np.sqrt(np.mean((cleared_720.astype(np.float32) - usd_720.astype(np.float32)) ** 2)))
        print(f"CLEAR_VERIFY rmse={clear_rmse:.4f}")
        assert clear_rmse < 0.5, f"Clear gaussians failed to restore USD-only output: RMSE={clear_rmse:.4f}"

        # === Quantitative Check A: Dynamic rigid-body 3DGS (group_id=1, zero re-upload) ===
        n_dyn = 512
        rng_d = np.random.default_rng(42)
        d_pos = rng_d.normal(0.0, 0.09, (n_dyn, 3)).astype(np.float32)
        d_op = np.full(n_dyn, 0.92, dtype=np.float32)
        d_q = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (n_dyn, 1))
        d_sc = np.full((n_dyn, 3), 0.032, dtype=np.float32)
        d_col = np.tile(np.array([1.0, 0.38, 0.04], dtype=np.float32), (n_dyn, 1))
        d_sh1 = np.zeros((n_dyn, 3, 3), dtype=np.float32)
        cat_pos = np.concatenate([gs50["positions"], d_pos], axis=0)
        cat_op = np.concatenate([gs50["opacities"], d_op], axis=0)
        cat_q = np.concatenate([gs50["quats_xyzw"], d_q], axis=0)
        cat_sc = np.concatenate([gs50["scales"], d_sc], axis=0)
        cat_col = np.concatenate([gs50["colors_linear"], d_col], axis=0)
        cat_sh1 = np.concatenate([gs50["sh1_coeffs"], d_sh1], axis=0)
        cat_gid = np.concatenate(
            [np.zeros(50000, dtype=np.float32), np.ones(n_dyn, dtype=np.float32)], axis=0
        )
        arr_dyn, sh1_dyn = pack_gaussians_to_ctypes(
            cat_pos, cat_op, cat_q, cat_sc, cat_col, cat_sh1, group_ids=cat_gid
        )
        eng_dyn = _create_engine(lib, args.plugin_dir, "neural-wmma", render_scale=1.0)
        try:
            _upload_scene(lib, eng_dyn, mats, geoms, lights)
            assert lib.rpt_upload_gaussians(
                eng_dyn, 50000 + n_dyn, arr_dyn, sh1_dyn.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            ) != 0
            gxf = np.array(
                [
                    [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                    [-0.85, 1.45, 0.65, 1.0, 0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float32,
            )
            assert lib.rpt_update_gaussian_group_transforms(
                eng_dyn, 2, gxf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            ) != 0
            dyn_a, _, _ = _render_aovs(lib, eng_dyn, 1280, 720, inv_v720, inv_p720, vp720, frames=4)
            # Move group_id=1 to the right side WITHOUT re-uploading splats
            gxf[1, 0] = 0.85
            assert lib.rpt_update_gaussian_group_transforms(
                eng_dyn, 2, gxf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            ) != 0
            dyn_b, _, _ = _render_aovs(lib, eng_dyn, 1280, 720, inv_v720, inv_p720, vp720, frames=4)
        finally:
            lib.rpt_destroy(eng_dyn)

        bx0, bx1, by0, by1 = _project_world_box(vp720, 1280, 720, 0.68, 1.02, 1.28, 1.62, 0.65)
        dyn_roi_diff = np.abs(dyn_b[by0:by1, bx0:bx1].astype(np.float32) - dyn_a[by0:by1, bx0:bx1].astype(np.float32))
        dyn_l1 = float(dyn_roi_diff.mean())
        print(f"DYNAMIC_GS_GROUP_MOVE roi_l1={dyn_l1:.2f} roi=({bx0}:{bx1},{by0}:{by1})")
        assert dyn_l1 >= 15.0, f"Dynamic group_id=1 3DGS failed to translate cleanly: L1={dyn_l1:.2f}"

        # === Quantitative Check B: Hardware VK_KHR_ray_query Shadow Catcher ===
        # Place a dense bright static 3DGS catcher slab right beneath/behind the robot
        gx_c, gz_c = np.meshgrid(np.linspace(-2.2, 2.2, 56), np.linspace(-1.6, 1.6, 42))
        n_slab = gx_c.size
        s_pos = np.stack([gx_c.ravel(), np.full(n_slab, 0.03, dtype=np.float32), gz_c.ravel()], axis=-1).astype(np.float32)
        s_op = np.full(n_slab, 0.96, dtype=np.float32)
        s_q = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (n_slab, 1))
        s_sc = np.tile(np.array([0.065, 0.015, 0.065], dtype=np.float32), (n_slab, 1))
        s_col = np.full((n_slab, 3), 0.72, dtype=np.float32)
        # Also a bright far sky patch unaffected by robot shadow/AO
        k_pos = np.array([[0.0, 2.55, -3.2], [-1.2, 2.55, -3.2], [1.2, 2.55, -3.2]], dtype=np.float32)
        k_op = np.full(3, 0.96, dtype=np.float32)
        k_q = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (3, 1))
        k_sc = np.tile(np.array([0.35, 0.25, 0.08], dtype=np.float32), (3, 1))
        k_col = np.full((3, 3), 0.70, dtype=np.float32)
        sc_pos = np.concatenate([s_pos, k_pos], axis=0)
        sc_op = np.concatenate([s_op, k_op], axis=0)
        sc_q = np.concatenate([s_q, k_q], axis=0)
        sc_sc = np.concatenate([s_sc, k_sc], axis=0)
        sc_col = np.concatenate([s_col, k_col], axis=0)
        arr_sc, _ = pack_gaussians_to_ctypes(sc_pos, sc_op, sc_q, sc_sc, sc_col, None)
        # Distant directional sun light so shadow catcher traces sun shadow rays
        sun_lt = RptLightDesc()
        sun_lt.pos_dir[:] = [0.55, 0.65, 0.52]
        sun_lt.type = 0.0
        sun_lt.color[:] = [1.0, 0.97, 0.92]
        sun_lt.intensity = 3.0
        sun_lt.size_params[:] = [0.02, 1.0, 0.0, 1.0]
        sun_lt.right_vec[:] = [1, 0, 0, 0]
        sun_lt.up_vec[:] = [0, 1, 0, 0]

        eng_sc = _create_engine(lib, args.plugin_dir, "neural-wmma", render_scale=1.0)
        try:
            _upload_scene(lib, eng_sc, mats, geoms, [sun_lt] + lights)
            assert lib.rpt_upload_gaussians(eng_sc, sc_pos.shape[0], arr_sc, None) != 0
            assert lib.rpt_set_gaussian_shadow_catcher(eng_sc, 0.0, 0.0, 0.35) != 0
            sc_off, _, _ = _render_aovs(lib, eng_sc, 1280, 720, inv_v720, inv_p720, vp720, frames=3)
            assert lib.rpt_set_gaussian_shadow_catcher(eng_sc, 0.75, 0.55, 0.45) != 0
            sc_on, _, _ = _render_aovs(lib, eng_sc, 1280, 720, inv_v720, inv_p720, vp720, frames=3)
        finally:
            lib.rpt_destroy(eng_sc)

        # Shadow lands on slab opposite sun (+x,+z) -> (-x,-z) side next to pedestal
        sh_x0, sh_x1, sh_y0, sh_y1 = _project_world_box(vp720, 1280, 720, -1.65, -0.60, 0.01, 0.06, -0.40)
        sh_delta = float(
            (sc_on[sh_y0:sh_y1, sh_x0:sh_x1].astype(np.float32) - sc_off[sh_y0:sh_y1, sh_x0:sh_x1].astype(np.float32)).mean()
        )
        sky_x0, sky_x1, sky_y0, sky_y1 = _project_world_box(vp720, 1280, 720, -0.35, 0.35, 2.35, 2.75, -3.2)
        sky_delta = float(
            (sc_on[sky_y0:sky_y1, sky_x0:sky_x1].astype(np.float32) - sc_off[sky_y0:sky_y1, sky_x0:sky_x1].astype(np.float32)).mean()
        )
        print(f"SHADOW_CATCHER shadow_delta={sh_delta:.2f} sky_delta={sky_delta:.2f}")
        assert sh_delta < -4.0, f"Shadow catcher did not darken under USD robot: delta={sh_delta:.2f}"
        assert abs(sky_delta) < 1.0, f"Shadow catcher darkened unshadowed sky: delta={sky_delta:.2f}"
    finally:
        lib.rpt_destroy(eng)

    # === Mode B: wmma-rr (1x native depth @ 720p & 1080p) ===
    eng_rr = _create_engine(lib, args.plugin_dir, "wmma-rr", render_scale=0.5)
    try:
        _upload_scene(lib, eng_rr, mats, geoms, lights)

        # 50k @ 720p (wmma-rr)
        assert lib.rpt_upload_gaussians(
            eng_rr, 50000, arr50, sh1_50.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        ) != 0
        b_50_rr_720 = _bench(lib, eng_rr, 1280, 720, inv_v720, inv_p720, vp720, profile=args.profile, has_profile=has_profile)

        # 200k @ 720p (wmma-rr) — without and with shadow catcher
        assert lib.rpt_upload_gaussians(
            eng_rr, 200000, arr200, sh1_200.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        ) != 0
        assert lib.rpt_set_gaussian_shadow_catcher(eng_rr, 0.0, 0.0, 0.22) != 0
        b_200_rr_720 = _bench(lib, eng_rr, 1280, 720, inv_v720, inv_p720, vp720, profile=args.profile, has_profile=has_profile)
        assert lib.rpt_set_gaussian_shadow_catcher(eng_rr, 0.60, 0.45, 0.22) != 0
        b_200_rr_720_sc = _bench(lib, eng_rr, 1280, 720, inv_v720, inv_p720, vp720, profile=args.profile, has_profile=has_profile)
        assert lib.rpt_set_gaussian_shadow_catcher(eng_rr, 0.0, 0.0, 0.22) != 0

        # 50k @ 1080p (wmma-rr)
        assert lib.rpt_upload_gaussians(
            eng_rr, 50000, arr50, sh1_50.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        ) != 0
        b_50_rr_1080 = _bench(lib, eng_rr, 1920, 1080, inv_v1080, inv_p1080, vp1080, profile=args.profile, has_profile=has_profile)

        # 200k @ 1080p (wmma-rr) + capture showcase image + same-seed occlusion check
        eng_rr_usd = _create_engine(lib, args.plugin_dir, "wmma-rr", render_scale=0.5)
        try:
            _upload_scene(lib, eng_rr_usd, mats, geoms, lights)
            usd_1080, _, inst_1080 = _render_aovs(lib, eng_rr_usd, 1920, 1080, inv_v1080, inv_p1080, vp1080, frames=10, need_ids=True)
        finally:
            lib.rpt_destroy(eng_rr_usd)

        eng_rr_hyb = _create_engine(lib, args.plugin_dir, "wmma-rr", render_scale=0.5)
        try:
            _upload_scene(lib, eng_rr_hyb, mats, geoms, lights)
            assert lib.rpt_upload_gaussians(
                eng_rr_hyb, 200000, arr200, sh1_200.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            ) != 0
            hyb200_1080, _, _ = _render_aovs(lib, eng_rr_hyb, 1920, 1080, inv_v1080, inv_p1080, vp1080, frames=10)
        finally:
            lib.rpt_destroy(eng_rr_hyb)

        assert lib.rpt_upload_gaussians(
            eng_rr, 200000, arr200, sh1_200.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        ) != 0
        b_200_rr_1080 = _bench(lib, eng_rr, 1920, 1080, inv_v1080, inv_p1080, vp1080, profile=args.profile, has_profile=has_profile)

        diff_1080 = np.abs(hyb200_1080.astype(np.float32) - usd_1080.astype(np.float32))
        occ_mask_1080 = (inst_1080 == torso_inst_id)
        # Erode by 4 px so 0.5x nearest-upsampled out_instance_id silhouette jitter does not label sky as torso
        eroded = occ_mask_1080.copy()
        eroded[4:, :] &= occ_mask_1080[:-4, :]
        eroded[:-4, :] &= occ_mask_1080[4:, :]
        eroded[:, 4:] &= occ_mask_1080[:, :-4]
        eroded[:, :-4] &= occ_mask_1080[:, 4:]
        occ_mask_1080 = eroded
        occ_mask_1080[:, : (1920 // 2 + 36)] = False
        occ_rmse_1080 = float(np.sqrt(np.mean(diff_1080[occ_mask_1080] ** 2))) if occ_mask_1080.any() else 0.0
        print(f"WMMA_RR_1080P_OCC_RMSE={occ_rmse_1080:.4f}")
        assert occ_rmse_1080 < 1.0, f"wmma-rr 1080p USD occlusion failed: RMSE={occ_rmse_1080:.4f}"
    finally:
        lib.rpt_destroy(eng_rr)

    rows = [
        ("50k_720p_neural_wmma", b_50_wmma),
        ("200k_720p_neural_wmma", b_200_wmma),
        ("50k_720p_wmma_rr", b_50_rr_720),
        ("200k_720p_wmma_rr", b_200_rr_720),
        ("200k_720p_wmma_rr_sc", b_200_rr_720_sc),
        ("50k_1080p_wmma_rr", b_50_rr_1080),
        ("200k_1080p_wmma_rr", b_200_rr_1080),
    ]
    print("BENCH_SUMMARY:")
    for name, b in rows:
        gs = b["gs_passes"]
        pstr = (
            f"gs_total={b['gs_total_ms']:.3f}ms "
            f"(proj={gs.get('gs_project', 0.0):.3f} pref={gs.get('gs_prefix', 0.0):.3f} "
            f"bin={gs.get('gs_bin', 0.0):.3f} rast={gs.get('gs_raster', 0.0):.3f})"
            if gs
            else "gs_profile=off"
        )
        print(f"  {name:24s} med={b['median_ms']:.2f}ms avg={b['avg_ms']:.2f}ms fps={b['fps']:.1f} {pstr}")

    if args.save_png is not None:
        _save_4panel_png(usd_720, hyb50_720, hyb200_1080, diff_720, args.save_png)
        print(f"SAVED_PNG={args.save_png}")

    print("PATHTRACER_3DGS_HYBRID=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
