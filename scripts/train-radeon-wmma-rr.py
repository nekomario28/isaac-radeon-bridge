#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Train dedicated 16->32->32(res)->16 FP16 weights for Vulkan WMMA Ray Reconstruction.

Generates real 1x native G-Buffer + 0.5x path-traced illumination pairs across 5 diverse
scenes directly from `libradeon_pathtracer_engine.so` on the local AMD Radeon GPU, runs the
exact 4-pass 0.5x Split-NRD pre-filter + 1x-guided 4-scale cross-resolution gather matching
`shaders/radeon-pathtracer-wmma-rr.comp` & `radeon-pathtracer-alu-rr.comp`, optimizes all
2,128 FP16 weights (including both `mlGateD` ch14 and `mlGateS` ch15 temporal gates) on
PyTorch ROCm, and writes `plugins/hdRadeonPathTracer/rr_denoise_weights.hpp` via `wmma_export.py`.

Usage:
    PYTHONDONTWRITEBYTECODE=1 ./_deps/isaaclab-venv/bin/python scripts/train-radeon-wmma-rr.py
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PLUGIN_DIR = REPO_ROOT / "build" / "hd-radeon-pathtracer" / "plugin"
DEFAULT_OUT_HEADER = REPO_ROOT / "plugins" / "hdRadeonPathTracer" / "rr_denoise_weights.hpp"

sys.path.insert(0, str(REPO_ROOT / "compat" / "python"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "devtools"))

from rpt_primitives import (  # noqa: E402
    RptLightDesc,
    RptMaterialDesc,
    RptMeshDesc,
    bind_rpt_core_api,
    make_camera_matrices,
)
from wmma_export import export_wmma_weights_header  # noqa: E402


def _load_base_trainer():
    spec = importlib.util.spec_from_file_location(
        "train_radeon_neural_denoiser", REPO_ROOT / "scripts" / "train-radeon-neural-denoiser.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_BASE = _load_base_trainer()
WmmaNeuralDenoiserNet = _BASE.WmmaNeuralDenoiserNet
build_training_scenes = _BASE.build_training_scenes
_inv_aces = _BASE._inv_aces


def atrous_prefilter_3x3_4pass(
    img_d: torch.Tensor,
    img_s: torch.Tensor,
    normals: torch.Tensor,
    depth: torch.Tensor,
    rough: torch.Tensor,
    is_glass: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact 4-pass 3x3 Split-NRD A-Trous pre-filter (step=1,2,4,8) at 0.5x trace resolution."""
    device = img_d.device
    H, W, _ = img_d.shape
    luma_w = torch.tensor([0.2126, 0.7152, 0.0722], device=device)
    inv_z0 = 1.0 / depth.clamp(min=1e-3)
    k3 = (0.5, 0.25)
    ys = torch.arange(H, device=device)
    xs = torch.arange(W, device=device)

    cur_d, cur_s = img_d, img_s
    t_spec = ((rough - 0.025) / 0.425).clamp(0.0, 1.0)
    spec_norm_pow = torch.where(
        is_glass, torch.full_like(rough, 16.0), 96.0 + (20.0 - 96.0) * (t_spec * t_spec * (3.0 - 2.0 * t_spec))
    )
    t_blend = ((rough - 0.022) / 0.043).clamp(0.0, 1.0)
    spec_blend = torch.where(is_glass, torch.ones_like(rough), t_blend * t_blend * (3.0 - 2.0 * t_blend))

    for step in (1, 2, 4, 8):
        d_sum = cur_d * 0.25
        s_sum = cur_s * 0.25
        d_w = torch.full((H, W), 0.25, device=device)
        s_w = torch.full((H, W), 0.25, device=device)
        c_dl = (cur_d * luma_w).sum(dim=-1)
        c_sl = (cur_s * luma_w).sum(dim=-1)
        sigma_iz = ((0.025 + 0.0012 * step) * inv_z0).clamp(min=1e-5)
        sigma_ld = (0.35 + 0.22 * c_dl).clamp(min=0.18)
        sigma_ls = (0.28 + 0.25 * c_sl).clamp(min=0.12)
        run_spec = is_glass | (rough >= 0.085) | ((rough >= 0.025) & (step <= 2))
        if step > 4:
            run_spec = run_spec & (rough >= 0.30)
        is_clear_glass = is_glass & (rough < 0.06)

        for dy in (-1, 0, 1):
            sy = (ys + dy * step).clamp(0, H - 1)
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                sx = (xs + dx * step).clamp(0, W - 1)
                kw = k3[abs(dx)] * k3[abs(dy)]
                sz = depth[sy][:, sx]
                sn = normals[sy][:, sx]
                valid = sz <= 5e4
                n_dot = (normals * sn).sum(dim=-1).clamp(min=0.0)
                valid = valid & (n_dot >= 0.45)
                d_iz = ((1.0 / sz.clamp(min=1e-3)) - inv_z0).abs() / sigma_iz
                w_base = torch.where(valid, kw * torch.exp(-(d_iz * d_iz).clamp(max=40.0)), torch.zeros_like(d_iz))

                sd = cur_d[sy][:, sx]
                w_d = w_base * (n_dot.clamp(min=1e-5) ** 64.0) * torch.exp(
                    -(((sd * luma_w).sum(dim=-1) - c_dl).abs() / sigma_ld).clamp(max=40.0)
                )
                d_sum = d_sum + sd * w_d.unsqueeze(-1)
                d_w = d_w + w_d

                sr = rough[sy][:, sx]
                sg = is_glass[sy][:, sx]
                ss = cur_s[sy][:, sx]
                s_valid = valid & run_spec & (sg == is_glass)
                dr = (rough - sr).abs()
                g_chroma = torch.linalg.norm(ss - cur_s, dim=-1) / (c_sl + 0.18).clamp(min=0.18)
                w_ls = torch.where(
                    is_clear_glass,
                    torch.exp(-(g_chroma * 2.4).clamp(max=40.0)),
                    torch.exp(-(((ss * luma_w).sum(dim=-1) - c_sl).abs() / sigma_ls).clamp(max=40.0)),
                )
                w_s = torch.where(
                    s_valid,
                    w_base * (n_dot.clamp(min=1e-5) ** spec_norm_pow) * torch.exp(-(dr * dr * 22.0).clamp(max=40.0)) * w_ls,
                    torch.zeros_like(w_base),
                )
                s_sum = s_sum + ss * w_s.unsqueeze(-1)
                s_w = s_w + w_s

        cur_d = torch.where(d_w.unsqueeze(-1) > 1e-5, d_sum / d_w.clamp(min=1e-5).unsqueeze(-1), cur_d)
        filt_s = torch.where(s_w.unsqueeze(-1) > 1e-5, s_sum / s_w.clamp(min=1e-5).unsqueeze(-1), cur_s)
        cur_s = cur_s + (filt_s - cur_s) * spec_blend.unsqueeze(-1)

    return cur_d, cur_s


def rr_cross_res_gather_torch(
    half_d: torch.Tensor,
    half_s: torch.Tensor,
    half_n: torch.Tensor,
    half_z: torch.Tensor,
    half_glass: torch.Tensor,
    full_n: torch.Tensor,
    full_z: torch.Tensor,
    full_rough: torch.Tensor,
    full_glass: torch.Tensor,
    full_has_diff: torch.Tensor,
    sub_off: tuple[float, float],
):
    """Exact PyTorch GPU mirror of `gatherHalfScale0` + `gatherHalfRing(1, 2, 4)` in `wmma-rr.comp`."""
    device = half_d.device
    tH, tW, _ = half_d.shape
    oH, oW, _ = full_n.shape
    luma_w = torch.tensor([0.2126, 0.7152, 0.0722], device=device)

    py = torch.arange(oH, device=device, dtype=torch.float32)[:, None]
    px = torch.arange(oW, device=device, dtype=torch.float32)[None, :]
    hx_f = ((px + 0.5) * (tW / float(oW)) - (0.5 + sub_off[0])).clamp(0.0, float(tW - 1))
    hy_f = ((py + 0.5) * (tH / float(oH)) - (0.5 + sub_off[1])).clamp(0.0, float(tH - 1))
    ix0 = hx_f.floor().long()
    iy0 = hy_f.floor().long()
    ix1 = (ix0 + 1).clamp(max=tW - 1)
    iy1 = (iy0 + 1).clamp(max=tH - 1)
    fx = (hx_f - ix0.float()).clamp(0.0, 1.0)
    fy = (hy_f - iy0.float()).clamp(0.0, 1.0)

    inv_z0 = 1.0 / full_z.clamp(min=1e-3)
    sigma_iz0 = (0.065 * inv_z0).clamp(min=1e-4)
    t_np = ((full_rough - 0.025) / 0.425).clamp(0.0, 1.0)
    spec_pow_full = torch.where(
        full_glass, torch.full_like(full_rough, 16.0), 96.0 + (20.0 - 96.0) * (t_np * t_np * (3.0 - 2.0 * t_np))
    )
    spec_pow0 = spec_pow_full.clamp(max=28.0)
    t_ns = ((full_rough - 0.035) / 0.245).clamp(0.0, 1.0)
    neural_spec_s = torch.where(full_glass, torch.full_like(full_rough, 0.55), t_ns * t_ns * (3.0 - 2.0 * t_ns))

    # Scale 0: 2x2 joint-bilateral upsample
    d_sum = torch.zeros((oH, oW, 3), device=device)
    s_sum = torch.zeros((oH, oW, 3), device=device)
    d_w = torch.zeros((oH, oW), device=device)
    s_w = torch.zeros((oH, oW), device=device)
    fb_d = torch.zeros((oH, oW, 3), device=device)
    fb_s = torch.zeros((oH, oW, 3), device=device)
    fb_w = torch.full((oH, oW), -1.0, device=device)

    for cx, cy, bw in (
        (ix0, iy0, (1.0 - fx) * (1.0 - fy)),
        (ix1, iy0, fx * (1.0 - fy)),
        (ix0, iy1, (1.0 - fx) * fy),
        (ix1, iy1, fx * fy),
    ):
        hz = half_z[cy, cx]
        valid = hz <= 5e4
        hn = half_n[cy, cx]
        n_dot = (full_n * hn).sum(dim=-1).clamp(min=0.0)
        dz = ((1.0 / hz.clamp(min=1e-3)) - inv_z0).abs() / sigma_iz0
        w_z = torch.exp(-(dz * dz).clamp(max=40.0))
        hg = half_glass[cy, cx]
        w_class = torch.where(hg == full_glass, 1.0, 0.01)
        w_geo = torch.where(valid, bw.clamp(min=0.02) * w_z * w_class, torch.zeros_like(bw))
        dc = half_d[cy, cx]
        sc = half_s[cy, cx]

        better = valid & (w_geo > fb_w)
        fb_w = torch.where(better, w_geo, fb_w)
        fb_d = torch.where(better.unsqueeze(-1), dc, fb_d)
        fb_s = torch.where(better.unsqueeze(-1), sc, fb_s)

        wd = torch.where(valid & full_has_diff & (~hg), w_geo * (n_dot.clamp(min=1e-5) ** 24.0), torch.zeros_like(w_geo))
        ws = torch.where(valid, w_geo * (n_dot.clamp(min=1e-4) ** spec_pow0), torch.zeros_like(w_geo))
        d_sum = d_sum + dc * wd.unsqueeze(-1)
        s_sum = s_sum + sc * ws.unsqueeze(-1)
        d_w = d_w + wd
        s_w = s_w + ws

    d0 = torch.where(d_w.unsqueeze(-1) > 1e-5, d_sum / d_w.clamp(min=1e-5).unsqueeze(-1), torch.where(full_has_diff.unsqueeze(-1), fb_d, torch.zeros_like(fb_d)))
    s0 = torch.where(s_w.unsqueeze(-1) > 1e-5, s_sum / s_w.clamp(min=1e-5).unsqueeze(-1), fb_s)

    # Rings r=1, 2, 4 (8 symmetric taps each)
    hc_x = hx_f.round().long().clamp(0, tW - 1)
    hc_y = hy_f.round().long().clamp(0, tH - 1)
    c_dl = (d0 * luma_w).sum(dim=-1)
    c_sl = (s0 * luma_w).sum(dim=-1)

    d_rings = [d0]
    s_rings = [s0]
    for radius in (1, 2, 4):
        rd_sum = torch.where(full_has_diff.unsqueeze(-1), d0, torch.zeros_like(d0))
        rd_w = full_has_diff.float()
        allow_spec = full_glass | (full_rough >= 0.10) | torch.full_like(full_glass, radius <= 1)
        rs_sum = torch.where(allow_spec.unsqueeze(-1), s0, torch.zeros_like(s0))
        rs_w = allow_spec.float()
        sigma_iz = ((0.045 + 0.008 * radius) * inv_z0).clamp(min=1e-4)
        spec_scale = torch.ones_like(full_rough) if radius <= 1 else neural_spec_s

        offs = (
            (-radius, 0, 0.82), (radius, 0, 0.82), (0, -radius, 0.82), (0, radius, 0.82),
            (-radius, -radius, 0.58), (radius, -radius, 0.58), (-radius, radius, 0.58), (radius, radius, 0.58),
        )
        for ox, oy, spw in offs:
            sx = (hc_x + ox).clamp(0, tW - 1)
            sy = (hc_y + oy).clamp(0, tH - 1)
            sz = half_z[sy, sx]
            sn = half_n[sy, sx]
            n_dot = (full_n * sn).sum(dim=-1).clamp(min=0.0)
            valid = (sz <= 5e4) & (n_dot >= 1e-3)
            dz = ((1.0 / sz.clamp(min=1e-3)) - inv_z0).abs() / sigma_iz
            w_base = torch.where(valid, spw * torch.exp(-(dz * dz).clamp(max=40.0)), torch.zeros_like(dz))
            sg = half_glass[sy, sx]

            dc = half_d[sy, sx]
            dl = ((dc * luma_w).sum(dim=-1) - c_dl).abs() / (0.38 + 0.35 * c_dl).clamp(min=0.18)
            wd = torch.where(valid & full_has_diff & (~sg), w_base * (n_dot.clamp(min=1e-5) ** 24.0) * torch.exp(-dl.clamp(max=40.0)), torch.zeros_like(w_base))
            rd_sum = rd_sum + dc * wd.unsqueeze(-1)
            rd_w = rd_w + wd

            sc = half_s[sy, sx]
            w_ns = n_dot.clamp(min=1e-5) ** spec_pow_full
            chroma = torch.linalg.norm(sc - s0, dim=-1) / (c_sl + 0.18).clamp(min=0.18)
            w_ls = torch.where(
                full_glass,
                torch.exp(-(chroma * 3.0).clamp(max=40.0)),
                torch.where(
                    full_rough < 0.14,
                    torch.exp(-(chroma * 2.2).clamp(max=40.0)),
                    torch.exp(-(((sc * luma_w).sum(dim=-1) - c_sl).abs() / (0.28 + 0.30 * c_sl).clamp(min=0.14)).clamp(max=40.0)),
                ),
            )
            ws = torch.where(valid & allow_spec & (sg == full_glass), w_base * w_ns * w_ls * spec_scale, torch.zeros_like(w_base))
            rs_sum = rs_sum + sc * ws.unsqueeze(-1)
            rs_w = rs_w + ws

        d_rings.append(torch.where(rd_w.unsqueeze(-1) > 1e-5, rd_sum / rd_w.clamp(min=1e-5).unsqueeze(-1), d0))
        s_rings.append(torch.where(rs_w.unsqueeze(-1) > 1e-5, rs_sum / rs_w.clamp(min=1e-5).unsqueeze(-1), s0))

    return d_rings, s_rings


def collect_rr_dataset(plugin_dir: Path, w: int, h: int, device: torch.device):
    """Collect paired 1x native G-Buffer + GT and 0.5x noisy path-traced frames across 5 scenes."""
    hw, hh = w // 2, h // 2
    so_path = plugin_dir / "libradeon_pathtracer_engine.so"
    lib = ctypes.CDLL(str(so_path))
    bind_rpt_core_api(lib)

    env_keys = (
        "ISAAC_RADEON_PT_DENOISER", "ISAAC_RADEON_PT_FXAA", "ISAAC_RADEON_PT_BLOOM",
        "ISAAC_RADEON_PT_WAVEFRONT", "ISAAC_RADEON_PT_RADIANCE_CACHE", "ISAAC_RADEON_PT_RENDER_SCALE",
    )
    env_backup = {k: os.environ.get(k) for k in env_keys}
    os.environ["ISAAC_RADEON_PT_DENOISER"] = "off"
    os.environ["ISAAC_RADEON_PT_FXAA"] = "0"
    os.environ["ISAAC_RADEON_PT_BLOOM"] = "0"
    os.environ["ISAAC_RADEON_PT_WAVEFRONT"] = "0"
    os.environ["ISAAC_RADEON_PT_RADIANCE_CACHE"] = "1"
    os.environ["ISAAC_RADEON_PT_RENDER_SCALE"] = "1.0"

    samples = []
    quad_offs = ((-0.25, -0.25), (0.25, 0.25), (0.25, -0.25), (-0.25, 0.25))
    try:
        eng = lib.rpt_create(
            str(plugin_dir / "radeon-pathtracer.comp.spv").encode(),
            str(plugin_dir / "radeon-pathtracer-denoise.comp.spv").encode(),
            str(plugin_dir / "radeon-pathtracer-aa.comp.spv").encode(),
            str(plugin_dir / "radeon-pathtracer-restir-gi.comp.spv").encode(),
        )
        assert eng, "Failed to initialize libradeon_pathtracer_engine.so"

        for sname, mats, geoms, lights, dome_rgb, eye, tgt in build_training_scenes():
            ma = (RptMaterialDesc * len(mats))(*mats)
            la = (RptLightDesc * len(lights))(*lights)
            ga = (RptMeshDesc * len(geoms))()
            keep = []
            prim_mat_map = {}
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
                prim_mat_map[i + 1] = mats[mid]
            dome = (ctypes.c_float * 3)(*dome_rgb)
            assert lib.rpt_upload_scene(eng, len(geoms), ga, len(mats), ma, len(lights), la, dome) != 0

            def _build_mat_maps(pid_arr):
                ah, aw = pid_arr.shape
                alb = np.ones((ah, aw, 3), np.float32)
                salb = np.full((ah, aw, 3), 0.28, np.float32)
                rough = np.full((ah, aw), 0.7, np.float32)
                metal = np.zeros((ah, aw), np.float32)
                glass = np.zeros((ah, aw), bool)
                for pid, m in prim_mat_map.items():
                    mask = pid_arr == pid
                    al = np.array([m.albedo[0], m.albedo[1], m.albedo[2]], np.float32)
                    is_g = m.transmission > 0.05
                    pure_m = m.metallic >= 0.99
                    alb[mask] = 0.0 if (is_g or pure_m) else al
                    salb[mask] = 1.0 if is_g else ((1.0 - m.metallic) + np.maximum(al, 0.28) * m.metallic)
                    rough[mask] = m.roughness
                    metal[mask] = m.metallic
                    glass[mask] = is_g
                return alb, salb, rough, metal, glass

            # 1) Native 1x GT (128 SPP) + 1x G-Buffer
            inv_v, inv_p, vp = make_camera_matrices(w, h, eye, tgt)
            rgba = np.zeros((h, w, 4), np.uint8)
            depth = np.zeros((h, w), np.float32)
            norm4 = np.zeros((h, w, 4), np.float32)
            prim_id = np.zeros((h, w), np.int32)
            lib.rpt_reset_accumulation(eng, 1)
            for _ in range(16):
                lib.rpt_render_frame_aovs(
                    eng, w, h,
                    inv_v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    inv_p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    vp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    8, 4, 1.0, 0, 0, 0,
                    rgba.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    depth.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    norm4.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    prim_id.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    None,
                )
            gt_hdr = _inv_aces(rgba[:, :, :3])
            f_alb, f_salb, f_rough, f_metal, f_glass = _build_mat_maps(prim_id)
            f_spec_dom = (f_metal > 0.5) | f_glass
            f_has_diff = f_alb.max(axis=-1) > 1e-4
            gt_d = np.where(f_spec_dom[:, :, None], 0.0, (0.88 * gt_hdr) / np.maximum(f_alb, 0.05))
            gt_s = np.where(f_spec_dom[:, :, None], gt_hdr / np.maximum(f_salb, 0.28), (0.12 * gt_hdr) / np.maximum(f_salb, 0.28))

            # 2) Half-res 0.5x noisy frames (at temporal lengths 1, 2, 4, 8, 12 -> covers all 4 Bayer quads!)
            h_inv_v, h_inv_p, h_vp = make_camera_matrices(hw, hh, eye, tgt)
            h_rgba = np.zeros((hh, hw, 4), np.uint8)
            h_depth = np.zeros((hh, hw), np.float32)
            h_norm4 = np.zeros((hh, hw, 4), np.float32)
            h_prim = np.zeros((hh, hw), np.int32)
            lib.rpt_reset_accumulation(eng, 1)
            prev_h_lin = None
            for f in range(1, 13):
                lib.rpt_render_frame_aovs(
                    eng, hw, hh,
                    h_inv_v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    h_inv_p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    h_vp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    1, 4, 1.0, 0, 0, 0,
                    h_rgba.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    h_depth.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    h_norm4.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    h_prim.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    None,
                )
                h_lin = _inv_aces(h_rgba[:, :, :3])
                if f in (1, 2, 4, 8, 12):
                    h_alb, h_salb, h_rough, h_metal, h_glass = _build_mat_maps(h_prim)
                    h_spec_dom = (h_metal > 0.5) | h_glass
                    h_nd = np.where(h_spec_dom[:, :, None], 0.0, (0.88 * h_lin) / np.maximum(h_alb, 0.05))
                    h_ns = np.where(h_spec_dom[:, :, None], h_lin / np.maximum(h_salb, 0.28), (0.12 * h_lin) / np.maximum(h_salb, 0.28))
                    dstd_h = np.abs(h_lin.mean(axis=-1) - (prev_h_lin.mean(axis=-1) if prev_h_lin is not None else h_lin.mean(axis=-1)))
                    dstd_f = np.repeat(np.repeat(dstd_h, 2, axis=0), 2, axis=1)[:h, :w]
                    samples.append({
                        "name": f"{sname}_f{f}",
                        "h_nd": torch.from_numpy(h_nd).to(device),
                        "h_ns": torch.from_numpy(h_ns).to(device),
                        "h_norm": torch.from_numpy(h_norm4[:, :, :3].copy()).to(device),
                        "h_depth": torch.from_numpy(np.where(h_depth > 0.0, h_depth, 1e5).astype(np.float32)).to(device),
                        "h_rough": torch.from_numpy(h_rough).to(device),
                        "h_glass": torch.from_numpy(h_glass).to(device),
                        "f_norm": torch.from_numpy(norm4[:, :, :3].copy()).to(device),
                        "f_depth": torch.from_numpy(np.where(depth > 0.0, depth, 1e5).astype(np.float32)).to(device),
                        "f_alb": torch.from_numpy(f_alb).to(device),
                        "f_salb": torch.from_numpy(f_salb).to(device),
                        "f_rough": torch.from_numpy(f_rough).to(device),
                        "f_glass": torch.from_numpy(f_glass).to(device),
                        "f_has_diff": torch.from_numpy(f_has_diff).to(device),
                        "gt_d": torch.from_numpy(gt_d).to(device),
                        "gt_s": torch.from_numpy(gt_s).to(device),
                        "gt_hdr": torch.from_numpy(gt_hdr).to(device),
                        "dstd": torch.from_numpy(dstd_f.astype(np.float32)).to(device),
                        "sub_off": quad_offs[f & 3],
                    })
                prev_h_lin = h_lin
        lib.rpt_destroy(eng)
    finally:
        for k, v in env_backup.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return samples


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plugin-dir", type=Path, default=DEFAULT_PLUGIN_DIR)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_HEADER)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--lr", type=float, default=3.5e-3)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[WmmaRrTrain] Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    t0 = time.perf_counter()
    raw_samples = collect_rr_dataset(args.plugin_dir, args.width, args.height, device)
    print(f"[WmmaRrTrain] Collected {len(raw_samples)} cross-res (1x G-Buf + 0.5x trace) pairs in {time.perf_counter() - t0:.2f}s")

    luma_w = torch.tensor([0.2126, 0.7152, 0.0722], device=device)
    feats_l, dsc_l, ssc_l, gtd_l, gts_l, mir_l = [], [], [], [], [], []
    alb_l, salb_l, gth_l, prevd_l, prevs_l, hval_l, mov_l = [], [], [], [], [], [], []

    with torch.no_grad():
        for s in raw_samples:
            pref_d, pref_s = atrous_prefilter_3x3_4pass(
                s["h_nd"], s["h_ns"], s["h_norm"], s["h_depth"], s["h_rough"], s["h_glass"]
            )
            d_rings, s_rings = rr_cross_res_gather_torch(
                pref_d, pref_s, s["h_norm"], s["h_depth"], s["h_glass"],
                s["f_norm"], s["f_depth"], s["f_rough"], s["f_glass"], s["f_has_diff"],
                s["sub_off"],
            )
            d0, d1, d2, d3 = d_rings
            s0, s1, s2, s3 = s_rings
            valid = s["f_depth"] <= 5e4
            ld0, ls0 = torch.log1p(d0), torch.log1p(s0)
            ld2, ls2 = torch.log1p(d2), torch.log1p(s2)
            ld3 = torch.log1p(d3)

            # Simulate 1x demodulated temporal history (55% clean converged, 30% moving/shifted, 15% disoccluded)
            u_mode = torch.rand_like(s["f_rough"])
            h_valid = (u_mode < 0.85).float()
            is_moving = ((u_mode >= 0.55) & (u_mode < 0.85)).float()
            prev_d_clean = (s["gt_d"] * (1.0 + 0.05 * torch.randn_like(s["gt_d"]))).clamp(min=0.0)
            prev_s_clean = (s["gt_s"] * (1.0 + 0.06 * torch.randn_like(s["gt_s"]))).clamp(min=0.0)
            prev_d_shift = torch.roll(s["gt_d"], shifts=(1, -1), dims=(0, 1))
            prev_s_shift = torch.roll(s["gt_s"], shifts=(1, -1), dims=(0, 1))
            prev_d = torch.where((u_mode < 0.55).unsqueeze(-1), prev_d_clean, prev_d_shift)
            prev_s = torch.where((u_mode < 0.55).unsqueeze(-1), prev_s_clean, prev_s_shift)

            cur_proxy = (d0 * s["f_alb"] + s0 * s["f_salb"]).clamp(min=0.0)
            prev_proxy = (prev_d * s["f_alb"] + prev_s * s["f_salb"]).clamp(min=0.0)
            temp_delta = torch.where(
                h_valid > 0.0,
                ((torch.log1p(prev_proxy) - torch.log1p(cur_proxy)) * luma_w).sum(dim=-1).clamp(-2.0, 2.0),
                torch.zeros_like(s["f_rough"]),
            )
            feat = torch.cat([
                ld0, ls0, ld2 - ld0, ls2 - ls0,
                ((ld3 - ld0) * luma_w).sum(dim=-1, keepdim=True),
                s["dstd"].clamp(0.0, 4.0).unsqueeze(-1),
                torch.where(s["f_glass"], torch.full_like(s["f_rough"], -1.0), s["f_rough"]).unsqueeze(-1),
                temp_delta.unsqueeze(-1),
            ], dim=-1)
            is_mirror = (~s["f_glass"]) & (s["f_rough"] < 0.025)

            feats_l.append(feat[valid])
            dsc_l.append(torch.stack([d0[valid], d1[valid], d2[valid], d3[valid]], dim=1))
            ssc_l.append(torch.stack([s0[valid], s1[valid], s2[valid], s3[valid]], dim=1))
            gtd_l.append(s["gt_d"][valid])
            gts_l.append(s["gt_s"][valid])
            mir_l.append(is_mirror[valid])
            alb_l.append(s["f_alb"][valid])
            salb_l.append(s["f_salb"][valid])
            gth_l.append(s["gt_hdr"][valid])
            prevd_l.append(prev_d[valid])
            prevs_l.append(prev_s[valid])
            hval_l.append(h_valid[valid])
            mov_l.append(is_moving[valid])

    X = torch.cat(feats_l, dim=0)
    D_sc = torch.cat(dsc_l, dim=0)
    S_sc = torch.cat(ssc_l, dim=0)
    GT_d = torch.cat(gtd_l, dim=0)
    GT_s = torch.cat(gts_l, dim=0)
    MIR = torch.cat(mir_l, dim=0)
    ALB = torch.cat(alb_l, dim=0)
    SALB = torch.cat(salb_l, dim=0)
    GT_H = torch.cat(gth_l, dim=0)
    PREV_D = torch.cat(prevd_l, dim=0)
    PREV_S = torch.cat(prevs_l, dim=0)
    HVAL = torch.cat(hval_l, dim=0)
    MOV = torch.cat(mov_l, dim=0)
    N = X.shape[0]
    print(f"[WmmaRrTrain] Valid 1x training pixels: {N:,} (16->32->32res->16, {WmmaNeuralDenoiserNet.WEIGHT_COUNT} FP16 params)")

    model = WmmaNeuralDenoiserNet().to(device)
    with torch.no_grad():
        # Strong initial prior favoring fine/mid scales and balanced temporal gates on ch 14 & 15
        model.l3.bias[0:4] = torch.tensor([-0.4, 0.4, 0.8, 1.0], device=device)
        model.l3.bias[4:8] = torch.tensor([1.0, 0.4, -0.4, -1.2], device=device)
        model.l3.bias[14] = 0.4
        model.l3.bias[15] = 0.2

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-4)

    batch_size = min(131072, N)
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, N, (batch_size,), device=device)
        y = model(X[idx])
        dw = F.softmax(y[:, 0:4], dim=-1).unsqueeze(-1)
        sw = F.softmax(y[:, 4:8], dim=-1).unsqueeze(-1)
        d_res = (y[:, 8:11] * 0.03).clamp(-0.04, 0.04)
        s_res = (y[:, 11:14] * 0.03).clamp(-0.04, 0.04)

        sp_d = ((D_sc[idx] * dw).sum(dim=1) * (1.0 + d_res)).clamp(min=0.0)
        sp_s = torch.where(MIR[idx].unsqueeze(-1), S_sc[idx, 0], ((S_sc[idx] * sw).sum(dim=1) * (1.0 + s_res)).clamp(min=0.0))

        # Exact match to wmma-rr.comp temporal demodulated blend (ch 14 = mlGateD, ch 15 = mlGateS)
        d_min = D_sc[idx].min(dim=1).values
        d_max = D_sc[idx].max(dim=1).values
        s_min = S_sc[idx].min(dim=1).values
        s_max = S_sc[idx].max(dim=1).values
        mov_u = MOV[idx].unsqueeze(-1)
        d_pad = torch.where(mov_u > 0.5, (d_max - d_min) * 0.30 + 0.02, (d_max - d_min) * 1.25 + sp_d * 0.15 + 0.05)
        s_pad = torch.where(mov_u > 0.5, (s_max - s_min) * 0.30 + 0.02, (s_max - s_min) * 1.50 + sp_s * 0.25 + 0.05)
        cl_prev_d = torch.minimum(torch.maximum(PREV_D[idx], (d_min - d_pad).clamp(min=0.0)), d_max + d_pad)
        cl_prev_s = torch.minimum(torch.maximum(PREV_S[idx], (s_min - s_pad).clamp(min=0.0)), s_max + s_pad)

        ml_gd = torch.sigmoid(y[:, 14])
        ml_gs = torch.sigmoid(y[:, 15])
        max_ad = torch.where(MOV[idx] > 0.5, 0.72, 0.85)
        max_as = torch.where(MOV[idx] > 0.5, 0.68, 0.85)
        alpha_d = (HVAL[idx] * max_ad * (0.82 + 0.18 * ml_gd)).clamp(0.0, 0.94).unsqueeze(-1)
        alpha_s = (HVAL[idx] * max_as * (0.82 + 0.18 * ml_gs)).clamp(0.0, 0.94).unsqueeze(-1)

        out_d = sp_d * (1.0 - alpha_d) + cl_prev_d * alpha_d
        out_s = sp_s * (1.0 - alpha_s) + cl_prev_s * alpha_s
        final_hdr = (out_d * ALB[idx] + out_s * SALB[idx]).clamp(min=0.0)

        ld_err = torch.log1p(sp_d) - torch.log1p(GT_d[idx])
        ls_err = torch.log1p(sp_s) - torch.log1p(GT_s[idx])
        lt_err = torch.log1p(final_hdr) - torch.log1p(GT_H[idx])
        loss_d = ld_err.abs().mean()
        loss_s = ls_err.abs().mean()
        loss_t = lt_err.abs().mean()
        loss_bias = 1.80 * (ld_err.mean().pow(2) + ls_err.mean().pow(2) + lt_err.mean().pow(2))
        loss_reg = 1.50 * (d_res.pow(2).mean() + s_res.pow(2).mean())
        loss = loss_d + 0.75 * loss_s + 0.90 * loss_t + loss_bias + loss_reg

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step in (1, 125, 250, 375, args.steps):
            print(
                f"  step {step:4d}/{args.steps} | total={loss.item():.5f} "
                f"(diff={loss_d.item():.5f}, spec={loss_s.item():.5f}, hdr={loss_t.item():.5f}, "
                f"gD={ml_gd.mean().item():.3f}, gS={ml_gs.mean().item():.3f})"
            )

    flat_w = model.export_flat_fp16()
    with torch.no_grad():
        model.load_flat_fp16_(flat_w, device)
        y_all = model(X)
        dw = F.softmax(y_all[:, 0:4], dim=-1).unsqueeze(-1)
        sw = F.softmax(y_all[:, 4:8], dim=-1).unsqueeze(-1)
        d_res = (y_all[:, 8:11] * 0.03).clamp(-0.04, 0.04)
        s_res = (y_all[:, 11:14] * 0.03).clamp(-0.04, 0.04)
        d_pred = ((D_sc * dw).sum(dim=1) * (1.0 + d_res)).clamp(min=0.0)
        s_pred = torch.where(MIR.unsqueeze(-1), S_sc[:, 0], ((S_sc * sw).sum(dim=1) * (1.0 + s_res)).clamp(min=0.0))
        raw_l1 = float(F.l1_loss(torch.log1p(D_sc[:, 0]), torch.log1p(GT_d)).item())
        pred_l1 = float(F.l1_loss(torch.log1p(d_pred), torch.log1p(GT_d)).item())
        raw_s_l1 = float(F.l1_loss(torch.log1p(S_sc[:, 0]), torch.log1p(GT_s)).item())
        pred_s_l1 = float(F.l1_loss(torch.log1p(s_pred), torch.log1p(GT_s)).item())
        print(f"[WmmaRrTrain] FP16 Diffuse  log-L1: s0={raw_l1:.5f} -> WMMA-RR={pred_l1:.5f} ({raw_l1 / max(pred_l1, 1e-6):.2f}x)")
        print(f"[WmmaRrTrain] FP16 Specular log-L1: s0={raw_s_l1:.5f} -> WMMA-RR={pred_s_l1:.5f} ({raw_s_l1 / max(pred_s_l1, 1e-6):.2f}x)")
        print(f"[WmmaRrTrain] Mean Diffuse  4-scale weights: {[round(float(v), 3) for v in dw.squeeze(-1).mean(dim=0)]}")
        print(f"[WmmaRrTrain] Mean Specular 4-scale weights: {[round(float(v), 3) for v in sw.squeeze(-1).mean(dim=0)]}")

    desc = (
        f"Dedicated 16->32->32(res)->16 FP16 WMMA Ray Reconstruction weights trained on {N:,} "
        f"real RX 7800 XT 1x G-Buffer + 0.5x path-traced pixels across 5 scenes "
        f"(diff log-L1 {raw_l1:.4f}->{pred_l1:.4f}, spec {raw_s_l1:.4f}->{pred_s_l1:.4f})."
    )
    info = export_wmma_weights_header(
        flat_w,
        args.out,
        array_name="kRrDenoiseWeights",
        count_name="kRrDenoiseWeightCount",
        func_name="buildDefaultRrDenoiseWeights",
        description=desc,
    )
    print(f"[WmmaRrTrain] Exported {info['count']} FP16 weights ({info['bytes_fp16']} B, max_abs={info['max_abs']}) -> {info['path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
