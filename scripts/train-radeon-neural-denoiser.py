#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Train compact 3-layer 16->32->32(res)->16 FP16 weights for the Vulkan WMMA Neural Denoiser v2.

Generates real noisy (1-SPP, multi-frame temporal) vs converged (128-SPP) ground-truth
path-traced datasets directly from `libradeon_pathtracer_engine.so` on the local AMD
Radeon GPU across 5 diverse scenes (Cornell, Industrial, Small-Aperture GI, Warehouse Aisle,
and Robotics Tabletop), runs the exact 4-scale bilateral pyramid feature extractor matching
`shaders/radeon-pathtracer-neural-wmma.comp` and `shaders/radeon-pathtracer-neural-alu.comp`
in PyTorch ROCm, trains the 2,128-parameter FP16 residual cooperative-matrix MLP (including
learned motion-reprojected temporal stabilization channel 14), and exports quantized FP16
weights to `plugins/hdRadeonPathTracer/neural_denoise_weights.hpp`.

Usage:
    PYTHONDONTWRITEBYTECODE=1 ./_deps/isaaclab-venv/bin/python scripts/train-radeon-neural-denoiser.py
"""

from __future__ import annotations

import argparse
import ctypes
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PLUGIN_DIR = REPO_ROOT / "build" / "hd-radeon-pathtracer" / "plugin"
DEFAULT_OUT_HEADER = REPO_ROOT / "plugins" / "hdRadeonPathTracer" / "neural_denoise_weights.hpp"

sys.path.insert(0, str(REPO_ROOT / "compat" / "python"))

from rpt_primitives import (  # noqa: E402  (canonical C ABI structs + mesh/camera helpers)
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


def _inv_aces(srgb_u8: np.ndarray) -> np.ndarray:
    """Invert ACES filmic approximation monotonically for linear HDR reconstruction."""
    y = np.clip(srgb_u8.astype(np.float32) / 255.0, 0.0, 0.992)
    # Solve (a x^2 + b x) / (c x^2 + d x + e) = y  => (a - c y) x^2 + (b - d y) x - e y = 0
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    A = np.maximum(a - c * y, 1e-4)
    B = b - d * y
    C = -e * y
    disc = np.maximum(B * B - 4.0 * A * C, 0.0)
    return np.clip((-B + np.sqrt(disc)) / (2.0 * A), 0.0, 32.0)


def build_training_scenes():
    """Return 4 diverse scenes covering diffuse GI, glossy metals, glass, hard shadows, and color bleed."""
    scenes = []

    # Scene 0: Classic Cornell Box + Gold, Chrome, Glass spheres + Glossy floor
    mats0 = [
        make_material((0.75, 0.75, 0.75), 0.85),
        make_material((0.78, 0.12, 0.10), 0.82),
        make_material((0.12, 0.72, 0.18), 0.82),
        make_material((0.88, 0.70, 0.28), 0.16, 1.0),
        make_material((0.92, 0.94, 0.96), 0.08, 1.0),
        make_material((0.95, 0.98, 1.00), 0.03, 0.0, 1.0, 1.5),
        make_material((0.25, 0.30, 0.38), 0.22, 0.25, coat=0.6),
    ]
    geoms0 = [
        (make_quad([-3, 0, -3], [3, 0, -3], [3, 0, 3], [-3, 0, 3], [0, 1, 0]), 6),
        (make_quad([-3, 4, -3], [-3, 4, 3], [3, 4, 3], [3, 4, -3], [0, -1, 0]), 0),
        (make_quad([-3, 0, -3], [-3, 4, -3], [3, 4, -3], [3, 0, -3], [0, 0, 1]), 0),
        (make_quad([-3, 0, 3], [-3, 4, 3], [-3, 4, -3], [-3, 0, -3], [1, 0, 0]), 1),
        (make_quad([3, 0, -3], [3, 4, -3], [3, 4, 3], [3, 0, 3], [-1, 0, 0]), 2),
        (make_sphere(-1.35, 0.85, -0.5, 0.85), 3),
        (make_sphere(0.0, 0.75, -1.2, 0.75), 4),
        (make_sphere(1.35, 0.85, -0.3, 0.85), 5),
    ]
    l0 = RptLightDesc()
    l0.pos_dir[:] = [0, 3.92, 0]
    l0.type = 2.0
    l0.color[:] = [1.0, 0.95, 0.85]
    l0.intensity = 16.0
    l0.size_params[:] = [2.0, 2.0, 0, 1]
    l0.right_vec[:] = [1, 0, 0, 0]
    l0.up_vec[:] = [0, 0, 1, 0]
    scenes.append(("cornell_spheres", mats0, geoms0, [l0], (0.04, 0.04, 0.05), [0.0, 1.8, 5.2], [0.0, 1.2, -0.8]))

    # Scene 1: Industrial Blocks + Rough Metals + Sharp Shadow Edges
    mats1 = [
        make_material((0.68, 0.66, 0.62), 0.75),
        make_material((0.18, 0.36, 0.72), 0.35, 0.15),
        make_material((0.82, 0.42, 0.14), 0.28, 0.85),
        make_material((0.42, 0.45, 0.48), 0.42, 0.92),
        make_material((0.16, 0.56, 0.44), 0.65, 0.0),
    ]
    geoms1 = [
        (make_quad([-5, 0, -5], [5, 0, -5], [5, 0, 5], [-5, 0, 5], [0, 1, 0]), 0),
        (make_quad([-5, 0, -4], [-5, 5, -4], [5, 5, -4], [5, 0, -4], [0, 0, 1]), 0),
        (make_box(-1.6, 0.75, -0.8, 1.2, 1.5, 1.2), 1),
        (make_box(0.2, 0.5, -1.4, 1.4, 1.0, 1.0), 2),
        (make_box(1.8, 1.0, -0.6, 1.1, 2.0, 1.1), 3),
        (make_sphere(-0.3, 1.45, -1.4, 0.45), 4),
    ]
    l1a = RptLightDesc()
    l1a.pos_dir[:] = [0.6, 0.85, 0.45]
    l1a.type = 0.0
    l1a.color[:] = [1.0, 0.94, 0.84]
    l1a.intensity = 3.2
    l1a.size_params[:] = [0.03, 0, 0, 1]
    l1b = RptLightDesc()
    l1b.pos_dir[:] = [-2.5, 3.5, 1.5]
    l1b.type = 1.0
    l1b.color[:] = [0.55, 0.75, 1.0]
    l1b.intensity = 18.0
    l1b.size_params[:] = [0.45, 0, 0, 1]
    scenes.append(("industrial_blocks", mats1, geoms1, [l1a, l1b], (0.25, 0.30, 0.38), [0.3, 2.2, 5.0], [0.0, 0.9, -0.8]))

    # Scene 2: Low-light High-Variance Indirect Room (small ceiling aperture -> high GI noise)
    mats2 = [
        make_material((0.72, 0.70, 0.68), 0.90),
        make_material((0.65, 0.20, 0.55), 0.75),
        make_material((0.20, 0.55, 0.75), 0.45, 0.3),
        make_material((0.86, 0.82, 0.74), 0.25, 1.0),
    ]
    geoms2 = [
        (make_quad([-3, 0, -3], [3, 0, -3], [3, 0, 3], [-3, 0, 3], [0, 1, 0]), 0),
        (make_quad([-3, 4, -3], [-3, 4, 3], [3, 4, 3], [3, 4, -3], [0, -1, 0]), 0),
        (make_quad([-3, 0, -3], [-3, 4, -3], [3, 4, -3], [3, 0, -3], [0, 0, 1]), 0),
        (make_quad([-3, 0, 3], [-3, 4, 3], [-3, 4, -3], [-3, 0, -3], [1, 0, 0]), 1),
        (make_quad([3, 0, -3], [3, 4, -3], [3, 4, 3], [3, 0, 3], [-1, 0, 0]), 2),
        (make_box(-1.0, 0.9, -1.0, 1.0, 1.8, 1.0), 0),
        (make_sphere(1.1, 0.7, -0.5, 0.7), 3),
    ]
    l2 = RptLightDesc()
    l2.pos_dir[:] = [0.0, 3.9, -0.5]
    l2.type = 2.0
    l2.color[:] = [1.0, 0.88, 0.72]
    l2.intensity = 42.0
    l2.size_params[:] = [0.65, 0.65, 0, 1]
    l2.right_vec[:] = [1, 0, 0, 0]
    l2.up_vec[:] = [0, 0, 1, 0]
    scenes.append(("small_aperture_gi", mats2, geoms2, [l2], (0.02, 0.02, 0.03), [0.2, 1.7, 4.9], [0.0, 1.1, -0.9]))

    # Scene 3: Warehouse Aisle (dark glossy epoxy floor, overhead strip lamps, metallic racks, cardboard boxes)
    mats3 = [
        make_material((0.20, 0.22, 0.25), 0.22, 0.15, coat=0.55),
        make_material((0.52, 0.54, 0.56), 0.88),
        make_material((0.68, 0.49, 0.30), 0.82),
        make_material((0.14, 0.34, 0.62), 0.32, 0.85),
        make_material((0.88, 0.34, 0.08), 0.45, 0.20),
        make_material((0.84, 0.86, 0.88), 0.14, 0.95),
    ]
    geoms3 = [
        (make_quad([-5, 0, -10], [5, 0, -10], [5, 0, 6], [-5, 0, 6], [0, 1, 0]), 0),
        (make_quad([-5, 5.2, -10], [-5, 5.2, 6], [5, 5.2, 6], [5, 5.2, -10], [0, -1, 0]), 1),
        (make_quad([-5, 0, -10], [-5, 5.2, -10], [5, 5.2, -10], [5, 0, -10], [0, 0, 1]), 1),
        (make_quad([-5, 0, 6], [-5, 5.2, 6], [-5, 5.2, -10], [-5, 0, -10], [1, 0, 0]), 1),
        (make_quad([5, 0, -10], [5, 5.2, -10], [5, 5.2, 6], [5, 0, 6], [-1, 0, 0]), 1),
        (make_box(-3.1, 1.6, -4.0, 1.2, 3.2, 6.0), 3),
        (make_box(3.1, 1.6, -4.0, 1.2, 3.2, 6.0), 3),
        (make_box(-1.85, 0.45, -2.4, 0.9, 0.9, 0.9), 2),
        (make_box(-1.85, 1.25, -2.35, 0.65, 0.7, 0.7), 2),
        (make_box(1.90, 0.50, -3.5, 1.0, 1.0, 1.0), 2),
        (make_box(1.85, 0.35, -1.2, 0.45, 0.7, 0.45), 4),
        (make_sphere(0.15, 0.55, -3.2, 0.55), 5),
    ]
    lights3 = []
    for zc in (-6.0, -0.5):
        lt = RptLightDesc()
        lt.pos_dir[:] = [0.0, 5.05, zc]
        lt.type = 2.0
        lt.color[:] = [1.0, 0.96, 0.90]
        lt.intensity = 22.0
        lt.size_params[:] = [0.7, 3.0, 0.0, 1.0]
        lt.right_vec[:] = [1, 0, 0, 0]
        lt.up_vec[:] = [0, 0, 1, 0]
        lights3.append(lt)
    scenes.append(("warehouse_aisle", mats3, geoms3, lights3, (0.02, 0.025, 0.035), [0.35, 1.75, 4.4], [0.0, 1.15, -4.5]))

    # Scene 4: Robotics Tabletop Manipulation (dark slate desk, white robot proxy, vivid target cubes)
    mats4 = [
        make_material((0.15, 0.17, 0.21), 0.50, 0.10, coat=0.25),
        make_material((0.28, 0.31, 0.36), 0.85),
        make_material((0.90, 0.92, 0.94), 0.28, 0.10),
        make_material((0.30, 0.32, 0.35), 0.24, 0.85),
        make_material((0.90, 0.14, 0.12), 0.32, 0.05),
        make_material((0.14, 0.45, 0.88), 0.30, 0.05),
    ]
    geoms4 = [
        (make_quad([-4, 0, -4], [4, 0, -4], [4, 0, 4], [-4, 0, 4], [0, 1, 0]), 1),
        (make_box(0.0, 0.40, 0.0, 1.4, 0.80, 1.0), 0),
        (make_box(-0.38, 0.95, 0.0, 0.18, 0.30, 0.18), 2),
        (make_sphere(-0.38, 1.15, 0.0, 0.10), 3),
        (make_box(-0.14, 1.24, 0.02, 0.42, 0.10, 0.10), 2),
        (make_sphere(0.10, 1.22, 0.02, 0.08), 3),
        (make_box(0.10, 1.04, 0.02, 0.09, 0.28, 0.09), 2),
        (make_box(0.10, 0.84, 0.04, 0.08, 0.08, 0.08), 4),
        (make_box(0.28, 0.84, -0.18, 0.08, 0.08, 0.08), 5),
    ]
    l4 = RptLightDesc()
    l4.pos_dir[:] = [0.6, 2.8, 1.2]
    l4.type = 2.0
    l4.color[:] = [1.0, 0.98, 0.95]
    l4.intensity = 16.0
    l4.size_params[:] = [1.6, 1.6, 0.0, 1.0]
    l4.right_vec[:] = [1, 0, 0, 0]
    l4.up_vec[:] = [0, 0, 1, 0]
    scenes.append(("robotics_table", mats4, geoms4, [l4], (0.20, 0.24, 0.30), [0.95, 1.55, 1.05], [0.02, 0.92, 0.0]))

    return scenes


def atrous_prefilter_torch(
    img_d: torch.Tensor,
    img_s: torch.Tensor,
    normals: torch.Tensor,
    depth: torch.Tensor,
    rough: torch.Tensor,
    is_glass: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """3-pass Split-NRD A-Trous pre-filter (step=1,2,4) matching Hybrid Cascaded WMMA inputs."""
    device = img_d.device
    H, W, _ = img_d.shape
    luma_w = torch.tensor([0.2126, 0.7152, 0.0722], device=device)
    inv_z0 = 1.0 / depth.clamp(min=1e-3)
    k3 = [0.375, 0.25, 0.0625]
    ys = torch.arange(H, device=device)
    xs = torch.arange(W, device=device)

    cur_d, cur_s = img_d, img_s
    t_spec = ((rough - 0.025) / 0.425).clamp(0.0, 1.0)
    spec_norm_pow = torch.where(is_glass, torch.full_like(rough, 16.0), 96.0 + (20.0 - 96.0) * (t_spec * t_spec * (3.0 - 2.0 * t_spec)))
    t_blend = ((rough - 0.022) / 0.043).clamp(0.0, 1.0)
    spec_blend = torch.where(is_glass, torch.ones_like(rough), t_blend * t_blend * (3.0 - 2.0 * t_blend))

    for step in (1, 2, 4):
        d_sum = torch.zeros_like(cur_d)
        s_sum = torch.zeros_like(cur_s)
        d_w = torch.zeros((H, W), device=device)
        s_w = torch.zeros((H, W), device=device)
        c_dl = (cur_d * luma_w).sum(dim=-1)
        c_sl = (cur_s * luma_w).sum(dim=-1)
        sigma_iz = ((0.025 + 0.0012 * step) * inv_z0).clamp(min=1e-5)
        sigma_ld = (0.35 + 0.22 * c_dl).clamp(min=0.18)
        sigma_ls = (0.28 + 0.25 * c_sl).clamp(min=0.12)
        run_spec = is_glass | (rough >= 0.085) | ((rough >= 0.025) & (step <= 2))
        is_clear_glass = is_glass & (rough < 0.06)

        for dy in range(-2, 3):
            sy = (ys + dy * step).clamp(0, H - 1)
            for dx in range(-2, 3):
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
                w_d = w_base * (n_dot.clamp(min=1e-5) ** 64.0) * torch.exp(-(((sd * luma_w).sum(dim=-1) - c_dl).abs() / sigma_ld).clamp(max=40.0))
                d_sum = d_sum + sd * w_d.unsqueeze(-1)
                d_w = d_w + w_d

                if abs(dx) <= 2 and abs(dy) <= 2:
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


def bilateral_pyramid_torch(
    img_d: torch.Tensor,  # [H, W, 3]
    img_s: torch.Tensor,  # [H, W, 3]
    normals: torch.Tensor,  # [H, W, 3]
    depth: torch.Tensor,  # [H, W]
    rough: torch.Tensor,  # [H, W]
    is_glass: torch.Tensor,  # [H, W] bool
):
    """Exact GPU PyTorch mirror of `computeBilateralDisk` + `denoise_common.glsl`."""
    device = img_d.device
    H, W, _ = img_d.shape
    luma_w = torch.tensor([0.2126, 0.7152, 0.0722], device=device)

    inv_z0 = 1.0 / depth.clamp(min=1e-3)
    sigma_inv_z = (0.04 * inv_z0).clamp(min=1e-4)
    t_np = ((rough - 0.025) / 0.425).clamp(0.0, 1.0)
    spec_norm_pow = torch.where(is_glass, torch.full_like(rough, 16.0), 96.0 + (20.0 - 96.0) * (t_np * t_np * (3.0 - 2.0 * t_np)))
    t_ns = ((rough - 0.035) / 0.245).clamp(0.0, 1.0)
    neural_spec_s = torch.where(is_glass, torch.full_like(rough, 0.55), t_ns * t_ns * (3.0 - 2.0 * t_ns))
    is_clear_glass = is_glass & (rough < 0.06)
    c_d_lum = (img_d * luma_w).sum(dim=-1)
    c_s_lum = (img_s * luma_w).sum(dim=-1)

    off_sets = [
        ([(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)], 2.0, True),
        ([(0, 0), (-2, 0), (2, 0), (0, -2), (0, 2), (-2, -2), (2, -2), (-2, 2), (2, 2), (-3, -1), (3, 1), (-1, 3), (1, -3)], 12.0, False),
        ([(0, 0), (-4, 0), (4, 0), (0, -4), (0, 4), (-3, -3), (3, -3), (-3, 3), (3, 3), (-6, -2), (6, 2), (-2, 6), (2, -6), (-7, 2), (7, -2), (2, 7), (-2, -7)], 48.0, False),
    ]

    ys = torch.arange(H, device=device)
    xs = torch.arange(W, device=device)
    out_ds, out_ss = [], []
    for offs, sigma_r2, is_s0 in off_sets:
        d_sum = torch.zeros_like(img_d)
        s_sum = torch.zeros_like(img_s)
        d_w = torch.zeros((H, W), device=device)
        s_w = torch.zeros((H, W), device=device)
        spec_scale = torch.ones_like(rough) if is_s0 else neural_spec_s
        allow_spec = is_glass | (rough >= 0.085) | torch.full_like(is_glass, is_s0)

        for ox, oy in offs:
            sy = (ys + oy).clamp(0, H - 1)
            sx = (xs + ox).clamp(0, W - 1)
            s_nd_z = depth[sy][:, sx]
            s_n = normals[sy][:, sx]
            valid = s_nd_z <= 5e4
            n_dot = (normals * s_n).sum(dim=-1).clamp(min=0.0)
            valid = valid & (n_dot >= 0.5)
            d_inv_z = ((1.0 / s_nd_z.clamp(min=1e-3)) - inv_z0).abs() / sigma_inv_z
            w_z = torch.exp(-(d_inv_z * d_inv_z).clamp(max=40.0))
            w_sp = math.exp(-(ox * ox + oy * oy) / sigma_r2)

            s_d = img_d[sy][:, sx]
            d_lum_diff = ((s_d * luma_w).sum(dim=-1) - c_d_lum).abs() / (c_d_lum + 0.35).clamp(min=0.35)
            w_d = torch.where(valid, w_sp * w_z * (n_dot.clamp(min=1e-5) ** 28.0) * torch.exp(-d_lum_diff * 0.65), torch.zeros_like(w_z))
            d_sum = d_sum + s_d * w_d.unsqueeze(-1)
            d_w = d_w + w_d

            s_r = rough[sy][:, sx]
            s_g = is_glass[sy][:, sx]
            s_valid = valid & allow_spec & (s_g == is_glass)
            s_s = img_s[sy][:, sx]
            dr = (rough - s_r).abs()
            g_chroma = torch.linalg.norm(s_s - img_s, dim=-1) / (c_s_lum + 0.18).clamp(min=0.18)
            s_lum_diff = ((s_s * luma_w).sum(dim=-1) - c_s_lum).abs() / (c_s_lum + 0.25).clamp(min=0.25)
            w_s_raw = torch.where(
                is_clear_glass,
                w_sp * w_z * (n_dot.clamp(min=1e-5) ** spec_norm_pow) * torch.exp(-(g_chroma * 2.6).clamp(max=40.0)),
                w_sp * w_z * (n_dot.clamp(min=1e-5) ** spec_norm_pow) * torch.exp(-(dr * dr * 40.0 + s_lum_diff * (1.2 / spec_scale.clamp(min=0.25))).clamp(max=40.0)),
            )
            w_s = torch.where(s_valid, w_s_raw, torch.zeros_like(w_z))
            s_sum = s_sum + s_s * w_s.unsqueeze(-1)
            s_w = s_w + w_s

        out_ds.append(torch.where(d_w.unsqueeze(-1) > 1e-5, d_sum / d_w.clamp(min=1e-5).unsqueeze(-1), img_d))
        out_ss.append(torch.where(s_w.unsqueeze(-1) > 1e-5, s_sum / s_w.clamp(min=1e-5).unsqueeze(-1), img_s))
    return out_ds, out_ss


class WmmaNeuralDenoiserNet(nn.Module):
    """Exact 3-layer 16 -> 32 -> 32 (residual) -> 16 LeakyReLU(0.1) MLP matching WMMA/ALU v2."""

    WEIGHT_COUNT = 2128

    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(16, 32)
        self.l2 = nn.Linear(32, 32)
        self.l3 = nn.Linear(32, 16)
        with torch.no_grad():
            nn.init.kaiming_normal_(self.l1.weight, a=0.1, nonlinearity="leaky_relu")
            nn.init.zeros_(self.l1.bias)
            # Start residual layer near-identity so gradients flow smoothly on step 1
            nn.init.normal_(self.l2.weight, std=0.04)
            nn.init.zeros_(self.l2.bias)
            nn.init.normal_(self.l3.weight, std=0.03)
            nn.init.zeros_(self.l3.bias)
            # Good initial softmax & temporal-gate priors
            self.l3.bias[0:4] = torch.tensor([-1.8, -0.2, 0.8, 1.6])
            self.l3.bias[4:8] = torch.tensor([0.8, 0.4, -0.3, -1.0])
            self.l3.bias[14] = 0.0  # sigmoid(0) = 0.50 initial temporal blend prior

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = F.leaky_relu(self.l1(x), negative_slope=0.1).clamp(-16.0, 16.0)
        h2 = F.leaky_relu(self.l2(h1) + h1, negative_slope=0.1).clamp(-16.0, 16.0)
        return self.l3(h2).clamp(-16.0, 16.0)

    def export_flat_fp16(self) -> np.ndarray:
        """Export 2,128 weights in exact tiled 16x16 GLSL WMMA v2 row-major layout, quantized to FP16."""

        def _q16(t: torch.Tensor) -> np.ndarray:
            return t.detach().cpu().to(torch.float16).to(torch.float32).numpy()

        # PyTorch stores [out, in]; GLSL computes x @ W_glsl, so transpose to [in, out].
        w1 = _q16(self.l1.weight).T  # [16, 32]
        b1 = _q16(self.l1.bias)      # [32]
        w2 = _q16(self.l2.weight).T  # [32, 32]
        b2 = _q16(self.l2.bias)      # [32]
        w3 = _q16(self.l3.weight).T  # [32, 16]
        b3 = _q16(self.l3.bias)      # [16]

        parts = [
            w1[:, 0:16].reshape(-1), b1[0:16],                               # [   0.. 271] W1_0, b1_0
            w1[:, 16:32].reshape(-1), b1[16:32],                             # [ 272.. 543] W1_1, b1_1
            w2[0:16, 0:16].reshape(-1), w2[16:32, 0:16].reshape(-1), b2[0:16],    # [ 544..1071] W2_00, W2_10, b2_0
            w2[0:16, 16:32].reshape(-1), w2[16:32, 16:32].reshape(-1), b2[16:32], # [1072..1599] W2_01, W2_11, b2_1
            w3[0:16, :].reshape(-1), w3[16:32, :].reshape(-1), b3,           # [1600..2127] W3_0, W3_1, b3
        ]
        flat = np.concatenate(parts).astype(np.float32)
        assert flat.shape == (self.WEIGHT_COUNT,), flat.shape
        return flat

    def load_flat_fp16_(self, flat: np.ndarray, device: torch.device) -> None:
        assert flat.shape == (self.WEIGHT_COUNT,), flat.shape
        w1 = np.concatenate([flat[0:256].reshape(16, 16), flat[272:528].reshape(16, 16)], axis=1)
        b1 = np.concatenate([flat[256:272], flat[528:544]], axis=0)
        w2_left = np.concatenate([flat[544:800].reshape(16, 16), flat[800:1056].reshape(16, 16)], axis=0)
        w2_right = np.concatenate([flat[1072:1328].reshape(16, 16), flat[1328:1584].reshape(16, 16)], axis=0)
        w2 = np.concatenate([w2_left, w2_right], axis=1)
        b2 = np.concatenate([flat[1056:1072], flat[1584:1600]], axis=0)
        w3 = np.concatenate([flat[1600:1856].reshape(16, 16), flat[1856:2112].reshape(16, 16)], axis=0)
        b3 = flat[2112:2128]
        with torch.no_grad():
            self.l1.weight.copy_(torch.from_numpy(w1.T).to(device))
            self.l1.bias.copy_(torch.from_numpy(b1).to(device))
            self.l2.weight.copy_(torch.from_numpy(w2.T).to(device))
            self.l2.bias.copy_(torch.from_numpy(b2).to(device))
            self.l3.weight.copy_(torch.from_numpy(w3.T).to(device))
            self.l3.bias.copy_(torch.from_numpy(b3).to(device))


def collect_dataset(plugin_dir: Path, w: int, h: int, device: torch.device):
    so_path = plugin_dir / "libradeon_pathtracer_engine.so"
    lib = ctypes.CDLL(str(so_path))
    bound = bind_rpt_core_api(lib)
    required = {
        "rpt_create", "rpt_destroy", "rpt_upload_scene", "rpt_render_frame_aovs", "rpt_reset_accumulation",
    }
    missing = required - bound
    assert not missing, f"{so_path.name} is missing core ABI entry points: {sorted(missing)}"

    env_backup = {k: os.environ.get(k) for k in ("ISAAC_RADEON_PT_DENOISER", "ISAAC_RADEON_PT_FXAA", "ISAAC_RADEON_PT_BLOOM", "ISAAC_RADEON_PT_WAVEFRONT", "ISAAC_RADEON_PT_RADIANCE_CACHE")}
    os.environ["ISAAC_RADEON_PT_DENOISER"] = "off"
    os.environ["ISAAC_RADEON_PT_FXAA"] = "0"
    os.environ["ISAAC_RADEON_PT_BLOOM"] = "0"
    os.environ["ISAAC_RADEON_PT_WAVEFRONT"] = "0"
    os.environ["ISAAC_RADEON_PT_RADIANCE_CACHE"] = "1"

    samples = []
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

            inv_v, inv_p, vp = make_camera_matrices(w, h, eye, tgt)
            rgba = np.zeros((h, w, 4), np.uint8)
            depth = np.zeros((h, w), np.float32)
            norm4 = np.zeros((h, w, 4), np.float32)
            prim_id = np.zeros((h, w), np.int32)

            # 1) Ground truth: 128 SPP converged (16 frames x 8 SPP)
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

            # Per-pixel material metadata from prim_id
            alb_map = np.ones((h, w, 3), np.float32)
            spec_alb_map = np.full((h, w, 3), 0.28, np.float32)
            rough_map = np.full((h, w), 0.7, np.float32)
            metal_map = np.zeros((h, w), np.float32)
            glass_map = np.zeros((h, w), bool)
            for pid, m in prim_mat_map.items():
                mask = prim_id == pid
                al = np.array([m.albedo[0], m.albedo[1], m.albedo[2]], np.float32)
                is_g = (m.transmission > 0.08) and (m.metallic < 0.5)
                alb_map[mask] = 0.0 if is_g else np.maximum(al, 0.05)
                spec_alb_map[mask] = 1.0 if is_g else np.maximum(0.28 * (1.0 - m.metallic) + np.maximum(al, 0.28) * m.metallic, 0.28)
                rough_map[mask] = m.roughness
                metal_map[mask] = m.metallic
                glass_map[mask] = is_g

            # Energy-conserving GT split into demodulated diffuse/specular proxy:
            # diffuse * alb + spec * salb == 1.00 * gt_hdr everywhere (eliminates +4 sRGB brightness bias!)
            is_spec_dom = (metal_map > 0.5) | glass_map
            gt_d = np.where(is_spec_dom[:, :, None], 0.0, (0.88 * gt_hdr) / np.maximum(alb_map, 0.05))
            gt_s = np.where(is_spec_dom[:, :, None], gt_hdr / np.maximum(spec_alb_map, 0.28), (0.12 * gt_hdr) / np.maximum(spec_alb_map, 0.28))

            # 2) Capture noisy frames at temporal lengths 1, 2, 4, 8, 12
            lib.rpt_reset_accumulation(eng, 1)
            prev_lin = None
            for f in range(1, 13):
                lib.rpt_render_frame_aovs(
                    eng, w, h,
                    inv_v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    inv_p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    vp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    1, 4, 1.0, 0, 0, 0,
                    rgba.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    None, None, None, None,
                )
                noisy_hdr = _inv_aces(rgba[:, :, :3])
                if f in (1, 2, 4, 8, 12):
                    nd = np.where(is_spec_dom[:, :, None], 0.0, (0.88 * noisy_hdr) / np.maximum(alb_map, 0.05))
                    ns = np.where(is_spec_dom[:, :, None], noisy_hdr / np.maximum(spec_alb_map, 0.28), (0.12 * noisy_hdr) / np.maximum(spec_alb_map, 0.28))
                    dstd = np.abs(noisy_hdr.mean(axis=-1) - (prev_lin.mean(axis=-1) if prev_lin is not None else gt_hdr.mean(axis=-1))) / max(f * 0.5, 1.0)
                    samples.append({
                        "name": f"{sname}_f{f}",
                        "nd": torch.from_numpy(nd).to(device),
                        "ns": torch.from_numpy(ns).to(device),
                        "gt_d": torch.from_numpy(gt_d).to(device),
                        "gt_s": torch.from_numpy(gt_s).to(device),
                        "gt_hdr": torch.from_numpy(gt_hdr).to(device),
                        "alb": torch.from_numpy(alb_map).to(device),
                        "salb": torch.from_numpy(spec_alb_map).to(device),
                        "norm": torch.from_numpy(norm4[:, :, :3].copy()).to(device),
                        "depth": torch.from_numpy(np.where(depth > 0.0, depth, 1e5).astype(np.float32)).to(device),
                        "rough": torch.from_numpy(rough_map).to(device),
                        "glass": torch.from_numpy(glass_map).to(device),
                        "dstd": torch.from_numpy(dstd.astype(np.float32)).to(device),
                        "hist_conf": min(f / 16.0, 1.0),
                    })
                prev_lin = noisy_hdr
        lib.rpt_destroy(eng)
    finally:
        for k, v in env_backup.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return samples


def write_weights_header(out_path: Path, flat_w: np.ndarray, meta_comment: str):
    n = int(flat_w.size)
    assert n == WmmaNeuralDenoiserNet.WEIGHT_COUNT, n
    lines = [
        "// Copyright 2026 isaac-radeon-bridge contributors",
        "// SPDX-License-Identifier: Apache-2.0",
        "//",
        "// Compact 3-Layer 16->32->32(residual)->16 FP16 Weight Table for the Vulkan GPU Real-Time Neural Denoiser v2",
        "// (`shaders/radeon-pathtracer-neural-wmma.comp` / `radeon-pathtracer-neural-alu.comp`).",
        f"// Layout: {n} float values (uploaded as FP16 = {n * 2:,} bytes):",
        "//   [   0.. 255] W1_0  (16x16), [ 256.. 271] b1_0  (16)",
        "//   [ 272.. 527] W1_1  (16x16), [ 528.. 543] b1_1  (16)",
        "//   [ 544.. 799] W2_00 (16x16), [ 800..1055] W2_10 (16x16), [1056..1071] b2_0 (16)",
        "//   [1072..1327] W2_01 (16x16), [1328..1583] W2_11 (16x16), [1584..1599] b2_1 (16)",
        "//   [1600..1855] W3_0  (16x16), [1856..2111] W3_1  (16x16), [2112..2127] b3   (16)",
        f"// {meta_comment}",
        "#pragma once",
        "",
        "#include <array>",
        "#include <cstddef>",
        "",
        "namespace radeon_pt {",
        "",
        f"inline constexpr std::size_t kNeuralDenoiseWeightCount = {n};",
        "",
        f"inline std::array<float, {n}> buildDefaultNeuralDenoiseWeights() {{",
        f"    return std::array<float, {n}>{{{{",
    ]
    for i in range(0, n, 8):
        chunk = ", ".join(f"{float(v):+.6f}f" for v in flat_w[i : i + 8])
        comma = "," if i + 8 < n else ""
        lines.append(f"        {chunk}{comma}")
    lines.extend([
        "    }};",
        "}",
        "",
        "} // namespace radeon_pt",
        "",
    ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plugin-dir", type=Path, default=DEFAULT_PLUGIN_DIR)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_HEADER)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--steps", type=int, default=450)
    ap.add_argument("--lr", type=float, default=4e-3)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[NeuralDenoiserTrain] Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    t0 = time.perf_counter()
    raw_samples = collect_dataset(args.plugin_dir, args.width, args.height, device)
    print(f"[NeuralDenoiserTrain] Collected {len(raw_samples)} real path-traced training pairs ({args.width}x{args.height}) in {time.perf_counter() - t0:.2f}s")

    # Precompute exact 4-scale bilateral pyramid & 16-ch features + realistic previous-frame HDR on GPU
    luma_w = torch.tensor([0.2126, 0.7152, 0.0722], device=device)
    feats_list, d_scales_list, s_scales_list, gt_d_list, gt_s_list, mirror_list = [], [], [], [], [], []
    alb_list, salb_list, gt_hdr_list, prev_hdr_list, hvalid_list = [], [], [], [], []
    with torch.no_grad():
        for s in raw_samples:
            pref_d, pref_s = atrous_prefilter_torch(s["nd"], s["ns"], s["norm"], s["depth"], s["rough"], s["glass"])
            ds, ss = bilateral_pyramid_torch(pref_d, pref_s, s["norm"], s["depth"], s["rough"], s["glass"])
            d0, d1, d3, d7 = pref_d, ds[0], ds[1], ds[2]
            s0, s1, s3, s7 = pref_s, ss[0], ss[1], ss[2]
            valid = s["depth"] <= 5e4
            ld0, ls0 = torch.log1p(d0), torch.log1p(s0)
            ld3, ls3 = torch.log1p(d3), torch.log1p(s3)
            ld7 = torch.log1p(d7)
            cur_proxy = (d0 * s["alb"] + s0 * s["salb"]).clamp(min=0.0)
            # Simulate realistic motion-reprojected previous denoised HDR:
            # 60% valid (GT + mild previous-frame residual noise), 25% slight stale/shifted ghosting, 15% disoccluded (invalid)
            u_mode = torch.rand_like(s["rough"])
            h_valid = (u_mode < 0.85).float()
            prev_clean = (s["gt_hdr"] * (1.0 + 0.06 * torch.randn_like(s["gt_hdr"]))).clamp(min=0.0)
            # Shifted neighbor simulates slight reprojection bias that temporal gate should clamp/attenuate
            prev_shift = torch.roll(s["gt_hdr"], shifts=(1, -1), dims=(0, 1))
            prev_hdr = torch.where((u_mode < 0.60).unsqueeze(-1), prev_clean, prev_shift)
            temp_delta = torch.where(
                h_valid > 0.0,
                ((torch.log1p(prev_hdr) - torch.log1p(cur_proxy)) * luma_w).sum(dim=-1).clamp(-2.0, 2.0),
                torch.zeros_like(s["rough"]),
            )
            feat = torch.cat([
                ld0,
                ls0,
                ld3 - ld0,
                ls3 - ls0,
                ((ld7 - ld0) * luma_w).sum(dim=-1, keepdim=True),
                s["dstd"].clamp(0.0, 4.0).unsqueeze(-1),
                torch.where(s["glass"], torch.full_like(s["rough"], -1.0), s["rough"]).unsqueeze(-1),
                temp_delta.unsqueeze(-1),
            ], dim=-1)
            is_mirror = (~s["glass"]) & (s["rough"] < 0.025)
            feats_list.append(feat[valid])
            d_scales_list.append(torch.stack([d0[valid], d1[valid], d3[valid], d7[valid]], dim=1))
            s_scales_list.append(torch.stack([s0[valid], s1[valid], s3[valid], s7[valid]], dim=1))
            gt_d_list.append(s["gt_d"][valid])
            gt_s_list.append(s["gt_s"][valid])
            mirror_list.append(is_mirror[valid])
            alb_list.append(s["alb"][valid])
            salb_list.append(s["salb"][valid])
            gt_hdr_list.append(s["gt_hdr"][valid])
            prev_hdr_list.append(prev_hdr[valid])
            hvalid_list.append(h_valid[valid])

    X = torch.cat(feats_list, dim=0)
    D_sc = torch.cat(d_scales_list, dim=0)  # [N, 4, 3]
    S_sc = torch.cat(s_scales_list, dim=0)  # [N, 4, 3]
    GT_d = torch.cat(gt_d_list, dim=0)
    GT_s = torch.cat(gt_s_list, dim=0)
    MIR = torch.cat(mirror_list, dim=0)
    ALB = torch.cat(alb_list, dim=0)
    SALB = torch.cat(salb_list, dim=0)
    GT_H = torch.cat(gt_hdr_list, dim=0)
    PREV_H = torch.cat(prev_hdr_list, dim=0)
    HVAL = torch.cat(hvalid_list, dim=0)
    N = X.shape[0]
    print(f"[NeuralDenoiserTrain] Total valid training pixels: {N:,} (v2 16->32->32res->16, {WmmaNeuralDenoiserNet.WEIGHT_COUNT} params)")

    model = WmmaNeuralDenoiserNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-4)

    batch_size = min(131072, N)
    init_loss = None
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, N, (batch_size,), device=device)
        xb = X[idx]
        y = model(xb)
        dw = F.softmax(y[:, 0:4], dim=-1).unsqueeze(-1)
        sw = F.softmax(y[:, 4:8], dim=-1).unsqueeze(-1)
        d_res = (y[:, 8:11] * 0.03).clamp(-0.04, 0.04)
        s_res = (y[:, 11:14] * 0.03).clamp(-0.04, 0.04)

        d_pred = ((D_sc[idx] * dw).sum(dim=1) * (1.0 + d_res)).clamp(min=0.0)
        s_blend = ((S_sc[idx] * sw).sum(dim=1) * (1.0 + s_res)).clamp(min=0.0)
        s_pred = torch.where(MIR[idx].unsqueeze(-1), S_sc[idx, 0], s_blend)

        # Recombined spatial HDR + neighborhood-clamped learned temporal stabilization (ch 14)
        alb_b, salb_b = ALB[idx], SALB[idx]
        spatial_hdr = (d_pred * alb_b + s_pred * salb_b).clamp(min=0.0)
        c_scales = (D_sc[idx] * alb_b.unsqueeze(1) + S_sc[idx] * salb_b.unsqueeze(1)).clamp(min=0.0)
        env_min = c_scales.min(dim=1).values * 0.85
        env_max = c_scales.max(dim=1).values * 1.15 + 0.01
        clamped_prev = torch.minimum(torch.maximum(PREV_H[idx], env_min), env_max)
        w_temp = (HVAL[idx] * torch.sigmoid(y[:, 14]).clamp(0.0, 0.65)).unsqueeze(-1)
        w_temp = torch.where(MIR[idx].unsqueeze(-1), torch.zeros_like(w_temp), w_temp)
        final_hdr = spatial_hdr * (1.0 - w_temp) + clamped_prev * w_temp

        # Energy-preserving perceptual log-L1 + zero-bias penalty + strong residual L2 anchor
        ld_err = torch.log1p(d_pred) - torch.log1p(GT_d[idx])
        ls_err = torch.log1p(s_pred) - torch.log1p(GT_s[idx])
        lt_err = torch.log1p(final_hdr) - torch.log1p(GT_H[idx])
        loss_d = ld_err.abs().mean()
        loss_s = ls_err.abs().mean()
        loss_t = lt_err.abs().mean()
        loss_bias = 1.50 * (ld_err.mean().pow(2) + ls_err.mean().pow(2) + lt_err.mean().pow(2))
        loss_reg = 1.50 * (d_res.pow(2).mean() + s_res.pow(2).mean())
        loss = loss_d + 0.65 * loss_s + 0.70 * loss_t + loss_bias + loss_reg
        if init_loss is None:
            init_loss = float(loss.item())

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step in (1, 100, 250, args.steps):
            print(
                f"  step {step:4d}/{args.steps} | total={loss.item():.5f} "
                f"(diff={loss_d.item():.5f}, spec={loss_s.item():.5f}, temp={loss_t.item():.5f}, w_t={w_temp.mean().item():.3f})"
            )

    # Evaluate FP16-quantized weights vs raw noisy baseline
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
        w_t_all = torch.sigmoid(y_all[:, 14]).clamp(0.0, 0.65)

        noisy_l1 = float(F.l1_loss(torch.log1p(D_sc[:, 0]), torch.log1p(GT_d)).item())
        pred_l1 = float(F.l1_loss(torch.log1p(d_pred), torch.log1p(GT_d)).item())
        print(f"[NeuralDenoiserTrain] FP16 Diffuse log-L1: noisy={noisy_l1:.5f} -> WMMA-v2={pred_l1:.5f} ({noisy_l1 / max(pred_l1, 1e-6):.2f}x error reduction)")
        print(f"[NeuralDenoiserTrain] Mean Diffuse 4-scale weights: {[round(float(v), 3) for v in dw.squeeze(-1).mean(dim=0)]}")
        print(f"[NeuralDenoiserTrain] Mean Specular 4-scale weights: {[round(float(v), 3) for v in sw.squeeze(-1).mean(dim=0)]}")
        print(f"[NeuralDenoiserTrain] Mean learned temporal blend gate w_temp: {float(w_t_all.mean().item()):.3f}")

    meta = (
        f"v2 16->32->32(res)->16 ({WmmaNeuralDenoiserNet.WEIGHT_COUNT} FP16 params) trained on {N:,} real RX 7800 XT "
        f"path-traced pixels across 5 scenes (log-L1 {noisy_l1:.4f} -> {pred_l1:.4f}, {noisy_l1/max(pred_l1,1e-6):.2f}x reduction)."
    )
    write_weights_header(args.out, flat_w, meta)
    print(f"[NeuralDenoiserTrain] Exported FP16 weights -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
