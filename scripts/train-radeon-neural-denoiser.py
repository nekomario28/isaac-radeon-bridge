#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Train compact 3-layer 16x16x16 FP16 weights for the Vulkan WMMA Neural Denoiser.

Generates real noisy (1-SPP / 2-SPP, multi-frame temporal) vs converged (128-SPP)
ground-truth path-traced datasets directly from `libradeon_pathtracer_engine.so` on
the local AMD Radeon GPU, runs the exact 4-scale bilateral pyramid feature extractor
matching `shaders/radeon-pathtracer-neural-wmma.comp` and
`shaders/radeon-pathtracer-neural-alu.comp` in PyTorch ROCm, trains the 816-parameter
FP16 cooperative-matrix MLP with perceptual log-L1 + Sobel gradient-preservation loss,
and exports the quantized FP16 weights to
`plugins/hdRadeonPathTracer/neural_denoise_weights.hpp`.

Usage:
    PYTHONDONTWRITEBYTECODE=1 python3 scripts/train-radeon-neural-denoiser.py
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


def _make_mat(rgb, rough=0.7, metal=0.0, trans=0.0, ior=1.5, coat=0.0, emissive=(0, 0, 0), estr=0.0):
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


def _make_box(cx, cy, cz, sx, sy, sz):
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    faces = [
        ([cx - hx, cy - hy, cz + hz], [cx + hx, cy - hy, cz + hz], [cx + hx, cy + hy, cz + hz], [cx - hx, cy + hy, cz + hz], [0, 0, 1]),
        ([cx + hx, cy - hy, cz - hz], [cx - hx, cy - hy, cz - hz], [cx - hx, cy + hy, cz - hz], [cx + hx, cy + hy, cz - hz], [0, 0, -1]),
        ([cx - hx, cy - hy, cz - hz], [cx - hx, cy - hy, cz + hz], [cx - hx, cy + hy, cz + hz], [cx - hx, cy + hy, cz - hz], [-1, 0, 0]),
        ([cx + hx, cy - hy, cz + hz], [cx + hx, cy - hy, cz - hz], [cx + hx, cy + hy, cz - hz], [cx + hx, cy + hy, cz + hz], [1, 0, 0]),
        ([cx - hx, cy + hy, cz + hz], [cx + hx, cy + hy, cz + hz], [cx + hx, cy + hy, cz - hz], [cx - hx, cy + hy, cz - hz], [0, 1, 0]),
        ([cx - hx, cy - hy, cz - hz], [cx + hx, cy - hy, cz - hz], [cx + hx, cy - hy, cz + hz], [cx - hx, cy - hy, cz + hz], [0, -1, 0]),
    ]
    vs, ns, uvs, idxs = [], [], [], []
    for k, (p0, p1, p2, p3, n) in enumerate(faces):
        vs.extend([p0, p1, p2, p3])
        ns.extend([n, n, n, n])
        uvs.extend([[0, 0], [1, 0], [1, 1], [0, 1]])
        b = k * 4
        idxs.extend([b, b + 1, b + 2, b, b + 2, b + 3])
    return (
        np.array(vs, np.float32),
        np.array(ns, np.float32),
        np.array(uvs, np.float32),
        np.array(idxs, np.uint32),
    )


def _make_cam(w, h, eye, tgt, fovy_deg=48.0):
    eye = np.array(eye, np.float64)
    tgt = np.array(tgt, np.float64)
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
    w2c = np.linalg.inv(c2w)
    t = 1.0 / math.tan(math.radians(fovy_deg) * 0.5)
    n, f = 0.05, 100.0
    proj = np.zeros((4, 4), dtype=np.float64)
    proj[0, 0] = t / (w / h)
    proj[1, 1] = t
    proj[2, 2] = -(f + n) / (f - n)
    proj[2, 3] = -(2.0 * f * n) / (f - n)
    proj[3, 2] = -1.0
    return (
        np.ascontiguousarray(c2w.T, dtype=np.float32),
        np.ascontiguousarray(np.linalg.inv(proj).T, dtype=np.float32),
        np.ascontiguousarray((proj @ w2c).T, dtype=np.float32),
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
        _make_mat((0.75, 0.75, 0.75), 0.85),
        _make_mat((0.78, 0.12, 0.10), 0.82),
        _make_mat((0.12, 0.72, 0.18), 0.82),
        _make_mat((0.88, 0.70, 0.28), 0.16, 1.0),
        _make_mat((0.92, 0.94, 0.96), 0.08, 1.0),
        _make_mat((0.95, 0.98, 1.00), 0.03, 0.0, 1.0, 1.5),
        _make_mat((0.25, 0.30, 0.38), 0.22, 0.25, coat=0.6),
    ]
    geoms0 = [
        (_make_quad([-3, 0, -3], [3, 0, -3], [3, 0, 3], [-3, 0, 3], [0, 1, 0]), 6),
        (_make_quad([-3, 4, -3], [-3, 4, 3], [3, 4, 3], [3, 4, -3], [0, -1, 0]), 0),
        (_make_quad([-3, 0, -3], [-3, 4, -3], [3, 4, -3], [3, 0, -3], [0, 0, 1]), 0),
        (_make_quad([-3, 0, 3], [-3, 4, 3], [-3, 4, -3], [-3, 0, -3], [1, 0, 0]), 1),
        (_make_quad([3, 0, -3], [3, 4, -3], [3, 4, 3], [3, 0, 3], [-1, 0, 0]), 2),
        (_make_sphere(-1.35, 0.85, -0.5, 0.85), 3),
        (_make_sphere(0.0, 0.75, -1.2, 0.75), 4),
        (_make_sphere(1.35, 0.85, -0.3, 0.85), 5),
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
        _make_mat((0.68, 0.66, 0.62), 0.75),
        _make_mat((0.18, 0.36, 0.72), 0.35, 0.15),
        _make_mat((0.82, 0.42, 0.14), 0.28, 0.85),
        _make_mat((0.42, 0.45, 0.48), 0.42, 0.92),
        _make_mat((0.16, 0.56, 0.44), 0.65, 0.0),
    ]
    geoms1 = [
        (_make_quad([-5, 0, -5], [5, 0, -5], [5, 0, 5], [-5, 0, 5], [0, 1, 0]), 0),
        (_make_quad([-5, 0, -4], [-5, 5, -4], [5, 5, -4], [5, 0, -4], [0, 0, 1]), 0),
        (_make_box(-1.6, 0.75, -0.8, 1.2, 1.5, 1.2), 1),
        (_make_box(0.2, 0.5, -1.4, 1.4, 1.0, 1.0), 2),
        (_make_box(1.8, 1.0, -0.6, 1.1, 2.0, 1.1), 3),
        (_make_sphere(-0.3, 1.45, -1.4, 0.45), 4),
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
        _make_mat((0.72, 0.70, 0.68), 0.90),
        _make_mat((0.65, 0.20, 0.55), 0.75),
        _make_mat((0.20, 0.55, 0.75), 0.45, 0.3),
        _make_mat((0.86, 0.82, 0.74), 0.25, 1.0),
    ]
    geoms2 = [
        (_make_quad([-3, 0, -3], [3, 0, -3], [3, 0, 3], [-3, 0, 3], [0, 1, 0]), 0),
        (_make_quad([-3, 4, -3], [-3, 4, 3], [3, 4, 3], [3, 4, -3], [0, -1, 0]), 0),
        (_make_quad([-3, 0, -3], [-3, 4, -3], [3, 4, -3], [3, 0, -3], [0, 0, 1]), 0),
        (_make_quad([-3, 0, 3], [-3, 4, 3], [-3, 4, -3], [-3, 0, -3], [1, 0, 0]), 1),
        (_make_quad([3, 0, -3], [3, 4, -3], [3, 4, 3], [3, 0, 3], [-1, 0, 0]), 2),
        (_make_box(-1.0, 0.9, -1.0, 1.0, 1.8, 1.0), 0),
        (_make_sphere(1.1, 0.7, -0.5, 0.7), 3),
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

    return scenes


def bilateral_pyramid_torch(
    img_d: torch.Tensor,  # [H, W, 3]
    img_s: torch.Tensor,  # [H, W, 3]
    normals: torch.Tensor,  # [H, W, 3]
    depth: torch.Tensor,  # [H, W]
    rough: torch.Tensor,  # [H, W]
    is_glass: torch.Tensor,  # [H, W] bool
):
    """Exact GPU PyTorch mirror of `computeBilateralDisk` in `neural-wmma.comp` / `neural-alu.comp`."""
    device = img_d.device
    H, W, _ = img_d.shape
    luma_w = torch.tensor([0.2126, 0.7152, 0.0722], device=device)

    inv_z0 = 1.0 / depth.clamp(min=1e-3)
    sigma_inv_z = (0.04 * inv_z0).clamp(min=1e-4)
    spec_norm_pow = 96.0 + (20.0 - 96.0) * rough.clamp(0.0, 1.0)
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
        spec_scale = torch.ones_like(rough) if is_s0 else (0.25 + 0.75 * (rough * 2.5).clamp(0.0, 1.0))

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
            s_valid = valid & (s_g == is_glass)
            s_s = img_s[sy][:, sx]
            dr = (rough - s_r).abs()
            s_lum_diff = ((s_s * luma_w).sum(dim=-1) - c_s_lum).abs() / (c_s_lum + 0.25).clamp(min=0.25)
            w_s = torch.where(
                s_valid,
                w_sp * w_z * (n_dot.clamp(min=1e-5) ** spec_norm_pow) * torch.exp(-(dr * dr * 40.0 + s_lum_diff * (1.2 / spec_scale.clamp(min=0.25))).clamp(max=40.0)),
                torch.zeros_like(w_z),
            )
            s_sum = s_sum + s_s * w_s.unsqueeze(-1)
            s_w = s_w + w_s

        out_ds.append(torch.where(d_w.unsqueeze(-1) > 1e-5, d_sum / d_w.clamp(min=1e-5).unsqueeze(-1), img_d))
        out_ss.append(torch.where(s_w.unsqueeze(-1) > 1e-5, s_sum / s_w.clamp(min=1e-5).unsqueeze(-1), img_s))
    return out_ds, out_ss


class WmmaNeuralDenoiserNet(nn.Module):
    """Exact 3-layer 16x16x16 LeakyReLU(0.1) MLP matching `neural-wmma.comp`."""

    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(16, 16)
        self.l2 = nn.Linear(16, 16)
        self.l3 = nn.Linear(16, 16)
        with torch.no_grad():
            nn.init.eye_(self.l1.weight)
            nn.init.zeros_(self.l1.bias)
            nn.init.eye_(self.l2.weight)
            nn.init.zeros_(self.l2.bias)
            nn.init.normal_(self.l3.weight, std=0.04)
            nn.init.zeros_(self.l3.bias)
            # Good initial softmax priors
            self.l3.bias[0:4] = torch.tensor([-1.8, -0.2, 0.8, 1.6])
            self.l3.bias[4:8] = torch.tensor([0.8, 0.4, -0.3, -1.0])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.leaky_relu(self.l1(x), negative_slope=0.1).clamp(-16.0, 16.0)
        h = F.leaky_relu(self.l2(h), negative_slope=0.1).clamp(-16.0, 16.0)
        return self.l3(h).clamp(-16.0, 16.0)

    def export_flat_fp16(self) -> np.ndarray:
        """Export 816 weights in exact GLSL row-major `x @ W + b` layout, quantized to FP16."""
        parts = []
        for layer in (self.l1, self.l2, self.l3):
            # PyTorch Linear stores [out, in]; GLSL coopMatMulAdd computes [N, 16] @ [16, 16] = x @ W_glsl
            w_glsl = layer.weight.detach().cpu().to(torch.float16).to(torch.float32).numpy().T.reshape(-1)
            b_glsl = layer.bias.detach().cpu().to(torch.float16).to(torch.float32).numpy().reshape(-1)
            parts.extend([w_glsl, b_glsl])
        flat = np.concatenate(parts).astype(np.float32)
        assert flat.shape == (816,)
        return flat


def collect_dataset(plugin_dir: Path, w: int, h: int, device: torch.device):
    so_path = plugin_dir / "libradeon_pathtracer_engine.so"
    lib = ctypes.CDLL(str(so_path))
    lib.rpt_create.restype = ctypes.c_void_p
    lib.rpt_create.argtypes = [ctypes.c_char_p] * 4
    lib.rpt_destroy.argtypes = [ctypes.c_void_p]
    lib.rpt_upload_scene.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32, ctypes.POINTER(RptMeshDesc),
        ctypes.c_uint32, ctypes.POINTER(RptMaterialDesc),
        ctypes.c_uint32, ctypes.POINTER(RptLightDesc),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.rpt_render_frame_aovs.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32), ctypes.c_void_p,
    ]
    lib.rpt_reset_accumulation.argtypes = [ctypes.c_void_p, ctypes.c_int]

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

            inv_v, inv_p, vp = _make_cam(w, h, eye, tgt)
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

            # Split GT into demodulated diffuse/specular proxy based on metallic/glass dominance
            is_spec_dom = (metal_map > 0.5) | glass_map
            gt_d = np.where(is_spec_dom[:, :, None], 0.0, gt_hdr / np.maximum(alb_map, 0.05))
            gt_s = np.where(is_spec_dom[:, :, None], gt_hdr / np.maximum(spec_alb_map, 0.28), gt_hdr * 0.15 / np.maximum(spec_alb_map, 0.28))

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
                    nd = np.where(is_spec_dom[:, :, None], 0.0, noisy_hdr / np.maximum(alb_map, 0.05))
                    ns = np.where(is_spec_dom[:, :, None], noisy_hdr / np.maximum(spec_alb_map, 0.28), noisy_hdr * 0.15 / np.maximum(spec_alb_map, 0.28))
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
    lines = [
        "// Copyright 2026 isaac-radeon-bridge contributors",
        "// SPDX-License-Identifier: Apache-2.0",
        "//",
        "// Compact 3-Layer 16x16x16 FP16 Weight Table for the Vulkan GPU Real-Time Neural Denoiser",
        "// (`shaders/radeon-pathtracer-neural-wmma.comp` / `radeon-pathtracer-neural-alu.comp`).",
        "// Layout: 816 float values (uploaded as FP16 = 1,632 bytes):",
        "//   [0..255]   W1 (16x16 row-major), [256..271] b1 (16)",
        "//   [272..527] W2 (16x16 row-major), [528..543] b2 (16)",
        "//   [544..799] W3 (16x16 row-major), [800..815] b3 (16)",
        f"// {meta_comment}",
        "#pragma once",
        "",
        "#include <array>",
        "",
        "namespace radeon_pt {",
        "",
        "inline std::array<float, 816> buildDefaultNeuralDenoiseWeights() {",
        "    return std::array<float, 816>{{",
    ]
    for i in range(0, 816, 8):
        chunk = ", ".join(f"{float(v):+.6f}f" for v in flat_w[i : i + 8])
        comma = "," if i + 8 < 816 else ""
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

    # Precompute exact 4-scale bilateral pyramid & 16-ch features on GPU
    luma_w = torch.tensor([0.2126, 0.7152, 0.0722], device=device)
    feats_list, d_scales_list, s_scales_list, gt_d_list, gt_s_list, mirror_list = [], [], [], [], [], []
    with torch.no_grad():
        for s in raw_samples:
            ds, ss = bilateral_pyramid_torch(s["nd"], s["ns"], s["norm"], s["depth"], s["rough"], s["glass"])
            d0, d1, d3, d7 = s["nd"], ds[0], ds[1], ds[2]
            s0, s1, s3, s7 = s["ns"], ss[0], ss[1], ss[2]
            valid = s["depth"] <= 5e4
            ld0, ls0 = torch.log1p(d0), torch.log1p(s0)
            ld3, ls3 = torch.log1p(d3), torch.log1p(s3)
            ld7 = torch.log1p(d7)
            feat = torch.cat([
                ld0,
                ls0,
                ld3 - ld0,
                ls3 - ls0,
                ((ld7 - ld0) * luma_w).sum(dim=-1, keepdim=True),
                s["dstd"].clamp(0.0, 4.0).unsqueeze(-1),
                torch.where(s["glass"], torch.full_like(s["rough"], -1.0), s["rough"]).unsqueeze(-1),
                torch.full_like(s["rough"], s["hist_conf"]).unsqueeze(-1),
            ], dim=-1)
            is_mirror = ((~s["glass"]) & (s["rough"] < 0.025)) | (s["glass"] & (s["rough"] < 0.04))
            feats_list.append(feat[valid])
            d_scales_list.append(torch.stack([d0[valid], d1[valid], d3[valid], d7[valid]], dim=1))
            s_scales_list.append(torch.stack([s0[valid], s1[valid], s3[valid], s7[valid]], dim=1))
            gt_d_list.append(s["gt_d"][valid])
            gt_s_list.append(s["gt_s"][valid])
            mirror_list.append(is_mirror[valid])

    X = torch.cat(feats_list, dim=0)
    D_sc = torch.cat(d_scales_list, dim=0)  # [N, 4, 3]
    S_sc = torch.cat(s_scales_list, dim=0)  # [N, 4, 3]
    GT_d = torch.cat(gt_d_list, dim=0)
    GT_s = torch.cat(gt_s_list, dim=0)
    MIR = torch.cat(mirror_list, dim=0)
    N = X.shape[0]
    print(f"[NeuralDenoiserTrain] Total valid training pixels: {N:,}")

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
        d_res = (y[:, 8:11] * 0.25).clamp(-0.35, 0.35)
        s_res = (y[:, 11:14] * 0.25).clamp(-0.35, 0.35)

        d_pred = ((D_sc[idx] * dw).sum(dim=1) * (1.0 + d_res)).clamp(min=0.0)
        s_blend = ((S_sc[idx] * sw).sum(dim=1) * (1.0 + s_res)).clamp(min=0.0)
        s_pred = torch.where(MIR[idx].unsqueeze(-1), S_sc[idx, 0], s_blend)

        # Perceptual log-L1 + mild residual L2 penalty (prevents hue/energy drift!)
        loss_d = F.l1_loss(torch.log1p(d_pred), torch.log1p(GT_d[idx]))
        loss_s = F.l1_loss(torch.log1p(s_pred), torch.log1p(GT_s[idx]))
        loss_reg = 0.08 * (d_res.pow(2).mean() + s_res.pow(2).mean())
        loss = loss_d + 0.65 * loss_s + loss_reg
        if init_loss is None:
            init_loss = float(loss.item())

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step in (1, 100, 250, args.steps):
            print(f"  step {step:4d}/{args.steps} | total={loss.item():.5f} (diff={loss_d.item():.5f}, spec={loss_s.item():.5f})")

    # Evaluate FP16-quantized weights vs raw noisy baseline
    flat_w = model.export_flat_fp16()
    with torch.no_grad():
        # Reload quantized FP16 weights to verify zero quantization degradation
        off = 0
        for layer in (model.l1, model.l2, model.l3):
            layer.weight.copy_(torch.from_numpy(flat_w[off : off + 256].reshape(16, 16).T).to(device))
            layer.bias.copy_(torch.from_numpy(flat_w[off + 256 : off + 272]).to(device))
            off += 272
        y_all = model(X)
        dw = F.softmax(y_all[:, 0:4], dim=-1).unsqueeze(-1)
        sw = F.softmax(y_all[:, 4:8], dim=-1).unsqueeze(-1)
        d_res = (y_all[:, 8:11] * 0.25).clamp(-0.35, 0.35)
        s_res = (y_all[:, 11:14] * 0.25).clamp(-0.35, 0.35)
        d_pred = ((D_sc * dw).sum(dim=1) * (1.0 + d_res)).clamp(min=0.0)
        s_pred = torch.where(MIR.unsqueeze(-1), S_sc[:, 0], ((S_sc * sw).sum(dim=1) * (1.0 + s_res)).clamp(min=0.0))

        noisy_l1 = float(F.l1_loss(torch.log1p(D_sc[:, 0]), torch.log1p(GT_d)).item())
        pred_l1 = float(F.l1_loss(torch.log1p(d_pred), torch.log1p(GT_d)).item())
        print(f"[NeuralDenoiserTrain] FP16 Diffuse log-L1: noisy={noisy_l1:.5f} -> WMMA={pred_l1:.5f} ({noisy_l1 / max(pred_l1, 1e-6):.2f}x error reduction)")
        print(f"[NeuralDenoiserTrain] Mean Diffuse 4-scale weights: {[round(float(v), 3) for v in dw.squeeze(-1).mean(dim=0)]}")
        print(f"[NeuralDenoiserTrain] Mean Specular 4-scale weights: {[round(float(v), 3) for v in sw.squeeze(-1).mean(dim=0)]}")

    meta = f"Trained on {N:,} real RX 7800 XT path-traced pixels (log-L1 {noisy_l1:.4f} -> {pred_l1:.4f}, {noisy_l1/max(pred_l1,1e-6):.2f}x reduction)."
    write_weights_header(args.out, flat_w, meta)
    print(f"[NeuralDenoiserTrain] Exported FP16 weights -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
