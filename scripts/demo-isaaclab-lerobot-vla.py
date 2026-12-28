#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Kitless Isaac Lab v3.1.0 + LeRobot Visuomotor Policy (ACT-style) E2E Demo on AMD Radeon Linux.

Runs a 100% real, closed-loop vision-to-action robotics pipeline on AMD Radeon GPUs
(zero NVIDIA GPU, zero Kit, zero privileged object pose given to the learned policy):

  1. `--collect`: Vectorized Franka Panda tabletop pick-and-lift in kitless Isaac Lab
     (Newton MJWarp GPU physics with CUDA Graphs ON + clean-room Vulkan Ray-Query Path Tracer
     camera via `RadeonPathTracerRendererCfg`), exporting verified demonstrations in a
     LeRobot-compatible dataset layout (`meta/info.json`, `meta/episodes.jsonl`,
     `meta/stats.json`, `data/episode_*.npz`).
  2. `--train`: Pure ROCm PyTorch training of a SpatialSoftmax CNN + Action-Chunking
     Transformer (ACT-style) visuomotor policy mapping `(RGB image, 9-DoF joint state)` to
     `K`-step action chunks (`7` arm joint targets + `1` gripper command).
  3. `--eval`: True closed-loop evaluation on held-out random cube poses using ONLY the
     live Vulkan Path Tracer RGB stream and robot proprioception, reporting exact lift
     success rate, latency, and optionally rendering an annotated 720p30 MP4 demo video.

Usage:
    ./scripts/run-isaaclab-radeon.sh demo-vla all --save-video /tmp/isaaclab-lerobot-vla.mp4
    ./scripts/run-isaaclab-radeon.sh demo-vla eval --ckpt /path/to/model.pt --eval-batches 2
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "compat") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "compat"))
if str(REPO_ROOT / "compat" / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "compat" / "python"))

# Workspace geometry: table sits cleanly in front of the Franka base (zero base-collider overlap)
TABLE_TOP_Z = 0.40
ROBOT_BASE_Z = 0.36
CUBE_SIZE = 0.05
CUBE_REST_Z = TABLE_TOP_Z + 0.5 * CUBE_SIZE
LIFT_SUCCESS_DELTA_Z = 0.09  # Cube lifted >= 9 cm above resting tabletop height
EPISODE_STEPS = 80
DEFAULT_IMG_SIZE = 128

# Randomized cube spawn bounds in env-local XY (meters)
CUBE_X_RANGE = (0.38, 0.54)
CUBE_Y_RANGE = (-0.15, 0.15)


@dataclass
class PolicyConfig:
    img_size: int = DEFAULT_IMG_SIZE
    state_dim: int = 9
    action_dim: int = 8  # 7 arm joint targets + 1 gripper open/close target [0.0..0.04]
    chunk_size: int = 16
    d_model: int = 128
    nhead: int = 4
    num_layers: int = 2
    visual_channels: int = 48


# ── Pure PyTorch Visuomotor Action-Chunking Policy (importable without Isaac Lab) ──


class SpatialSoftmax2d(nn.Module):
    """Differentiable 2D spatial keypoint extractor (preserves exact (u, v) object/EE coordinates)."""

    def __init__(self, temperature: float = 0.5) -> None:
        super().__init__()
        self.log_temp = nn.Parameter(torch.tensor(math.log(max(temperature, 1e-3)), dtype=torch.float32))
        self._cached_hw: tuple[int, int] | None = None
        self.register_buffer("_grid_x", torch.empty(0), persistent=False)
        self.register_buffer("_grid_y", torch.empty(0), persistent=False)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        # feat: (B, C, H, W) -> out: (B, 2*C) in [-1, 1]
        b, c, h, w = feat.shape
        if self._cached_hw != (h, w) or self._grid_x.device != feat.device or self._grid_x.dtype != feat.dtype:
            ys = torch.linspace(-1.0, 1.0, h, device=feat.device, dtype=feat.dtype)
            xs = torch.linspace(-1.0, 1.0, w, device=feat.device, dtype=feat.dtype)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            self._grid_x = gx.reshape(1, 1, -1)
            self._grid_y = gy.reshape(1, 1, -1)
            self._cached_hw = (h, w)
        temp = torch.exp(self.log_temp).clamp(0.1, 10.0)
        logits = feat.reshape(b, c, h * w) / temp
        attn = F.softmax(logits, dim=-1)
        coords_x = (attn * self._grid_x).sum(dim=-1)
        coords_y = (attn * self._grid_y).sum(dim=-1)
        return torch.cat([coords_x, coords_y], dim=-1)


class VisuomotorACTPolicy(nn.Module):
    """SpatialSoftmax + 2D Spatial-Token Action-Chunking Transformer policy (ACT-style, ROCm-native)."""

    def __init__(self, cfg: PolicyConfig) -> None:
        super().__init__()
        self.cfg = cfg
        c = cfg.visual_channels
        # Fast MIOpen-friendly stem: 128x128 -> 32x32 -> 16x16
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=7, stride=4, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 96, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
        )
        # Branch A: sharp SpatialSoftmax keypoints on 16x16 feature map
        self.kp_logits = nn.Conv2d(96, c, kernel_size=1, stride=1, padding=0)
        self.spatial_softmax = SpatialSoftmax2d(temperature=0.5)
        self.vis_proj = nn.Sequential(
            nn.Linear(2 * c, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
        )
        # Branch B: 8x8 = 64 2D spatial patch tokens for ACT cross-attention
        self.patch_proj = nn.Conv2d(96, cfg.d_model, kernel_size=3, stride=2, padding=1)
        grid_n = max(1, (cfg.img_size // 16))
        self.patch_pos = nn.Parameter(torch.randn(1, grid_n * grid_n, cfg.d_model) * 0.02)
        self.state_proj = nn.Sequential(
            nn.Linear(cfg.state_dim, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
        )
        self.mask_state_tok = nn.Parameter(torch.randn(1, 1, cfg.d_model) * 0.02)
        self.context_pos = nn.Parameter(torch.randn(1, 2, cfg.d_model) * 0.02)
        self.action_queries = nn.Parameter(torch.randn(1, cfg.chunk_size, cfg.d_model) * 0.02)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            dim_feedforward=cfg.d_model * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=cfg.num_layers)
        self.action_head = nn.Sequential(
            nn.LayerNorm(cfg.d_model),
            nn.Linear(cfg.d_model, cfg.action_dim),
        )

    def forward(
        self, rgb_nchw: torch.Tensor, state_norm: torch.Tensor, state_drop_prob: float = 0.0
    ) -> torch.Tensor:
        # rgb_nchw: (B, 3, H, W) in [0, 1], state_norm: (B, state_dim) -> (B, chunk_size, action_dim)
        b = rgb_nchw.shape[0]
        feat = self.backbone(rgb_nchw)  # (B, 96, 16, 16) for 128x128
        kp = self.spatial_softmax(self.kp_logits(feat))
        vis_tok = self.vis_proj(kp).unsqueeze(1)  # (B, 1, D)
        patches = self.patch_proj(feat).flatten(2).transpose(1, 2)  # (B, 64, D)
        if patches.shape[1] == self.patch_pos.shape[1]:
            patches = patches + self.patch_pos
        st_tok = self.state_proj(state_norm).unsqueeze(1)  # (B, 1, D)
        # Causal-confusion prevention: randomly mask proprioception during training so CNN must localize cube from RGB
        if self.training and state_drop_prob > 0.0:
            drop_mask = (torch.rand((b, 1, 1), device=st_tok.device) < state_drop_prob)
            st_tok = torch.where(drop_mask, self.mask_state_tok.expand(b, -1, -1), st_tok)
        global_toks = torch.cat([vis_tok, st_tok], dim=1) + self.context_pos
        memory = torch.cat([global_toks, patches], dim=1)
        queries = self.action_queries.expand(b, -1, -1)
        dec = self.decoder(queries, memory)
        return self.action_head(dec)


# ── LeRobot-Compatible Dataset Writer & Loader ──


def save_lerobot_dataset(
    out_dir: Path,
    episodes: list[dict[str, np.ndarray]],
    *,
    fps: int = 30,
    task_text: str = "Pick up the red cube from the tabletop and lift it.",
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export demonstrations in a LeRobot-friendly layout (`meta/`, `data/episode_*.npz`)."""
    meta_dir = out_dir / "meta"
    data_dir = out_dir / "data"
    meta_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    all_states = np.concatenate([ep["observation.state"] for ep in episodes], axis=0)
    all_actions = np.concatenate([ep["action"] for ep in episodes], axis=0)
    stats = {
        "observation.state": {
            "mean": all_states.mean(axis=0).tolist(),
            "std": np.maximum(all_states.std(axis=0), 1e-3).tolist(),
            "min": all_states.min(axis=0).tolist(),
            "max": all_states.max(axis=0).tolist(),
        },
        "action": {
            "mean": all_actions.mean(axis=0).tolist(),
            "std": np.maximum(all_actions.std(axis=0), 1e-3).tolist(),
            "min": all_actions.min(axis=0).tolist(),
            "max": all_actions.max(axis=0).tolist(),
        },
    }

    total_frames = 0
    ep_rows: list[dict[str, Any]] = []
    for idx, ep in enumerate(episodes):
        n_steps = int(ep["action"].shape[0])
        total_frames += n_steps
        ep_path = data_dir / f"episode_{idx:06d}.npz"
        np.savez(
            ep_path,
            rgb=ep["observation.images.top"].astype(np.uint8),
            state=ep["observation.state"].astype(np.float32),
            action=ep["action"].astype(np.float32),
            cube_init_xy=ep["cube_init_xy"].astype(np.float32),
            final_cube_z=np.asarray(ep["final_cube_z"], dtype=np.float32),
        )
        ep_rows.append(
            {
                "episode_index": idx,
                "tasks": [task_text],
                "length": n_steps,
                "cube_init_xy": [round(float(x), 4) for x in ep["cube_init_xy"]],
                "final_cube_z": round(float(ep["final_cube_z"]), 4),
            }
        )

    img_shape = list(episodes[0]["observation.images.top"].shape[1:]) if episodes else [DEFAULT_IMG_SIZE, DEFAULT_IMG_SIZE, 3]
    info = {
        "codebase_version": "v2.1-compatible",
        "robot_type": "franka_panda",
        "fps": int(fps),
        "total_episodes": len(episodes),
        "total_frames": total_frames,
        "features": {
            "observation.images.top": {"dtype": "uint8", "shape": img_shape, "names": ["height", "width", "channel"]},
            "observation.state": {"dtype": "float32", "shape": [int(all_states.shape[-1])]},
            "action": {"dtype": "float32", "shape": [int(all_actions.shape[-1])]},
        },
        "tasks": [{"task_index": 0, "task": task_text}],
        "backend": "isaac-radeon-bridge (Kitless Isaac Lab + Newton CUDA Graph + Vulkan Ray-Query Path Tracer)",
    }
    if extra_meta:
        info.update(extra_meta)

    (meta_dir / "info.json").write_text(json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (meta_dir / "stats.json").write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (meta_dir / "tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": task_text}) + "\n", encoding="utf-8"
    )
    (meta_dir / "episodes.jsonl").write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in ep_rows) + "\n", encoding="utf-8"
    )
    return info


def load_lerobot_dataset(dataset_dir: Path) -> tuple[list[dict[str, np.ndarray]], dict[str, Any], dict[str, Any]]:
    info = json.loads((dataset_dir / "meta" / "info.json").read_text(encoding="utf-8"))
    stats = json.loads((dataset_dir / "meta" / "stats.json").read_text(encoding="utf-8"))
    episodes: list[dict[str, np.ndarray]] = []
    for ep_path in sorted((dataset_dir / "data").glob("episode_*.npz")):
        with np.load(ep_path) as d:
            episodes.append(
                {
                    "observation.images.top": d["rgb"].copy(),
                    "observation.state": d["state"].copy(),
                    "action": d["action"].copy(),
                }
            )
    if not episodes:
        raise FileNotFoundError(f"No episode_*.npz files found in {dataset_dir / 'data'}")
    return episodes, info, stats


# ── Training Routine (Pure ROCm PyTorch, GPU-accelerated) ──


def train_visuomotor_policy(
    dataset_dir: Path,
    ckpt_path: Path,
    *,
    epochs: int = 200,
    batch_size: int = 256,
    chunk_size: int = 16,
    lr: float = 1.5e-3,
    seed: int = 42,
    device: str = "cuda:0",
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")

    episodes, info, stats = load_lerobot_dataset(dataset_dir)
    img_h = int(episodes[0]["observation.images.top"].shape[1])
    state_dim = int(episodes[0]["observation.state"].shape[-1])
    action_dim = int(episodes[0]["action"].shape[-1])

    st_mean = np.asarray(stats["observation.state"]["mean"], dtype=np.float32)
    st_std = np.asarray(stats["observation.state"]["std"], dtype=np.float32)
    ac_mean = np.asarray(stats["action"]["mean"], dtype=np.float32)
    ac_std = np.asarray(stats["action"]["std"], dtype=np.float32)

    # Pre-build chunked samples on CPU, then stream directly to ROCm GPU
    rgb_list, st_list, chunk_list, weight_list = [], [], [], []
    for ep in episodes:
        rgb = ep["observation.images.top"]  # (T, H, W, 3) uint8
        st = (ep["observation.state"] - st_mean) / st_std
        ac = (ep["action"] - ac_mean) / ac_std
        t_len = ac.shape[0]
        for t in range(t_len):
            idxs = [min(t + k, t_len - 1) for k in range(chunk_size)]
            rgb_list.append(rgb[t])
            st_list.append(st[t])
            chunk_list.append(ac[idxs])
            # Upweight initial visual-localization & approach steps to prevent state-only causal confusion
            weight_list.append(3.0 if t < 16 else (1.5 if t < 40 else 1.0))

    rgb_all = torch.from_numpy(np.stack(rgb_list, axis=0)).permute(0, 3, 1, 2).contiguous().to(dev)  # (N,3,H,W) uint8
    st_all = torch.from_numpy(np.stack(st_list, axis=0)).to(dev)
    ac_all = torch.from_numpy(np.stack(chunk_list, axis=0)).to(dev)
    w_all = torch.tensor(weight_list, dtype=torch.float32, device=dev)
    n_samples = rgb_all.shape[0]

    cfg = PolicyConfig(img_size=img_h, state_dim=state_dim, action_dim=action_dim, chunk_size=chunk_size)
    model = VisuomotorACTPolicy(cfg).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    t0 = time.perf_counter()
    first_loss = 0.0
    final_loss = 0.0
    use_bf16 = dev.type == "cuda"
    model.train()
    for epoch in range(epochs):
        perm = torch.randperm(n_samples, device=dev)
        ep_loss = 0.0
        n_batches = 0
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            imgs = rgb_all[idx].float() / 255.0
            # Light photometric jitter & tiny sensor noise for closed-loop robustness
            if imgs.shape[0] > 1:
                gain = 1.0 + (torch.rand((imgs.shape[0], 1, 1, 1), device=dev) - 0.5) * 0.08
                imgs = (imgs * gain).clamp_(0.0, 1.0)
            sts = st_all[idx] + torch.randn_like(st_all[idx]) * 0.005
            tgt = ac_all[idx]
            sw = w_all[idx]

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                # Drop state token 35% of the time during training so CNN+SpatialSoftmax must localize cube from RGB
                pred = model(imgs, sts, state_drop_prob=0.35)
                per_sample = F.smooth_l1_loss(pred, tgt, beta=0.05, reduction="none").mean(dim=(1, 2))
                per_grip = F.l1_loss(pred[:, :, -1], tgt[:, :, -1], reduction="none").mean(dim=1)
                loss = ((per_sample + 0.5 * per_grip) * sw).mean() / sw.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item())
            n_batches += 1
        sched.step()
        mean_loss = ep_loss / max(1, n_batches)
        if epoch == 0:
            first_loss = mean_loss
        final_loss = mean_loss
        if epoch in (0, epochs // 4, epochs // 2, (3 * epochs) // 4, epochs - 1):
            print(
                f"[TRAIN] epoch={epoch + 1:3d}/{epochs} loss={mean_loss:.5f} lr={sched.get_last_lr()[0]:.6f}",
                flush=True,
            )

    if dev.type == "cuda":
        torch.cuda.synchronize()
    train_s = time.perf_counter() - t0
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "cfg": asdict(cfg),
            "state_dict": model.state_dict(),
            "stats": stats,
            "info": info,
            "train_metrics": {
                "samples": n_samples,
                "params": n_params,
                "epochs": epochs,
                "first_loss": round(first_loss, 6),
                "final_loss": round(final_loss, 6),
                "train_s": round(train_s, 2),
                "device_name": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
            },
        },
        ckpt_path,
    )
    res = {
        "ckpt_path": str(ckpt_path),
        "samples": n_samples,
        "params": n_params,
        "epochs": epochs,
        "first_loss": round(first_loss, 6),
        "final_loss": round(final_loss, 6),
        "train_s": round(train_s, 2),
        "device_name": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
    }
    print(f"VLA_TRAIN_DONE={json.dumps(res, sort_keys=True)}", flush=True)
    return res


# ── Kitless Isaac Lab Tabletop Franka + Vulkan Path Tracer Environment ──


def _look_at_quat_xyzw_world(eye: tuple[float, float, float], target: tuple[float, float, float]) -> tuple[float, float, float, float]:
    """Compute world-convention camera quaternion (x, y, z, w) with +X forward, +Y left, +Z up."""
    e = np.asarray(eye, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    fwd = t - e
    fwd /= np.linalg.norm(fwd)
    left = np.cross(np.array([0.0, 0.0, 1.0], dtype=np.float64), fwd)
    left /= np.linalg.norm(left)
    up = np.cross(fwd, left)
    r = np.column_stack([fwd, left, up])
    tr = float(np.trace(r))
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        qw = 0.25 * s
        qx = (r[2, 1] - r[1, 2]) / s
        qy = (r[0, 2] - r[2, 0]) / s
        qz = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
        qw = (r[2, 1] - r[1, 2]) / s
        qx = 0.25 * s
        qy = (r[0, 1] + r[1, 0]) / s
        qz = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
        qw = (r[0, 2] - r[2, 0]) / s
        qx = (r[0, 1] + r[1, 0]) / s
        qy = 0.25 * s
        qz = (r[1, 2] + r[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
        qw = (r[1, 0] - r[0, 1]) / s
        qx = (r[0, 2] + r[2, 0]) / s
        qy = (r[1, 2] + r[2, 1]) / s
        qz = 0.25 * s
    return (float(qx), float(qy), float(qz), float(qw))


def _look_at_glsl_zup(
    eye: tuple[float, float, float],
    target: tuple[float, float, float],
    width: int,
    height: int,
    fovy_deg: float = 40.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    e = np.asarray(eye, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    fwd = t - e
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    u = np.cross(right, fwd)
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, 0] = right
    c2w[:3, 1] = u
    c2w[:3, 2] = -fwd
    c2w[:3, 3] = e
    w2c = np.linalg.inv(c2w)
    f = 1.0 / math.tan(math.radians(fovy_deg) * 0.5)
    aspect = float(width) / float(height)
    near, far = 0.05, 100.0
    proj = np.zeros((4, 4), dtype=np.float64)
    proj[0, 0] = f / aspect
    proj[1, 1] = f
    proj[2, 2] = -(far + near) / (far - near)
    proj[2, 3] = -(2.0 * far * near) / (far - near)
    proj[3, 2] = -1.0
    inv_p = np.linalg.inv(proj)
    vp = proj @ w2c
    return (
        np.ascontiguousarray(c2w.T, dtype=np.float32),
        np.ascontiguousarray(inv_p.T, dtype=np.float32),
        np.ascontiguousarray(vp.T, dtype=np.float32),
    )


class FrankaTabletopVlaEnv:
    """Kitless Isaac Lab Franka Panda tabletop pick-and-lift env with Vulkan Path Tracer RGB camera."""

    def __init__(self, num_envs: int = 8, img_size: int = DEFAULT_IMG_SIZE) -> None:
        os.environ["ISAAC_RADEON_RENDERER"] = "pathtracer"
        os.environ.setdefault("ISAAC_RADEON_PT_DENOISER", "neural")
        os.environ.setdefault("ISAAC_RADEON_PT_RADIANCE_CACHE", "1")
        os.environ.setdefault("ISAAC_RADEON_PT_SPP", "2")
        os.environ.setdefault("ISAAC_RADEON_PT_BOUNCES", "4")

        import isaaclab.sim as sim_utils
        from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
        from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from isaaclab.sensors import TiledCameraCfg
        from isaaclab.sim import RigidBodyMaterialCfg, SimulationCfg, SimulationContext
        from isaaclab.utils import clone, configclass, replace
        from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG
        from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg, NewtonShapeCfg
        from isaaclab_radeon_renderer import RadeonPathTracerRendererCfg
        from rpt_primitives import RptLightDesc

        self.num_envs = int(num_envs)
        self.img_size = int(img_size)
        self.device = torch.device("cuda:0")

        # Closer, steeper front-3/4 camera keeping the cube large & unoccluded with zero neighbor envs
        cam_eye = (0.94, -0.30, 0.92)
        cam_tgt = (0.45, 0.00, 0.44)
        cam_quat = _look_at_quat_xyzw_world(cam_eye, cam_tgt)

        robot_cfg = clone(FRANKA_PANDA_HIGH_PD_CFG)
        robot_cfg.spawn.variants = {"Physics": "mujoco", "Colliders": "gripper_only"}
        robot_cfg.init_state.pos = (0.0, 0.0, ROBOT_BASE_Z)
        robot_cfg.init_state.joint_pos = {
            "panda_joint1": 0.0,
            "panda_joint2": -0.35,
            "panda_joint3": 0.0,
            "panda_joint4": -2.15,
            "panda_joint5": 0.0,
            "panda_joint6": 1.80,
            "panda_joint7": 0.785,
            "panda_finger_joint.*": 0.04,
        }
        robot_cfg.actuators = {
            "panda_arm": replace(
                FRANKA_PANDA_HIGH_PD_CFG.actuators["panda_arm"],
                actuator_velocity_limit={"panda_joint[1-4]": 2.175, "panda_joint[5-7]": 2.61},
                stiffness=1600.0,
                damping=80.0,
            ),
            "panda_hand": replace(
                FRANKA_PANDA_HIGH_PD_CFG.actuators["panda_hand"],
                joint_names_expr=["panda_finger_joint1"],
                joint_effort_limit=200.0,
                stiffness=2000.0,
                damping=80.0,
            ),
            "panda_finger2_passive": replace(
                FRANKA_PANDA_HIGH_PD_CFG.actuators["panda_finger2_passive"],
                joint_names_expr=["panda_finger_joint2"],
                joint_effort_limit=200.0,
                stiffness=2000.0,
                damping=80.0,
            ),
        }

        @configclass
        class TabletopSceneCfg(InteractiveSceneCfg):
            ground = AssetBaseCfg(
                prim_path="/World/Ground",
                spawn=sim_utils.GroundPlaneCfg(color=(0.14, 0.17, 0.22)),
            )
            # Table sits strictly in front of x >= 0.22 so it NEVER contacts the robot base at x=0
            table = RigidObjectCfg(
                prim_path="{ENV_REGEX_NS}/Table",
                spawn=sim_utils.CuboidCfg(
                    size=(0.56, 0.76, TABLE_TOP_Z),
                    rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
                    collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                    physics_material=RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.24, 0.27, 0.32), roughness=0.45),
                ),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(0.50, 0.0, 0.5 * TABLE_TOP_Z)),
            )
            # Robot pedestal (purely visual static prim under x=0, zero collider)
            pedestal = AssetBaseCfg(
                prim_path="{ENV_REGEX_NS}/Pedestal",
                spawn=sim_utils.CuboidCfg(
                    size=(0.24, 0.24, ROBOT_BASE_Z),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.16, 0.18, 0.22), roughness=0.35),
                ),
                init_state=AssetBaseCfg.InitialStateCfg(pos=(-0.02, 0.0, 0.5 * ROBOT_BASE_Z)),
            )
            cube = RigidObjectCfg(
                prim_path="{ENV_REGEX_NS}/Cube",
                spawn=sim_utils.CuboidCfg(
                    size=(CUBE_SIZE, CUBE_SIZE, CUBE_SIZE),
                    rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
                    collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                    mass_props=sim_utils.MassCfg(mass=0.08),
                    physics_material=RigidBodyMaterialCfg(static_friction=1.5, dynamic_friction=1.5),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.92, 0.14, 0.12), roughness=0.25),
                ),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(0.46, 0.0, CUBE_REST_Z)),
            )
            robot: ArticulationCfg = replace(robot_cfg, prim_path="{ENV_REGEX_NS}/Robot")
            tiled_camera = TiledCameraCfg(
                prim_path="{ENV_REGEX_NS}/Camera",
                offset=TiledCameraCfg.OffsetCfg(pos=cam_eye, rot=cam_quat, convention="world"),
                data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(focal_length=28.0, horizontal_aperture=20.955),
                width=img_size,
                height=img_size,
                renderer_cfg=RadeonPathTracerRendererCfg(
                    samples_per_frame=4,
                    max_bounces=4,
                    temporal_history=False,
                    denoiser_mode="neural-wmma",
                    upscaler="taau",
                    radiance_cache="on",
                    batch_views=True,
                ),
            )

        sim_cfg = SimulationCfg(
            dt=1.0 / 120.0,
            render_interval=4,
            device="cuda:0",
            physics=NewtonCfg(
                solver_cfg=MJWarpSolverCfg(solver="newton", integrator="implicitfast", use_mujoco_contacts=False),
                collision_cfg=NewtonCollisionPipelineCfg(rigid_contact_max=50000),
                default_shape_cfg=NewtonShapeCfg(),
                num_substeps=2,
                use_cuda_graph=True,
                load_visual_shapes=True,
            ),
        )
        self.sim = SimulationContext(sim_cfg)
        self.scene = InteractiveScene(TabletopSceneCfg(num_envs=self.num_envs, env_spacing=8.0, replicate_physics=True))
        self.sim.reset()

        self.robot = self.scene["robot"]
        self.cube = self.scene["cube"]
        self.camera = self.scene["tiled_camera"]
        self.renderer = self.camera._renderer

        # Balanced studio daylight on the Vulkan Path Tracer
        sun = RptLightDesc()
        d = np.array([0.52, -0.45, 0.72], dtype=np.float32)
        d /= np.linalg.norm(d)
        sun.pos_dir[:] = d.tolist()
        sun.type = 0.0
        sun.color[:] = [1.0, 0.96, 0.91]
        sun.intensity = 2.6
        sun.size_params[:] = [0.05, 0.0, 0.0, 1.0]

        rim = RptLightDesc()
        d2 = np.array([-0.60, 0.55, 0.58], dtype=np.float32)
        d2 /= np.linalg.norm(d2)
        rim.pos_dir[:] = d2.tolist()
        rim.type = 0.0
        rim.color[:] = [0.70, 0.84, 1.0]
        rim.intensity = 0.85
        rim.size_params[:] = [0.12, 0.0, 0.0, 1.0]
        self.renderer.randomize_lighting(dome_tint=(0.16, 0.23, 0.34), lights=[sun, rim])

        # Resolve body & joint indices for DifferentialIK
        self.hand_body_idx = self.robot.find_bodies("panda_hand")[0][0]
        self.left_finger_idx = self.robot.find_bodies("panda_leftfinger")[0][0]
        self.right_finger_idx = self.robot.find_bodies("panda_rightfinger")[0][0]
        self.arm_joint_ids = self.robot.find_joints("panda_joint.*")[0]
        self.finger_joint_ids = self.robot.find_joints("panda_finger_joint.*")[0]
        self.ik = DifferentialIKController(
            DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"),
            num_envs=self.num_envs,
            device="cuda:0",
        )
        # Capture Franka panda_hand straight-down orientation in Newton/Isaac Lab xyzw convention
        self.home_q = self.robot.data.default_joint_pos.torch.clone()
        self.robot.write_joint_state_to_sim_index(position=self.home_q, velocity=torch.zeros_like(self.home_q))
        self.scene.write_data_to_sim()
        self.sim.step(render=False)
        self.scene.update(dt=self.sim.cfg.dt)
        self.down_quat_w = self.robot.data.body_quat_w.torch[:, self.hand_body_idx, :].clone()
        self.env_origins = self.scene.env_origins.clone()
        fl0 = self.robot.data.body_pos_w.torch[:, self.left_finger_idx, :] - self.env_origins
        fr0 = self.robot.data.body_pos_w.torch[:, self.right_finger_idx, :] - self.env_origins
        self.home_pad_w = 0.5 * (fl0 + fr0)
        self.home_pad_w[:, 2] -= 0.036
        self._last_cube_init_xy = torch.zeros((self.num_envs, 2), device=self.device)

    def _set_joint_pos_target(self, q_tgt: torch.Tensor) -> None:
        actuators = getattr(self.robot, "actuators", None)
        tc = getattr(actuators, "target_command", None) if actuators is not None else None
        if tc is not None and hasattr(tc, "set_position_index"):
            tc.set_position_index(value=q_tgt)
        else:
            self.robot.set_joint_position_target(q_tgt)

    def reset_random(self, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        q = self.home_q.clone()
        qd = torch.zeros_like(q)
        self.robot.write_joint_state_to_sim_index(position=q, velocity=qd)
        self._set_joint_pos_target(q)

        cube_xy = np.stack(
            [
                rng.uniform(CUBE_X_RANGE[0], CUBE_X_RANGE[1], size=self.num_envs),
                rng.uniform(CUBE_Y_RANGE[0], CUBE_Y_RANGE[1], size=self.num_envs),
            ],
            axis=-1,
        ).astype(np.float32)
        self._last_cube_init_xy = torch.from_numpy(cube_xy).to(self.device)

        cube_pose = torch.zeros((self.num_envs, 7), device=self.device)
        cube_pose[:, 0] = self.env_origins[:, 0] + self._last_cube_init_xy[:, 0]
        cube_pose[:, 1] = self.env_origins[:, 1] + self._last_cube_init_xy[:, 1]
        cube_pose[:, 2] = self.env_origins[:, 2] + CUBE_REST_Z
        cube_pose[:, 6] = 1.0  # identity quat (x, y, z, w) in Isaac Lab v3.1
        cube_vel = torch.zeros((self.num_envs, 6), device=self.device)
        self.cube.write_root_link_pose_to_sim_index(root_pose=cube_pose)
        self.cube.write_root_com_velocity_to_sim_index(root_velocity=cube_vel)

        for _ in range(6):
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(dt=self.sim.cfg.dt)
        self.sim.render()
        self.camera.update(dt=self.sim.cfg.dt * 4)
        return self.get_obs()

    def get_obs(self) -> tuple[torch.Tensor, torch.Tensor]:
        rgb = self.camera.data.output["rgb"].torch.clone()  # (N, H, W, 3) uint8 on cuda:0
        state = self.robot.data.joint_pos.torch.clone()  # (N, 9) float32 on cuda:0
        return rgb, state

    def cube_pos_local(self) -> torch.Tensor:
        return self.cube.data.root_pos_w.torch - self.env_origins

    def step_action(self, action_8: torch.Tensor, substeps: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply action `(N, 8)` = `[7 arm joint targets, 1 gripper target]` and step physics + render."""
        q_tgt = self.robot.data.joint_pos.torch.clone()
        q_tgt[:, self.arm_joint_ids] = action_8[:, :7]
        grip = action_8[:, 7:8].clamp(0.0, 0.04)
        q_tgt[:, self.finger_joint_ids] = grip.expand(-1, len(self.finger_joint_ids))
        self._set_joint_pos_target(q_tgt)
        for _ in range(substeps):
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(dt=self.sim.cfg.dt)
        self.sim.render()
        self.camera.update(dt=self.sim.cfg.dt * substeps)
        return self.get_obs()

    def compute_expert_action(self, step_idx: int) -> torch.Tensor:
        """Smooth cosine-interpolated DifferentialIK pick-and-lift expert (for data collection ONLY)."""
        c_xy = self._last_cube_init_xy

        # Hover target directly above the cube (11 cm clearance)
        hover_tgt = torch.zeros((self.num_envs, 3), device=self.device)
        hover_tgt[:, 0] = c_xy[:, 0]
        hover_tgt[:, 1] = c_xy[:, 1]
        hover_tgt[:, 2] = CUBE_REST_Z + 0.11

        if step_idx < 24:
            # Phase 1 (0.80 s): smooth S-curve move from home fingertip pose to hover (zero initial snap)
            s = 0.5 - 0.5 * math.cos(math.pi * (step_idx + 1) / 24.0)
            pad_tgt = self.home_pad_w + s * (hover_tgt - self.home_pad_w)
            grip_val = 0.04
        elif step_idx < 42:
            # Phase 2 (0.60 s): smooth cosine descent onto the cube center
            s = 0.5 - 0.5 * math.cos(math.pi * (step_idx - 23) / 18.0)
            pad_tgt = hover_tgt.clone()
            pad_tgt[:, 2] = CUBE_REST_Z + 0.11 * (1.0 - s)
            grip_val = 0.04
        elif step_idx < 50:
            # Phase 3 (0.27 s): crisp pinch close around cube
            pad_tgt = hover_tgt.clone()
            pad_tgt[:, 2] = CUBE_REST_Z
            grip_val = 0.0
        elif step_idx < 72:
            # Phase 4 (0.73 s): smooth cosine lift by +18 cm
            s = 0.5 - 0.5 * math.cos(math.pi * (step_idx - 49) / 22.0)
            pad_tgt = hover_tgt.clone()
            pad_tgt[:, 2] = CUBE_REST_Z + 0.18 * s
            grip_val = 0.0
        else:
            # Phase 5 (0.27 s): steady hold at peak lift
            pad_tgt = hover_tgt.clone()
            pad_tgt[:, 2] = CUBE_REST_Z + 0.18
            grip_val = 0.0

        # Measure live vector from panda_hand link origin to actual fingertip pad center
        hand_w = self.robot.data.body_pos_w.torch[:, self.hand_body_idx, :] - self.env_origins
        fl_w = self.robot.data.body_pos_w.torch[:, self.left_finger_idx, :] - self.env_origins
        fr_w = self.robot.data.body_pos_w.torch[:, self.right_finger_idx, :] - self.env_origins
        pad_w = 0.5 * (fl_w + fr_w)
        pad_w[:, 2] -= 0.036
        pad_offset_w = pad_w - hand_w

        # Transform desired panda_hand target into robot base frame
        base_pos = self.robot.data.root_pos_w.torch - self.env_origins
        tgt_hand_b = (pad_tgt - pad_offset_w) - base_pos
        cmd = torch.cat([tgt_hand_b, self.down_quat_w], dim=-1)
        self.ik.set_command(cmd)

        ee_pos_b = hand_w - base_pos
        ee_quat_b = self.robot.data.body_quat_w.torch[:, self.hand_body_idx, :]
        jac = self.robot.root_physx_view.get_jacobians() if hasattr(self.robot, "root_physx_view") else None
        if jac is not None:
            jac_ee = jac[:, self.hand_body_idx - 1, :, self.arm_joint_ids]
        else:
            jac_all = self.robot.data.body_com_jacobian_w.torch
            jac_ee = jac_all[:, self.hand_body_idx - 1, :, self.arm_joint_ids]
        q_arm = self.robot.data.joint_pos.torch[:, self.arm_joint_ids]
        q_arm_des = self.ik.compute(ee_pos_b, ee_quat_b, jac_ee, q_arm)
        q_arm_des = q_arm + (q_arm_des - q_arm).clamp(-0.22, 0.22)
        grip_t = torch.full((self.num_envs, 1), grip_val, device=self.device)
        return torch.cat([q_arm_des, grip_t], dim=-1)

    def render_hero_frame(self, env_idx: int, width: int = 1280, height: int = 720, az_deg: float = -32.0) -> np.ndarray:
        """Render a crisp 720p showcase view of `env_idx` directly from the live Vulkan Path Tracer."""
        orig = self.env_origins[env_idx].detach().cpu().numpy()
        az = math.radians(az_deg)
        rad = 1.28
        eye = (float(orig[0] + 0.36 + rad * math.cos(az)), float(orig[1] + rad * math.sin(az)), float(orig[2] + 1.06))
        tgt = (float(orig[0] + 0.32), float(orig[1]), float(orig[2] + 0.56))
        inv_v, inv_p, vp = _look_at_glsl_zup(eye, tgt, width, height, fovy_deg=42.0)
        self.renderer._sync_dynamic_transforms()
        out = np.zeros((height, width, 4), dtype=np.uint8)
        ok = self.renderer._lib.rpt_render_frame_aovs(
            self.renderer._engine,
            width,
            height,
            inv_v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            inv_p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            vp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            2,
            4,
            1.0,
            1,
            0,
            0,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            None,
            None,
            None,
            None,
        )
        assert ok != 0, "rpt_render_frame_aovs failed during hero video frame"
        return out[:, :, :3].copy()

    def close(self) -> None:
        from isaaclab.sim import SimulationContext

        self.renderer.close()
        SimulationContext.clear_instance()


# ── End-to-End Stage Runners ──


def collect_demonstrations(
    out_dir: Path,
    *,
    num_envs: int = 8,
    target_episodes: int = 64,
    img_size: int = DEFAULT_IMG_SIZE,
    seed: int = 100,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    env = FrankaTabletopVlaEnv(num_envs=num_envs, img_size=img_size)
    kept: list[dict[str, np.ndarray]] = []
    attempted = 0
    t0 = time.perf_counter()
    try:
        while len(kept) < target_episodes:
            rgb, state = env.reset_random(rng)
            ep_rgb = [[] for _ in range(num_envs)]
            ep_st = [[] for _ in range(num_envs)]
            ep_ac = [[] for _ in range(num_envs)]
            init_xy = env._last_cube_init_xy.detach().cpu().numpy().copy()

            for step in range(EPISODE_STEPS):
                act = env.compute_expert_action(step)
                rgb_cpu = rgb.detach().cpu().numpy()
                st_cpu = state.detach().cpu().numpy()
                ac_cpu = act.detach().cpu().numpy()
                for e in range(num_envs):
                    ep_rgb[e].append(rgb_cpu[e])
                    ep_st[e].append(st_cpu[e])
                    ep_ac[e].append(ac_cpu[e])
                rgb, state = env.step_action(act)

            final_z = env.cube_pos_local()[:, 2].detach().cpu().numpy()
            attempted += num_envs
            batch_ok = 0
            for e in range(num_envs):
                if final_z[e] >= CUBE_REST_Z + LIFT_SUCCESS_DELTA_Z and len(kept) < target_episodes:
                    kept.append(
                        {
                            "observation.images.top": np.stack(ep_rgb[e], axis=0),
                            "observation.state": np.stack(ep_st[e], axis=0),
                            "action": np.stack(ep_ac[e], axis=0),
                            "cube_init_xy": init_xy[e],
                            "final_cube_z": float(final_z[e]),
                        }
                    )
                    batch_ok += 1
            print(
                f"[COLLECT] batch_success={batch_ok}/{num_envs} kept={len(kept)}/{target_episodes} "
                f"mean_final_z={float(final_z.mean()):.3f}m",
                flush=True,
            )
            if attempted >= max(target_episodes * 3, 24) and len(kept) == 0:
                raise RuntimeError(f"Expert failed all {attempted} attempts (final_z={final_z.tolist()})")
    finally:
        env.close()

    elapsed_s = time.perf_counter() - t0
    info = save_lerobot_dataset(
        out_dir,
        kept,
        fps=30,
        extra_meta={
            "expert_success_rate": round(len(kept) / max(1, attempted), 4),
            "collection_wall_s": round(elapsed_s, 2),
        },
    )
    res = {
        "dataset_dir": str(out_dir),
        "episodes": len(kept),
        "attempted": attempted,
        "expert_success_rate": round(len(kept) / max(1, attempted), 4),
        "total_frames": info["total_frames"],
        "wall_s": round(elapsed_s, 2),
    }
    print(f"VLA_COLLECT_DONE={json.dumps(res, sort_keys=True)}", flush=True)
    return res


def _annotate_eval_frame(
    hero_rgb: np.ndarray,
    policy_rgb: np.ndarray,
    *,
    rollout_idx: int,
    rollout_total: int,
    status_text: str,
    lifted: bool,
    infer_ms: float,
) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont

    img = Image.fromarray(hero_rgb)
    # Inset the exact 128x128 policy camera view in top-right (upscaled cleanly)
    pip = Image.fromarray(policy_rgb).resize((240, 240), Image.Resampling.BILINEAR)
    px = img.width - pip.width - 24
    py = 24
    draw = ImageDraw.Draw(img, "RGBA")
    draw.rectangle([px - 3, py - 3, px + pip.width + 3, py + pip.height + 32], fill=(10, 14, 22, 215))
    img.paste(pip, (px, py))
    f_pip = ImageFont.truetype("/usr/share/fonts/TTF/JetBrainsMonoNerdFontMono-Medium.ttf", 14)
    draw.text((px + 8, py + pip.height + 7), "Policy Input (128x128 RGB)", font=f_pip, fill=(210, 224, 245, 255))

    # Minimal bottom-edge editorial caption bar (clean, zero card/pill clutter)
    f_t = ImageFont.truetype("/usr/share/fonts/TTF/DejaVuSans-Bold.ttf", 20)
    f_s = ImageFont.truetype("/usr/share/fonts/TTF/JetBrainsMonoNerdFontMono-Medium.ttf", 14)
    title = f"Isaac Lab v3.1 + LeRobot ACT Policy (RGB-Only Closed-Loop)  |  Rollout {rollout_idx}/{rollout_total} (1.0x Realtime)"
    sub = f"AMD Radeon RX 7800 XT  |  ROCm PyTorch ({infer_ms:.2f} ms) + Vulkan Path Tracer  |  {status_text}"
    bar_h = 68
    y0 = img.height - bar_h
    draw.rectangle([0, y0, img.width, img.height], fill=(8, 11, 18, 200))
    draw.rectangle([0, y0, img.width, y0 + 2], fill=(34, 197, 94, 240) if lifted else (237, 28, 36, 240))
    draw.text((24, y0 + 11), title, font=f_t, fill=(246, 249, 255, 255))
    draw.text((24, y0 + 40), sub, font=f_s, fill=(182, 198, 222, 255))
    return np.asarray(img, dtype=np.uint8)


def evaluate_closed_loop(
    ckpt_path: Path,
    *,
    num_envs: int = 8,
    eval_batches: int = 2,
    exec_horizon: int = 8,
    temporal_ensemble: bool = True,
    ensemble_k: float = 0.05,
    seed: int = 999,
    save_video: Path | None = None,
    save_still: Path | None = None,
) -> dict[str, Any]:
    blob = torch.load(ckpt_path, map_location="cuda:0", weights_only=False)
    cfg = PolicyConfig(**blob["cfg"])
    model = VisuomotorACTPolicy(cfg).to("cuda:0")
    model.load_state_dict(blob["state_dict"])
    model.eval()

    st_mean = torch.tensor(blob["stats"]["observation.state"]["mean"], device="cuda:0", dtype=torch.float32)
    st_std = torch.tensor(blob["stats"]["observation.state"]["std"], device="cuda:0", dtype=torch.float32)
    ac_mean = torch.tensor(blob["stats"]["action"]["mean"], device="cuda:0", dtype=torch.float32)
    ac_std = torch.tensor(blob["stats"]["action"]["std"], device="cuda:0", dtype=torch.float32)

    rng = np.random.default_rng(seed)
    env = FrankaTabletopVlaEnv(num_envs=num_envs, img_size=cfg.img_size)
    ff = None
    if save_video is not None:
        save_video.parent.mkdir(parents=True, exist_ok=True)
        # 30 fps matches the exact 30 Hz physics control rate (120 Hz / 4 substeps = 1.0x real-time)
        ff = subprocess.Popen(
            [
                "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
                "-s", "1280x720", "-pix_fmt", "rgb24", "-r", "30", "-i", "-",
                "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(save_video),
            ],
            stdin=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )

    total_eps = 0
    total_ok = 0
    final_zs: list[float] = []
    infer_ms_list: list[float] = []
    t0 = time.perf_counter()
    saved_still = False
    n_record_batches = min(2, eval_batches)
    try:
        with torch.no_grad():
            # Warmup ROCm hipBLAS/MIOpen kernels once so steady-state latency is measured cleanly
            _w_img = torch.zeros((num_envs, 3, cfg.img_size, cfg.img_size), device="cuda:0")
            _w_st = torch.zeros((num_envs, cfg.state_dim), device="cuda:0")
            for _ in range(3):
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _ = model(_w_img, _w_st)
            torch.cuda.synchronize()

            for b_idx in range(eval_batches):
                rgb, state = env.reset_random(rng)
                chunk = None
                chunk_ptr = 0
                pred_history: list[torch.Tensor] = []
                last_act: torch.Tensor | None = None
                record_this_batch = ff is not None and b_idx < n_record_batches
                last_frame_arr: np.ndarray | None = None

                # Pre-roll 0.40s (12 frames @ 30fps) at initial settled pose so viewer sees random cube spawn clearly
                if record_this_batch and ff is not None and ff.stdin is not None:
                    hero0 = env.render_hero_frame(0, 1280, 720, az_deg=-34.0)
                    pip0 = rgb[0].detach().cpu().numpy()
                    ms_disp = float(np.mean(infer_ms_list[-8:])) if infer_ms_list else 2.5
                    ready_arr = _annotate_eval_frame(
                        hero0,
                        pip0,
                        rollout_idx=b_idx + 1,
                        rollout_total=n_record_batches,
                        status_text="READY",
                        lifted=False,
                        infer_ms=ms_disp,
                    )
                    for k in range(12):
                        if b_idx > 0 and k < 6:
                            alpha = (k + 1) / 6.0
                            ff.stdin.write((ready_arr.astype(np.float32) * alpha).astype(np.uint8).tobytes())
                        else:
                            ff.stdin.write(ready_arr.tobytes())

                for step in range(EPISODE_STEPS):
                    if temporal_ensemble:
                        ti0 = time.perf_counter()
                        imgs = rgb.permute(0, 3, 1, 2).float() / 255.0
                        st_norm = (state - st_mean) / st_std
                        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                            pred_norm = model(imgs, st_norm).float()
                        cur_chunk = pred_norm * ac_std + ac_mean
                        torch.cuda.synchronize()
                        infer_ms_list.append((time.perf_counter() - ti0) * 1000.0)
                        pred_history.append(cur_chunk)
                        # Exponentially weighted temporal ensemble across all chunks covering `step`
                        k_len = cfg.chunk_size
                        start_t = max(0, step - k_len + 1)
                        acts = [pred_history[t_p][:, step - t_p, :] for t_p in range(start_t, step + 1)]
                        ws = torch.tensor(
                            [math.exp(-ensemble_k * (step - t_p)) for t_p in range(start_t, step + 1)],
                            device="cuda:0",
                            dtype=torch.float32,
                        )
                        ws = ws / ws.sum()
                        act = torch.stack(acts, dim=0)
                        act = (act * ws.view(-1, 1, 1)).sum(dim=0)
                    else:
                        if chunk is None or chunk_ptr >= exec_horizon:
                            ti0 = time.perf_counter()
                            imgs = rgb.permute(0, 3, 1, 2).float() / 255.0
                            st_norm = (state - st_mean) / st_std
                            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                                pred_norm = model(imgs, st_norm).float()
                            chunk = pred_norm * ac_std + ac_mean
                            torch.cuda.synchronize()
                            infer_ms_list.append((time.perf_counter() - ti0) * 1000.0)
                            chunk_ptr = 0
                        act = chunk[:, chunk_ptr, :]
                        chunk_ptr += 1

                    last_act = act
                    rgb, state = env.step_action(act)

                    if record_this_batch and ff is not None and ff.stdin is not None:
                        cz0 = float(env.cube_pos_local()[0, 2].item())
                        delta_cm = max(0.0, (cz0 - CUBE_REST_Z) * 100.0)
                        lifted0 = cz0 >= CUBE_REST_Z + LIFT_SUCCESS_DELTA_Z
                        az = -34.0 + 16.0 * (step / max(1, EPISODE_STEPS - 1))
                        hero = env.render_hero_frame(0, 1280, 720, az_deg=az)
                        pip_rgb = rgb[0].detach().cpu().numpy()
                        status = f"LIFTED (+{delta_cm:.1f} cm)" if lifted0 else f"step {step + 1:02d}/{EPISODE_STEPS}"
                        frame_arr = _annotate_eval_frame(
                            hero,
                            pip_rgb,
                            rollout_idx=b_idx + 1,
                            rollout_total=n_record_batches,
                            status_text=status,
                            lifted=lifted0,
                            infer_ms=float(np.mean(infer_ms_list[-16:])),
                        )
                        last_frame_arr = frame_arr
                        ff.stdin.write(frame_arr.tobytes())
                        if save_still is not None and not saved_still and step == EPISODE_STEPS - 2 and lifted0:
                            from PIL import Image

                            save_still.parent.mkdir(parents=True, exist_ok=True)
                            Image.fromarray(frame_arr).save(save_still, optimize=True)
                            saved_still = True

                # Post-roll live physics hold (0.60s = 18 frames @ 30fps) so viewer sees stable lifted grasp
                if record_this_batch and ff is not None and ff.stdin is not None and last_act is not None:
                    for h_i in range(18):
                        rgb, state = env.step_action(last_act)
                        cz0 = float(env.cube_pos_local()[0, 2].item())
                        delta_cm = max(0.0, (cz0 - CUBE_REST_Z) * 100.0)
                        lifted0 = cz0 >= CUBE_REST_Z + LIFT_SUCCESS_DELTA_Z
                        az = -18.0 + 4.0 * ((h_i + 1) / 18.0)
                        hero = env.render_hero_frame(0, 1280, 720, az_deg=az)
                        pip_rgb = rgb[0].detach().cpu().numpy()
                        status = f"LIFTED (+{delta_cm:.1f} cm)" if lifted0 else f"HOLD ({delta_cm:.1f} cm)"
                        frame_arr = _annotate_eval_frame(
                            hero,
                            pip_rgb,
                            rollout_idx=b_idx + 1,
                            rollout_total=n_record_batches,
                            status_text=status,
                            lifted=lifted0,
                            infer_ms=float(np.mean(infer_ms_list[-16:])),
                        )
                        last_frame_arr = frame_arr
                        ff.stdin.write(frame_arr.tobytes())
                    if b_idx + 1 < n_record_batches and last_frame_arr is not None:
                        for k in range(6):
                            alpha = 1.0 - (k + 1) / 6.0
                            ff.stdin.write((last_frame_arr.astype(np.float32) * alpha).astype(np.uint8).tobytes())

                fz = env.cube_pos_local()[:, 2].detach().cpu().numpy()
                ok_batch = int(np.sum(fz >= CUBE_REST_Z + LIFT_SUCCESS_DELTA_Z))
                total_eps += num_envs
                total_ok += ok_batch
                final_zs.extend(float(x) for x in fz)
                print(
                    f"[EVAL] batch={b_idx + 1}/{eval_batches} closed_loop_success={ok_batch}/{num_envs} "
                    f"mean_final_z={float(fz.mean()):.3f}m",
                    flush=True,
                )
    finally:
        if ff is not None:
            if ff.stdin is not None:
                ff.stdin.close()
            ff.wait()
        env.close()

    res = {
        "ckpt_path": str(ckpt_path),
        "held_out_episodes": total_eps,
        "success_count": total_ok,
        "success_rate": round(total_ok / max(1, total_eps), 4),
        "mean_final_cube_z_m": round(float(np.mean(final_zs)), 4),
        "mean_lift_delta_m": round(float(np.mean(final_zs)) - CUBE_REST_Z, 4),
        "policy_infer_ms": round(float(np.mean(infer_ms_list)), 3),
        "wall_s": round(time.perf_counter() - t0, 2),
        "video_path": str(save_video) if save_video else None,
        "still_path": str(save_still) if (save_still and saved_still) else None,
    }
    print(f"VLA_EVAL_DONE={json.dumps(res, sort_keys=True)}", flush=True)
    return res


def export_hf_bundle(
    ckpt_path: Path,
    export_dir: Path,
    *,
    collect_metrics: dict[str, Any] | None = None,
    eval_metrics: dict[str, Any] | None = None,
    repo_id: str | None = None,
    still_path: Path | None = None,
    video_path: Path | None = None,
) -> dict[str, Any]:
    """Export a clean, self-contained Hugging Face Hub model bundle (`model.pt`, `config.json`, `stats.json`, `metrics.json`, `README.md`)."""
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    export_dir.mkdir(parents=True, exist_ok=True)

    dst_ckpt = export_dir / "model.pt"
    if ckpt_path.resolve() != dst_ckpt.resolve():
        shutil.copy2(ckpt_path, dst_ckpt)

    cfg_dict = dict(blob["cfg"])
    cfg_out = {
        "policy_type": "visuomotor_act",
        "robot_type": blob.get("info", {}).get("robot_type", "franka_panda"),
        "framework": "pytorch-rocm",
        "privileged_object_pose_input": False,
        **cfg_dict,
    }
    (export_dir / "config.json").write_text(json.dumps(cfg_out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (export_dir / "stats.json").write_text(json.dumps(blob["stats"], indent=2, sort_keys=True) + "\n", encoding="utf-8")

    train_m = dict(blob.get("train_metrics", {}))
    metrics = {
        "collect": collect_metrics,
        "train": train_m,
        "eval": eval_metrics,
    }
    (export_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    has_preview = False
    if still_path is not None and still_path.is_file():
        shutil.copy2(still_path, export_dir / "preview.png")
        has_preview = True
    has_video = False
    if video_path is not None and video_path.is_file():
        # Hugging Face Robotics repos automatically display `replay.mp4` in the Video Preview widget
        shutil.copy2(video_path, export_dir / "replay.mp4")
        has_video = True

    title = repo_id or "isaac-radeon-franka-act-demo"
    eval_line = ""
    if eval_metrics:
        sr = eval_metrics.get("success_rate", 0.0) * 100.0
        sc = eval_metrics.get("success_count", 0)
        tot = eval_metrics.get("held_out_episodes", 0)
        lift_cm = eval_metrics.get("mean_lift_delta_m", 0.0) * 100.0
        ms = eval_metrics.get("policy_infer_ms", 0.0)
        eval_line = (
            f"- **Held-out RGB-only closed-loop evaluation:** `{sc}/{tot}` (**`{sr:.1f}%`**) lift success, "
            f"mean lift delta `+{lift_cm:.2f} cm`, inference `{ms:.2f} ms` / 8-env batch.\n"
        )
    collect_line = ""
    if collect_metrics:
        collect_line = (
            f"- **Dataset collection:** `{collect_metrics.get('episodes')}/{collect_metrics.get('attempted')}` "
            f"(`{collect_metrics.get('expert_success_rate', 0.0) * 100.0:.1f}%`) expert lifts "
            f"(`{collect_metrics.get('total_frames')}` path-traced frames in `{collect_metrics.get('wall_s')} s`).\n"
        )
    preview_md = "![Closed-loop RGB-only Franka cube lift on AMD Radeon RX 7800 XT](preview.png)\n\n" if has_preview else ""
    video_md = "- **Demo video:** [`replay.mp4`](replay.mp4) (720p30 1.0x real-time closed-loop RGB-only rollout with 128×128 policy input PiP)\n" if has_video else ""

    card = f"""---
license: apache-2.0
library_name: pytorch
tags:
  - robotics
  - isaac-lab
  - lerobot
  - act
  - visuomotor-policy
  - amd
  - rocm
  - vulkan
  - pathtracing
---

# {title}

{preview_md}A compact, closed-loop **Vision-Action (ACT-style) visuomotor policy** for Franka Panda tabletop cube picking and lifting, **collected, trained, and evaluated 100% natively on an AMD Radeon RX 7800 XT (Linux, zero NVIDIA GPU, zero Omniverse Kit)** using [`isaac-radeon-bridge`](https://github.com/nekomario28/isaac-radeon-bridge).

## Honest Scope

- **Single-task RGB-only Visuomotor Policy (`749K` params), not a language-conditioned Foundation VLA:** inputs are strictly `(128×128 Vulkan path-traced RGB, 9-DoF Franka joint positions)` -> `16`-step joint/gripper action chunks (`8` dims). **Zero privileged object pose** is given to the policy during training or closed-loop evaluation.
- Designed as a fast, reproducible single-GPU AMD Radeon consumer benchmark (fits under ~2 GB VRAM and trains in minutes on a 16 GB RX 7800 XT), complementary to multi-billion-parameter URDF-to-GR00T pipelines (e.g. `urdf2vla`) that target 44 GB+ NVIDIA cloud GPUs.

## Architecture & Training Summary

- **Visual encoder:** Stride-4 MIOpen-friendly CNN (`128×128 → 16×16`) feeding both a `SpatialSoftmax2d` keypoint head (`{cfg_dict.get('visual_channels', 48)}` channels) and an `8×8` (`64`-token) 2D spatial patch grid.
- **Policy head:** `{cfg_dict.get('num_layers', 2)}`-layer Action-Chunking Transformer decoder (`d_model={cfg_dict.get('d_model', 128)}`, `nhead={cfg_dict.get('nhead', 4)}`, `chunk_size={cfg_dict.get('chunk_size', 16)}`) trained with `35%` state-token dropout and `3×` early-step weighting to eliminate state-only causal confusion.
- **Parameters:** `{train_m.get('params', 0):,}` · **Device:** `{train_m.get('device_name', 'AMD Radeon RX 7800 XT')}`
- **Training:** `{train_m.get('epochs', 0)}` epochs on `{train_m.get('samples', 0):,}` samples (`bfloat16` AMP, loss `{train_m.get('first_loss', 0.0):.4f} → {train_m.get('final_loss', 0.0):.4f}`, `{train_m.get('train_s', 0.0)} s`).
{collect_line}{eval_line}{video_md}
## Files

| File | Description |
|---|---|
| `model.pt` | PyTorch checkpoint (`cfg`, `state_dict`, normalization `stats`, `train_metrics`) |
| `config.json` | Model & input/output configuration |
| `stats.json` | Normalization mean/std/min/max for `observation.state` and `action` |
| `metrics.json` | Exact measured collect/train/eval JSON receipt |

## Reproduce or Evaluate on AMD Radeon Linux

```bash
git clone https://github.com/nekomario28/isaac-radeon-bridge.git
cd isaac-radeon-bridge
./scripts/run-isaaclab-radeon.sh --bootstrap

# Evaluate this downloaded checkpoint closed-loop on held-out cube poses:
./scripts/run-isaaclab-radeon.sh demo-vla eval --ckpt /path/to/model.pt --eval-batches 2

# Or run the full collect -> train -> eval pipeline from scratch:
./scripts/run-isaaclab-radeon.sh demo-vla all --save-video /tmp/isaaclab-lerobot-vla.mp4
```

## License

Apache-2.0.
"""
    (export_dir / "README.md").write_text(card, encoding="utf-8")
    out = {
        "export_dir": str(export_dir),
        "files": sorted(p.name for p in export_dir.iterdir() if p.is_file()),
        "repo_id": repo_id,
    }
    print(f"VLA_EXPORT_HF_DONE={json.dumps(out, sort_keys=True)}", flush=True)
    return out


def push_hf_bundle(export_dir: Path, repo_id: str) -> str:
    """Upload exported model bundle directory to Hugging Face Hub."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(export_dir),
        commit_message="Upload kitless Isaac Lab v3.1 + LeRobot ACT visuomotor policy (RX 7800 XT)",
    )
    url = f"https://huggingface.co/{repo_id}"
    print(f"VLA_PUSH_HF_DONE={json.dumps({'repo_id': repo_id, 'url': url}, sort_keys=True)}", flush=True)
    return url


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="demo-isaaclab-lerobot-vla",
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument(
        "stage",
        nargs="?",
        choices=("all", "collect", "train", "eval", "export-hf"),
        default=None,
        help="Optional stage subcommand (equivalent to --all / --collect / --train / --eval)",
    )
    ap.add_argument("--collect", action="store_true", help="Collect LeRobot dataset via kitless Isaac Lab expert")
    ap.add_argument("--train", action="store_true", help="Train ROCm PyTorch ACT-style visuomotor policy")
    ap.add_argument("--eval", action="store_true", help="Run held-out closed-loop RGB-only evaluation")
    ap.add_argument("--all", action="store_true", help="Run collect, train, and eval end-to-end")
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/isaac-radeon-lerobot-vla"), help="Working output directory")
    ap.add_argument("--ckpt", type=Path, default=None, help="Explicit checkpoint path (defaults to <out-dir>/policy_act_rocm.pt)")
    ap.add_argument("--num-envs", type=int, default=8, help="Parallel vectorized Isaac Lab environments")
    ap.add_argument("--episodes", type=int, default=128, help="Target verified expert episodes to collect")
    ap.add_argument("--epochs", type=int, default=160, help="ROCm PyTorch training epochs")
    ap.add_argument("--batch-size", type=int, default=256, help="Training mini-batch size")
    ap.add_argument("--chunk-size", type=int, default=16, help="ACT predicted action chunk length")
    ap.add_argument("--exec-horizon", type=int, default=8, help="Open-loop chunk steps when --no-temporal-ensemble is set")
    ap.add_argument(
        "--no-temporal-ensemble",
        action="store_true",
        help="Disable per-step ACT temporal ensembling and execute fixed --exec-horizon chunks",
    )
    ap.add_argument("--lr", type=float, default=1.5e-3, help="Peak AdamW learning rate")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for training (collect uses seed+58, eval seed+957)")
    ap.add_argument("--device", type=str, default="cuda:0", help="PyTorch training device")
    ap.add_argument("--eval-batches", type=int, default=2, help="Number of held-out evaluation batches (x num-envs)")
    ap.add_argument("--img-size", type=int, default=DEFAULT_IMG_SIZE, help="Square RGB camera input resolution")
    ap.add_argument("--save-video", type=Path, default=None, help="Optional 720p24 MP4 output path for closed-loop eval")
    ap.add_argument("--save-still", type=Path, default=None, help="Optional PNG still output path for closed-loop eval")
    ap.add_argument("--export-hf-dir", type=Path, default=None, help="Export Hugging Face model bundle to this directory")
    ap.add_argument("--push-to-hub", type=str, default=None, help="Upload exported bundle to Hugging Face repo_id (e.g. user/repo)")
    ap.add_argument("--json-out", type=Path, default=None, help="Write structured run summary JSON to this path")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = _build_arg_parser()
    args = ap.parse_args(argv)

    run_collect = args.collect or args.stage == "collect"
    run_train = args.train or args.stage == "train"
    run_eval = args.eval or args.stage == "eval"
    run_export = args.export_hf_dir is not None or args.push_to_hub is not None or args.stage == "export-hf"
    run_all = args.all or args.stage == "all"
    if not (run_collect or run_train or run_eval or run_export or run_all):
        run_all = True

    dataset_dir = args.out_dir / "dataset_lerobot"
    ckpt_path = args.ckpt if args.ckpt is not None else (args.out_dir / "policy_act_rocm.pt")
    summary: dict[str, Any] = {}

    if run_all or run_collect:
        summary["collect"] = collect_demonstrations(
            dataset_dir,
            num_envs=args.num_envs,
            target_episodes=args.episodes,
            img_size=args.img_size,
            seed=args.seed + 58,
        )
    if run_all or run_train:
        summary["train"] = train_visuomotor_policy(
            dataset_dir,
            ckpt_path,
            epochs=args.epochs,
            batch_size=args.batch_size,
            chunk_size=args.chunk_size,
            lr=args.lr,
            seed=args.seed,
            device=args.device,
        )
    if run_all or run_eval:
        summary["eval"] = evaluate_closed_loop(
            ckpt_path,
            num_envs=args.num_envs,
            eval_batches=args.eval_batches,
            exec_horizon=args.exec_horizon,
            temporal_ensemble=not args.no_temporal_ensemble,
            seed=args.seed + 957,
            save_video=args.save_video,
            save_still=args.save_still,
        )
    if run_export:
        export_dir = args.export_hf_dir if args.export_hf_dir is not None else (args.out_dir / "hf_bundle")
        summary["export_hf"] = export_hf_bundle(
            ckpt_path,
            export_dir,
            collect_metrics=summary.get("collect"),
            eval_metrics=summary.get("eval"),
            repo_id=args.push_to_hub,
            still_path=args.save_still,
            video_path=args.save_video,
        )
        if args.push_to_hub:
            summary["hf_url"] = push_hf_bundle(export_dir, args.push_to_hub)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"ISAACLAB_LEROBOT_VLA_SUMMARY={json.dumps(summary, sort_keys=True)}", flush=True)
    if "eval" in summary and summary["eval"]["success_rate"] < 0.5:
        print(f"WARN: closed-loop success rate below 50%: {summary['eval']['success_rate']}", file=sys.stderr)
        return 1
    print("ISAACLAB_LEROBOT_VLA_VERIFY=PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
