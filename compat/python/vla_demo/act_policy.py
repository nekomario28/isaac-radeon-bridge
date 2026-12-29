# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure PyTorch ROCm-native SpatialSoftmax + ACT visuomotor policy and trainer."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .dataset_io import DEFAULT_IMG_SIZE, load_lerobot_dataset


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
    use_wrist_cam: bool = False


class SpatialSoftmax2d(nn.Module):
    """Differentiable 2D spatial keypoint extractor (preserves exact (u, v) object/EE coordinates)."""

    def __init__(self, temperature: float = 0.5) -> None:
        super().__init__()
        self.log_temp = nn.Parameter(torch.tensor(math.log(max(temperature, 1e-3)), dtype=torch.float32))
        self._cached_hw: tuple[int, int] | None = None
        self.register_buffer("_grid_x", torch.empty(0), persistent=False)
        self.register_buffer("_grid_y", torch.empty(0), persistent=False)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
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
        self.kp_logits = nn.Conv2d(96, c, kernel_size=1, stride=1, padding=0)
        self.spatial_softmax = SpatialSoftmax2d(temperature=0.5)
        self.vis_proj = nn.Sequential(
            nn.Linear(2 * c, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
        )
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
        if cfg.use_wrist_cam:
            self.wrist_cam_emb = nn.Parameter(torch.randn(1, 1, cfg.d_model) * 0.02)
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

    def _encode_view(self, rgb_nchw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.backbone(rgb_nchw)
        kp = self.spatial_softmax(self.kp_logits(feat))
        vis_tok = self.vis_proj(kp).unsqueeze(1)
        patches = self.patch_proj(feat).flatten(2).transpose(1, 2)
        if patches.shape[1] == self.patch_pos.shape[1]:
            patches = patches + self.patch_pos
        return vis_tok, patches

    def forward(
        self,
        rgb_nchw: torch.Tensor,
        state_norm: torch.Tensor,
        state_drop_prob: float = 0.0,
        wrist_nchw: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b = rgb_nchw.shape[0]
        vis_tok, patches = self._encode_view(rgb_nchw)
        st_tok = self.state_proj(state_norm).unsqueeze(1)
        if self.training and state_drop_prob > 0.0:
            drop_mask = torch.rand((b, 1, 1), device=st_tok.device) < state_drop_prob
            st_tok = torch.where(drop_mask, self.mask_state_tok.expand(b, -1, -1), st_tok)
        global_toks = torch.cat([vis_tok, st_tok], dim=1) + self.context_pos
        mem_parts = [global_toks, patches]
        if self.cfg.use_wrist_cam and wrist_nchw is not None:
            w_vis, w_patches = self._encode_view(wrist_nchw)
            mem_parts.extend([w_vis + self.wrist_cam_emb, w_patches + self.wrist_cam_emb])
        memory = torch.cat(mem_parts, dim=1)
        queries = self.action_queries.expand(b, -1, -1)
        dec = self.decoder(queries, memory)
        return self.action_head(dec)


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
    use_wrist_cam = "observation.images.wrist" in episodes[0]

    st_mean = np.asarray(stats["observation.state"]["mean"], dtype=np.float32)
    st_std = np.asarray(stats["observation.state"]["std"], dtype=np.float32)
    ac_mean = np.asarray(stats["action"]["mean"], dtype=np.float32)
    ac_std = np.asarray(stats["action"]["std"], dtype=np.float32)

    rgb_list, wrist_list, st_list, chunk_list, weight_list = [], [], [], [], []
    for ep in episodes:
        rgb = ep["observation.images.top"]
        wrist = ep["observation.images.wrist"] if use_wrist_cam else None
        st = (ep["observation.state"] - st_mean) / st_std
        ac = (ep["action"] - ac_mean) / ac_std
        t_len = ac.shape[0]
        for t in range(t_len):
            idxs = [min(t + k, t_len - 1) for k in range(chunk_size)]
            rgb_list.append(rgb[t])
            if wrist is not None:
                wrist_list.append(wrist[t])
            st_list.append(st[t])
            chunk_list.append(ac[idxs])
            weight_list.append(3.0 if t < 16 else (1.5 if t < 40 else 1.0))

    rgb_all = torch.from_numpy(np.stack(rgb_list, axis=0)).permute(0, 3, 1, 2).contiguous().to(dev)
    wrist_all = (
        torch.from_numpy(np.stack(wrist_list, axis=0)).permute(0, 3, 1, 2).contiguous().to(dev)
        if use_wrist_cam
        else None
    )
    st_all = torch.from_numpy(np.stack(st_list, axis=0)).to(dev)
    ac_all = torch.from_numpy(np.stack(chunk_list, axis=0)).to(dev)
    w_all = torch.tensor(weight_list, dtype=torch.float32, device=dev)
    n_samples = rgb_all.shape[0]

    cfg = PolicyConfig(
        img_size=img_h,
        state_dim=state_dim,
        action_dim=action_dim,
        chunk_size=chunk_size,
        use_wrist_cam=use_wrist_cam,
    )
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
            w_imgs = wrist_all[idx].float() / 255.0 if wrist_all is not None else None
            if imgs.shape[0] > 1:
                gain = 1.0 + (torch.rand((imgs.shape[0], 1, 1, 1), device=dev) - 0.5) * 0.08
                imgs = (imgs * gain).clamp_(0.0, 1.0)
                if w_imgs is not None:
                    w_imgs = (w_imgs * gain).clamp_(0.0, 1.0)
            sts = st_all[idx] + torch.randn_like(st_all[idx]) * 0.005
            tgt = ac_all[idx]
            sw = w_all[idx]

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                pred = model(imgs, sts, state_drop_prob=0.35, wrist_nchw=w_imgs)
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
