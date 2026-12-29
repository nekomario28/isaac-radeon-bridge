# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Hugging Face Hub export & upload helpers for ACT and SmolVLA checkpoints."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import torch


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
    """Export a clean, self-contained Hugging Face Hub model bundle (builtin ACT `.pt` or LeRobot SmolVLA dir)."""
    export_dir.mkdir(parents=True, exist_ok=True)
    is_smolvla = ckpt_path.is_dir() and (ckpt_path / "config.json").is_file()

    if is_smolvla:
        if ckpt_path.resolve() != export_dir.resolve():
            for item in ckpt_path.iterdir():
                dst = export_dir / item.name
                if item.is_dir():
                    shutil.copytree(item, dst, dirs_exist_ok=True)
                else:
                    shutil.copy2(item, dst)
        tm_path = ckpt_path / "train_metrics.json"
        train_m = json.loads(tm_path.read_text(encoding="utf-8")) if tm_path.is_file() else {}
        cfg_dict = json.loads((ckpt_path / "config.json").read_text(encoding="utf-8"))
    else:
        blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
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
        shutil.copy2(video_path, export_dir / "replay.mp4")
        has_video = True

    title = repo_id or ("isaac-radeon-franka-smolvla-demo" if is_smolvla else "isaac-radeon-franka-act-demo")
    eval_line = ""
    if eval_metrics:
        sr = eval_metrics.get("success_rate", 0.0) * 100.0
        sc = eval_metrics.get("success_count", 0)
        tot = eval_metrics.get("held_out_episodes", 0)
        lift_cm = eval_metrics.get("mean_lift_delta_m", 0.0) * 100.0
        ms = eval_metrics.get("policy_infer_ms", 0.0)
        vid_suffix = " ([`replay.mp4`](replay.mp4))" if has_video else ""
        eval_line = (
            f"- **Closed-loop eval (held-out poses):** `{sc}/{tot}` (**`{sr:.1f}%`**), "
            f"mean lift `+{lift_cm:.2f} cm`, `{ms:.2f} ms` / 8-env step{vid_suffix}.\n"
        )
    collect_line = ""
    if collect_metrics:
        collect_line = (
            f"- **Collection:** `{collect_metrics.get('episodes')}/{collect_metrics.get('attempted')}` "
            f"(`{collect_metrics.get('expert_success_rate', 0.0) * 100.0:.1f}%`) lifts "
            f"(`{collect_metrics.get('total_frames', 0):,}` frames, `{collect_metrics.get('wall_s')} s`).\n"
        )
    preview_md = "![Closed-loop Franka cube lift on AMD Radeon RX 7800 XT](preview.png)\n\n" if has_preview else ""
    media_row = (
        "| `replay.mp4` / `preview.png` | 720p30 1.0x real-time closed-loop rollout |\n"
        if (has_video or has_preview)
        else ""
    )

    if is_smolvla:
        cam_desc = "top + wrist 128×128 RGB" if train_m.get("use_wrist_cam") else "top 128×128 RGB"
        card = f"""---
license: apache-2.0
library_name: lerobot
base_model: {train_m.get('pretrained_base', 'lerobot/smolvla_base')}
tags:
  - robotics
  - lerobot
  - smolvla
  - vla
  - isaac-lab
  - amd
  - rocm
  - vulkan
  - pathtracing
---

# {title}

{preview_md}Closed-loop **LeRobot SmolVLA** (`{train_m.get('total_params', 0):,}` params, `{train_m.get('trainable_params', 0):,}` trained action-expert params) fine-tuned from `{train_m.get('pretrained_base', 'lerobot/smolvla_base')}` and evaluated natively on **{train_m.get('device_name', 'AMD Radeon RX 7800 XT')}** (Linux, kitless Isaac Lab v3.1 + Vulkan Ray-Query Path Tracer + ROCm PyTorch) via [`isaac-radeon-bridge`](https://github.com/nekomario28/isaac-radeon-bridge).

## Summary

- **Inputs / Output:** `({cam_desc}, 9-DoF joint positions, task prompt)` → `{train_m.get('chunk_size', 20)}`-step flow-matching action chunks (`8` dims). Zero privileged object pose.
{collect_line}- **Fine-tuning:** `{train_m.get('train_steps', 0)}` steps (`bs={train_m.get('batch_size', 16)}`, `bfloat16` AMP, peak VRAM `{train_m.get('peak_vram_gb', 0.0)} GB`, loss `{train_m.get('first_loss', 0.0):.4f} → {train_m.get('final_loss', 0.0):.4f}`, `{train_m.get('train_s', 0.0)} s`).
{eval_line}
## Usage

```bash
git clone https://github.com/nekomario28/isaac-radeon-bridge.git
cd isaac-radeon-bridge
./scripts/run-isaaclab-radeon.sh --bootstrap
./scripts/run-isaaclab-radeon.sh --bootstrap-lerobot

./scripts/run-isaaclab-radeon.sh demo-vla all --policy smolvla --wrist-cam --save-video /tmp/smolvla-radeon.mp4
```

## License

Apache-2.0
"""
    else:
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

{preview_md}Closed-loop **ACT-style visuomotor policy** (`{train_m.get('params', 0):,}` params) for Franka Panda tabletop pick-and-lift, collected, trained, and evaluated natively on **{train_m.get('device_name', 'AMD Radeon RX 7800 XT')}** (Linux, kitless Isaac Lab v3.1 + Vulkan Ray-Query Path Tracer + ROCm PyTorch) via [`isaac-radeon-bridge`](https://github.com/nekomario28/isaac-radeon-bridge).

## Summary

- **Inputs / Output:** `({cfg_dict.get('img_size', 128)}×{cfg_dict.get('img_size', 128)} RGB, {cfg_dict.get('state_dim', 9)}-DoF joint positions)` → `{cfg_dict.get('chunk_size', 16)}`-step action chunks (`{cfg_dict.get('action_dim', 8)}` dims). No language input, no privileged object pose.
- **Model:** Stride-4 CNN + `SpatialSoftmax2d` (`{cfg_dict.get('visual_channels', 48)}` ch) + `8×8` spatial patch tokens + `{cfg_dict.get('num_layers', 2)}`-layer Transformer decoder (`d_model={cfg_dict.get('d_model', 128)}`, `nhead={cfg_dict.get('nhead', 4)}`), trained with `35%` state-token dropout.
{collect_line}- **Training:** `{train_m.get('epochs', 0)}` epochs on `{train_m.get('samples', 0):,}` samples (`bfloat16` AMP, loss `{train_m.get('first_loss', 0.0):.4f} → {train_m.get('final_loss', 0.0):.4f}`, `{train_m.get('train_s', 0.0)} s`).
{eval_line}
## Files

| File | Description |
|---|---|
| `model.pt` | Checkpoint (`cfg`, `state_dict`, `stats`, `train_metrics`) |
| `config.json` / `stats.json` / `metrics.json` | Model config, normalization stats, and run metrics |
{media_row}
## Usage

```bash
git clone https://github.com/nekomario28/isaac-radeon-bridge.git
cd isaac-radeon-bridge
./scripts/run-isaaclab-radeon.sh --bootstrap

# Evaluate this checkpoint closed-loop:
./scripts/run-isaaclab-radeon.sh demo-vla eval --ckpt /path/to/model.pt --eval-batches 2

# Or collect -> train -> eval from scratch:
./scripts/run-isaaclab-radeon.sh demo-vla all --save-video /tmp/isaaclab-lerobot-vla.mp4
```

## License

Apache-2.0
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
        commit_message="Upload kitless Isaac Lab v3.1 + LeRobot visuomotor policy (RX 7800 XT)",
    )
    url = f"https://huggingface.co/{repo_id}"
    print(f"VLA_PUSH_HF_DONE={json.dumps({'repo_id': repo_id, 'url': url}, sort_keys=True)}", flush=True)
    return url
