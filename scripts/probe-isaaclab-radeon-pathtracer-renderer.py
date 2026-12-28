#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Live RX 7800 XT verification of native kitless `RadeonPathTracerRenderer` in Isaac Lab v3.0.0.

Verifies:
  1. Transparent `ISAAC_RADEON_RENDERER=pathtracer` hook routes unmodified
     `Isaac-Cartpole-Camera-Direct` to `RadeonPathTracerRendererCfg` (100% kitless).
  2. Multi-env (`num_envs=4`) stepping with active actions updates TLAS transforms
     with ZERO BLAS rebuilds and produces real-time dynamic path-traced RGB frames on `cuda:0`.
  3. Multi-AOV capture (`rgb`, `depth`, `normals`, `albedo`, `instance_id_segmentation_fast`)
     at 384x384 delivers valid Vulkan -> HIP zero-copy tensors on `cuda:0` and exports
     a 2x2 showcase PNG for visual inspection.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def _colorize_depth(depth_hw: np.ndarray) -> np.ndarray:
    d = depth_hw.astype(np.float32)
    valid = (d > 1e-4) & np.isfinite(d)
    if not np.any(valid):
        return np.zeros((*d.shape, 3), dtype=np.uint8)
    lo = float(np.percentile(d[valid], 2))
    hi = float(np.percentile(d[valid], 98))
    span = max(hi - lo, 1e-3)
    t = np.clip(1.0 - (d - lo) / span, 0.0, 1.0)
    # Turbo-like colormap for high visual contrast
    r = np.clip(1.5 - np.abs(4.0 * t - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * t - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * t - 1.0), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    rgb[~valid] = 0.05
    return (rgb * 255.0 + 0.5).astype(np.uint8)


def _colorize_ids(ids_hw: np.ndarray) -> np.ndarray:
    ids = ids_hw.astype(np.int64)
    out = np.zeros((*ids.shape, 3), dtype=np.uint8)
    valid = ids >= 0
    if np.any(valid):
        h = (ids[valid] * 2654435761) & 0xFFFFFFFF
        r = ((h >> 0) & 0xFF).astype(np.uint8)
        g = ((h >> 8) & 0xFF).astype(np.uint8)
        b = ((h >> 16) & 0xFF).astype(np.uint8)
        # Keep colors bright & legible
        out[valid, 0] = (r // 2 + 96).astype(np.uint8)
        out[valid, 1] = (g // 2 + 96).astype(np.uint8)
        out[valid, 2] = (b // 2 + 96).astype(np.uint8)
    return out


def _annotate(img: Image.Image, text: str) -> Image.Image:
    draw = ImageDraw.Draw(img)
    draw.rectangle([(6, 6), (min(img.width - 6, 8 + len(text) * 7), 26)], fill=(12, 16, 24))
    draw.text((12, 10), text, fill=(240, 246, 255))
    return img


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-png", default="/tmp/isaaclab_radeon_pt_renderer.png")
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args()

    # Force sitecustomize hook to select our native kitless Vulkan Path Tracer.
    os.environ["ISAAC_RADEON_RENDERER"] = "pathtracer"
    os.environ.setdefault("ISAAC_RADEON_PT_SPP", "2")
    os.environ.setdefault("ISAAC_RADEON_PT_BOUNCES", "4")

    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    import torch
    from isaaclab.sim import SimulationContext
    from isaaclab.utils.backend_utils import get_default_renderer_cfg
    from isaaclab_tasks.utils import parse_env_cfg

    default_cfg = get_default_renderer_cfg()
    assert default_cfg.renderer_type == "radeon_pathtracer", f"Unexpected default renderer: {default_cfg}"
    assert default_cfg.launcher_type is None, f"Expected kitless launcher_type=None, got {default_cfg.launcher_type}"

    t0 = time.perf_counter()
    # Part 1: Unmodified Isaac-Cartpole-Camera-Direct via gymnasium (100% kitless!)
    env_cfg = parse_env_cfg("Isaac-Cartpole-Camera-Direct", device="cuda:0", num_envs=args.num_envs)
    env_cfg.sim.physics.use_cuda_graph = True
    env_cfg.scene.tiled_camera.width = 160
    env_cfg.scene.tiled_camera.height = 160

    kit_used = "omni.kit.app" in sys.modules
    env = gym.make("Isaac-Cartpole-Camera-Direct", cfg=env_cfg)
    obs, _ = env.reset()
    t_startup = time.perf_counter() - t0
    kit_used = kit_used or ("omni.kit.app" in sys.modules)

    unwrapped = env.unwrapped
    cam = unwrapped.scene["tiled_camera"]
    renderer = cam._renderer
    assert renderer.cfg.renderer_type == "radeon_pathtracer"

    first_rgb = cam.data.output["rgb"].torch.clone()
    assert str(first_rgb.device).startswith("cuda"), f"Expected CUDA tensor, got {first_rgb.device}"
    assert tuple(first_rgb.shape) == (args.num_envs, 160, 160, 3), first_rgb.shape
    stats_start = renderer.last_render_stats
    blas_start = int(stats_start.get("blas_builds", 0))

    t_step0 = time.perf_counter()
    for step in range(args.steps):
        # Push cart monotonically to guarantee deterministic pole swing & cart travel.
        act = torch.full((args.num_envs, 1), 1.0, device=unwrapped.device)
        obs, rew, term, trunc, _info = env.step(act)
    torch.cuda.synchronize()
    step_dt = time.perf_counter() - t_step0

    last_rgb = cam.data.output["rgb"].torch.clone()
    stats_end = renderer.last_render_stats
    blas_end = int(stats_end.get("blas_builds", 0))
    tlas_end = int(stats_end.get("tlas_updates", 0))

    rgb_mean = float(last_rgb.float().mean().item())
    rgb_std = float(last_rgb.float().std().item())
    diff_abs = (last_rgb.float() - first_rgb.float()).abs()
    motion_l1 = float(diff_abs.mean().item())
    changed_pixels = int((diff_abs.max(dim=-1).values > 8.0).sum().item())
    env_fps = (args.steps * args.num_envs) / max(step_dt, 1e-6)

    env.close()
    SimulationContext.clear_instance()

    # Part 2: High-res 384x384 multi-AOV capture (rgb, depth, normals, albedo, instance_id_segmentation_fast)
    from compat.isaaclab_radeon_renderer import RadeonPathTracerRendererCfg
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.scene import InteractiveScene
    from isaaclab.sensors import CameraCfg
    import isaaclab.sim as sim_utils

    p2_cfg = parse_env_cfg("Isaac-Cartpole-Camera-Direct", device="cuda:0", num_envs=1)
    sim = SimulationContext(p2_cfg.sim)
    scene_cfg = p2_cfg.scene
    scene_cfg.ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(color=(0.24, 0.27, 0.32)),
    )
    # Angled 3/4 view looking from (-3.4, -2.2, 2.75) toward cartpole center (0.0, 0.0, 1.65)
    eye = np.array([-3.4, -2.2, 2.75], dtype=np.float64)
    target = np.array([0.0, 0.0, 1.65], dtype=np.float64)
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    left = np.cross(up_ref, fwd)
    left /= np.linalg.norm(left)
    up = np.cross(fwd, left)
    # World camera convention: +X = forward, +Y = left, +Z = up
    rot_m = np.column_stack([fwd, left, up])
    tr = np.trace(rot_m)
    s_q = 2.0 * np.sqrt(max(tr + 1.0, 1e-8))
    qw = 0.25 * s_q
    qx = (rot_m[2, 1] - rot_m[1, 2]) / s_q
    qy = (rot_m[0, 2] - rot_m[2, 0]) / s_q
    qz = (rot_m[1, 0] - rot_m[0, 1]) / s_q
    # CameraCfg.OffsetCfg in Isaac Lab v3 uses (x, y, z, w) quaternion order.
    scene_cfg.tiled_camera.offset = CameraCfg.OffsetCfg(
        pos=tuple(float(v) for v in eye),
        rot=(float(qx), float(qy), float(qz), float(qw)),
        convention="world",
    )
    scene_cfg.tiled_camera.spawn.clipping_range = (0.1, 100.0)
    scene_cfg.tiled_camera.width = 384
    scene_cfg.tiled_camera.height = 384
    scene_cfg.tiled_camera.data_types = [
        "rgb",
        "depth",
        "normals",
        "albedo",
        "instance_id_segmentation_fast",
    ]
    scene_cfg.tiled_camera.renderer_cfg = RadeonPathTracerRendererCfg(
        samples_per_frame=8,
        max_bounces=4,
        enable_denoise=True,
        exposure=1.0,
    )
    scene = InteractiveScene(scene_cfg)
    sim.reset()
    cartpole = scene["cartpole"]
    # Tilt pole to 28 deg and offset cart so path-traced perspective, shadow, and motion are crisp.
    q_init = torch.tensor([[0.35, 0.48]], device=sim.device)
    qd_init = torch.tensor([[0.5, 0.8]], device=sim.device)
    if hasattr(cartpole, "write_joint_state_to_sim_index"):
        cartpole.write_joint_state_to_sim_index(position=q_init, velocity=qd_init)
    else:
        cartpole.write_joint_state_to_sim(q_init, qd_init)
    for _ in range(10):
        scene.write_data_to_sim()
        sim.step()
        scene.update(dt=sim.get_physics_dt())

    cam2 = scene["tiled_camera"]
    rgb_img = cam2.data.output["rgb"].torch[0].detach().cpu().numpy()
    depth_img = cam2.data.output["depth"].torch[0, :, :, 0].detach().cpu().numpy()
    normals_img = cam2.data.output["normals"].torch[0].detach().cpu().numpy()
    albedo_img = cam2.data.output["albedo"].torch[0, :, :, :3].detach().cpu().numpy()
    ids_img = cam2.data.output["instance_id_segmentation_fast"].torch[0, :, :, 0].detach().cpu().numpy()

    # Validate AOV physics/math sanity.
    valid_d = depth_img[(depth_img > 1e-3) & np.isfinite(depth_img)]
    n_len = np.linalg.norm(normals_img, axis=-1)
    geom_mask = (depth_img > 1e-3) & (depth_img < 900.0)
    mean_n_len = float(n_len[geom_mask].mean()) if np.any(geom_mask) else 0.0
    unique_ids = [int(x) for x in np.unique(ids_img) if int(x) >= 0]

    # Compose 2x2 showcase PNG: RGB | Depth / Normals | Instance IDs
    w, h = rgb_img.shape[1], rgb_img.shape[0]
    p_rgb = _annotate(Image.fromarray(rgb_img, mode="RGB"), "Radeon Vulkan PT RGB (8 SPP + SVGF)")
    p_depth = _annotate(Image.fromarray(_colorize_depth(depth_img), mode="RGB"), "Zero-Copy Linear Depth [m]")
    n_vis = np.clip(normals_img * 0.5 + 0.5, 0.0, 1.0)
    n_vis[~geom_mask] = 0.06
    p_norm = _annotate(Image.fromarray((n_vis * 255.0 + 0.5).astype(np.uint8), mode="RGB"), "Zero-Copy World Normals")
    p_ids = _annotate(Image.fromarray(_colorize_ids(ids_img), mode="RGB"), f"Zero-Copy Instance IDs ({len(unique_ids)} objs)")

    grid = Image.new("RGB", (w * 2, h * 2), (10, 12, 16))
    grid.paste(p_rgb, (0, 0))
    grid.paste(p_depth, (w, 0))
    grid.paste(p_norm, (0, h))
    grid.paste(p_ids, (w, h))
    out_path = Path(args.out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out_path)

    p2_stats = cam2._renderer.last_render_stats
    SimulationContext.clear_instance()

    checks = {
        "kitless_launch": not kit_used,
        "cuda_output_tensor": True,
        "zero_blas_rebuilds": blas_start >= 1 and blas_end == blas_start,
        "tlas_dynamic_updates": tlas_end >= args.steps,
        "rgb_non_trivial": rgb_mean > 15.0 and rgb_std > 10.0,
        "motion_detected": motion_l1 > 0.1 and changed_pixels >= 100,
        "depth_valid": len(valid_d) > (w * h * 0.15) and 0.5 < float(np.median(valid_d)) < 50.0,
        "normals_unit_length": 0.90 < mean_n_len < 1.05,
        "albedo_non_trivial": float(albedo_img.mean()) > 10.0,
        "multiple_instance_ids": len(unique_ids) >= 3,
    }
    report = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "cartpole_multienv": {
            "num_envs": args.num_envs,
            "resolution": "160x160",
            "steps": args.steps,
            "startup_s": round(t_startup, 3),
            "step_wall_s": round(step_dt, 3),
            "env_steps_per_sec": round(env_fps, 1),
            "blas_builds_start": blas_start,
            "blas_builds_end": blas_end,
            "tlas_updates": tlas_end,
            "rgb_mean": round(rgb_mean, 2),
            "rgb_std": round(rgb_std, 2),
            "motion_l1": round(motion_l1, 3),
            "changed_pixels": changed_pixels,
            "last_render_ms": round(float(stats_end.get("last_render_ms", 0.0)), 3),
        },
        "multi_aov_showcase": {
            "resolution": f"{w}x{h}",
            "depth_median_m": round(float(np.median(valid_d)), 3) if len(valid_d) else 0.0,
            "normals_mean_len": round(mean_n_len, 4),
            "unique_instance_ids": unique_ids,
            "last_render_ms": round(float(p2_stats.get("last_render_ms", 0.0)), 3),
            "out_png": str(out_path),
        },
    }
    print("ISAACLAB_RADEON_PT_RENDERER=" + json.dumps(report, indent=2))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
