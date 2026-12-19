#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify Isaac Lab Vision RL (NewtonWarpRenderer) and ordinary Warp/Torch CUDA Graphs on Radeon."""

import json
import sys

import torch
import warp as wp


@wp.kernel
def _inc_kernel(x: wp.array(dtype=float), y: wp.array(dtype=float)):
    i = wp.tid()
    y[i] = x[i] + 1.0


def verify_ordinary_cuda_graphs() -> dict:
    wp.init()
    dev = wp.get_device("cuda:0")

    # 1. Pure Warp CUDA Graph capture + replay (no in-graph alloc)
    x_in = wp.zeros(16, dtype=float, device="cuda:0")
    x_out = wp.zeros(16, dtype=float, device="cuda:0")
    with wp.ScopedCapture(device="cuda:0") as cap_pure:
        wp.launch(_inc_kernel, dim=16, inputs=[x_in, x_out], device="cuda:0")
        wp.launch(_inc_kernel, dim=16, inputs=[x_out, x_in], device="cuda:0")
    wp.capture_launch(cap_pure.graph)
    wp.capture_launch(cap_pure.graph)
    wp.synchronize()
    pure_vals = x_in.numpy()[:4].tolist()
    assert pure_vals == [4.0, 4.0, 4.0, 4.0], f"Unexpected pure Warp graph values: {pure_vals}"

    # 2. Warp CUDA Graph with in-graph stream-ordered allocation & free
    dst = wp.zeros(16, dtype=float, device="cuda:0")
    with wp.ScopedCapture(device="cuda:0") as cap_alloc:
        tmp = wp.zeros(16, dtype=float, device="cuda:0")
        wp.launch(_inc_kernel, dim=16, inputs=[tmp, dst], device="cuda:0")
        del tmp
    wp.capture_launch(cap_alloc.graph)
    wp.synchronize()
    alloc_vals = dst.numpy()[:4].tolist()
    assert alloc_vals == [1.0, 1.0, 1.0, 1.0], f"Unexpected alloc Warp graph values: {alloc_vals}"

    # 3. PyTorch ROCm CUDAGraph capture + replay
    t = torch.zeros(16, dtype=torch.float32, device="cuda:0")
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        t.add_(1.0)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        t.add_(1.0)
    g.replay()
    g.replay()
    g.replay()
    torch.cuda.synchronize()
    torch_vals = t[:4].cpu().tolist()
    assert torch_vals == [4.0, 4.0, 4.0, 4.0], f"Unexpected Torch graph values: {torch_vals}"

    return {
        "warp_device": dev.name,
        "warp_graph_pure": pure_vals,
        "warp_graph_alloc": alloc_vals,
        "torch_graph": torch_vals,
        "pass": True,
    }


def verify_vision_rl() -> dict:
    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    from isaaclab.utils.backend_utils import get_default_renderer_cfg
    from isaaclab_tasks.utils import parse_env_cfg

    default_renderer = type(get_default_renderer_cfg()).__name__
    cfg = parse_env_cfg("Isaac-Cartpole-Camera-Direct", device="cuda:0", num_envs=8)
    cfg.sim.physics.use_cuda_graph = True
    env = gym.make("Isaac-Cartpole-Camera-Direct", cfg=cfg)
    try:
        obs, _ = env.reset()
        p0 = obs["policy"].detach().clone()
        act = torch.ones(
            env.unwrapped.num_envs,
            env.unwrapped.single_action_space.shape[0],
            device="cuda:0",
        )
        for _ in range(15):
            obs, _, _, _, _ = env.step(act)
        p1 = obs["policy"].detach().clone()
        finite = bool(torch.isfinite(p0).all() and torch.isfinite(p1).all())
        std0 = float(p0.std().item())
        motion_delta = float((p1 - p0).abs().mean().item())
        passed = (
            finite
            and default_renderer == "NewtonWarpRendererCfg"
            and list(p0.shape) == [8, 6, 96, 96]
            and str(p0.device) == "cuda:0"
            and std0 > 1e-3
            and motion_delta > 1e-4
        )
        result = {
            "task": "Isaac-Cartpole-Camera-Direct",
            "use_cuda_graph": True,
            "default_renderer_fallback": default_renderer,
            "shape": list(p0.shape),
            "device": str(p0.device),
            "dtype": str(p0.dtype),
            "finite": finite,
            "std0": round(std0, 5),
            "motion_delta_mean": round(motion_delta, 6),
            "pass": passed,
        }
        assert passed, f"Vision RL verification failed: {result}"
        return result
    finally:
        env.close()


def main() -> int:
    graph_res = verify_ordinary_cuda_graphs()
    vision_res = verify_vision_rl()
    out = {"graphs": graph_res, "vision_rl": vision_res, "all_pass": True}
    print("ISAACLAB_VISION_AND_GRAPH=" + json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
