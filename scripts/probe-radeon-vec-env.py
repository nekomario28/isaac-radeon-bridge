#!/usr/bin/env python3
"""Live RX 7800 XT GPU benchmark & contract oracle for Phase 4 RadeonCartPoleVecEnv."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rl.radeon_vec_env import RadeonCartPoleVecEnv  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--isaac-root", type=Path, default=None)
    args = parser.parse_args()

    env = RadeonCartPoleVecEnv(num_envs=args.num_envs, isaac_root=args.isaac_root)
    obs, info = env.reset(seed=42)
    assert obs.shape == (args.num_envs, 4) and obs.dtype == np.float32

    # Warmup step so Warp/ZLUDA kernels are compiled before throughput timing.
    warmup_act = np.zeros((args.num_envs, 1), dtype=np.float32)
    env.step(warmup_act)

    total_resets = 0
    total_reward = 0.0
    t0 = time.perf_counter()
    for _ in range(args.steps):
        # Simple proportional stabilizing action in [-1, 1]
        act = np.clip(obs[:, 1:2] * 3.0 + obs[:, 3:4] * 0.4, -1.0, 1.0)
        obs, rew, term, trunc, step_info = env.step(act)
        total_resets += int(step_info.get("reset_count", 0))
        total_reward += float(rew.mean())
    env._wp.synchronize()
    elapsed = time.perf_counter() - t0
    env_steps = args.num_envs * args.steps
    eps = env_steps / max(1e-9, elapsed)

    report = {
        "device": info["device"],
        "num_envs": args.num_envs,
        "steps": args.steps,
        "env_steps": env_steps,
        "elapsed_s": elapsed,
        "env_steps_per_sec": eps,
        "mean_step_reward": total_reward / args.steps,
        "auto_resets_observed": total_resets,
        "obs_all_finite": bool(np.isfinite(obs).all()),
        "pass": bool(np.isfinite(obs).all() and eps >= 100_000.0),
    }
    print("RADEON_VEC_ENV_PROBE=" + json.dumps(report, sort_keys=True))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
