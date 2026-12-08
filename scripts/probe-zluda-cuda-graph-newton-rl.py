#!/usr/bin/env python3
"""Live RX 7800 XT verification of hardware CUDA Graph capture & replay via ZLUDA hipGraph*
for Warp 1.13+ / Newton 1.2.1 / Isaac Lab-style 256-env vectorized GPU RL stepping.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from rl.radeon_vec_env import RadeonCartPoleVecEnv


def main() -> int:
    # 1. Build Isaac Lab-style 256-env Newton GPU VecEnv on cuda:0 (RX 7800 XT via ZLUDA).
    env = RadeonCartPoleVecEnv(num_envs=256, max_episode_steps=200, device="cuda:0")
    wp = env._wp
    obs0, _info = env.reset(seed=7)

    # 2. Pure Warp CUDA Graph capture & 100x replay correctness oracle.
    @wp.kernel
    def saxpy_step(x: wp.array(dtype=float), y: wp.array(dtype=float), a: float):
        i = wp.tid()
        y[i] = y[i] + a * x[i]

    n = 4096
    x = wp.ones(n, dtype=float, device="cuda:0")
    y = wp.zeros(n, dtype=float, device="cuda:0")
    with wp.ScopedCapture() as cap:
        wp.launch(saxpy_step, dim=n, inputs=[x, y, 2.5], device="cuda:0")
    for _ in range(100):
        wp.capture_launch(cap.graph)
    wp.synchronize()
    y_host = y.numpy()
    warp_graph_ok = bool(np.allclose(y_host, 250.0, atol=1e-4))

    # 3. Eager Newton solver benchmark (200 substeps x 256 envs = 51,200 env-steps).
    state_in = env._state_0
    state_out = env._state_1
    control = env._control
    solver = env._solver
    dt = env.dt

    # Warmup outside capture so all Warp kernels are compiled & cached.
    solver.step(state_in, state_out, control, None, dt)
    solver.step(state_out, state_in, control, None, dt)
    wp.synchronize()

    t0 = time.perf_counter()
    for _ in range(100):
        solver.step(state_in, state_out, control, None, dt)
        solver.step(state_out, state_in, control, None, dt)
    wp.synchronize()
    eager_dt = time.perf_counter() - t0
    eager_sps = (200 * env.num_envs) / max(1e-9, eager_dt)

    # 4. Real hardware CUDA-Graph-captured Newton SolverFeatherstone stepping!
    with wp.ScopedCapture() as sim_cap:
        solver.step(state_in, state_out, control, None, dt)
        solver.step(state_out, state_in, control, None, dt)
    wp.synchronize()

    q_before = state_in.joint_q.numpy().copy()
    t1 = time.perf_counter()
    replays = 200  # 400 physics steps x 256 envs = 102,400 env-steps
    for _ in range(replays):
        wp.capture_launch(sim_cap.graph)
    wp.synchronize()
    graph_dt = time.perf_counter() - t1
    q_after = state_in.joint_q.numpy().copy()

    graph_env_steps = replays * 2 * env.num_envs
    graph_sps = graph_env_steps / max(1e-9, graph_dt)
    newton_graph_moved = bool(np.isfinite(q_after).all() and float(np.max(np.abs(q_after - q_before))) > 1e-4)

    result = {
        "device": env.device_name,
        "num_envs": env.num_envs,
        "obs_shape": list(obs0.shape),
        "warp_cuda_graph_100x_ok": warp_graph_ok,
        "eager_env_steps_per_sec": round(eager_sps, 1),
        "cuda_graph_newton_env_steps_per_sec": round(graph_sps, 1),
        "cuda_graph_speedup_x": round(graph_sps / max(1.0, eager_sps), 2),
        "newton_graph_physics_moved": newton_graph_moved,
        "all_pass": bool(warp_graph_ok and newton_graph_moved),
    }
    print("ZLUDA_CUDA_GRAPH_NEWTON_RL=" + json.dumps(result, sort_keys=True))
    return 0 if result["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
