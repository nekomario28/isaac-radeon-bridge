#!/usr/bin/env python3
"""Live GPU Parallel Robot Reinforcement Learning Proof on AMD Radeon (RX 7800 XT).

Runs 256 parallel CartPole robots (prismatic cart + revolute pole) inside
Isaac Sim 6.0.1's Newton 1.2.1 (SolverFeatherstone) on cuda:0 via Warp 1.16.0 + ZLUDA.
Policy inference (4 -> 16 -> 1 tanh MLP), action application, physics stepping, and
reward accumulation all execute on GPU; policy parameters are trained via parallel
antithetic policy-gradient / NES updates across the 256 GPU environments.

Proves:
  - multi-hundred-env parallel GPU robot RL throughput (env-steps/sec)
  - zero-crash multi-epoch GPU reset/rollout stability on RX 7800 XT
  - real learning convergence: trained policy balances inverted poles upright
    significantly better than the initial untrained policy
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any


def default_newton_prebundle(isaac_root: Path) -> Path:
    candidates = sorted(isaac_root.glob("exts/isaacsim.pip.newton*/pip_prebundle"))
    if not candidates:
        raise RuntimeError(f"no isaacsim.pip.newton*/pip_prebundle under {isaac_root}")
    return candidates[-1]


def default_warp_ext() -> Path:
    candidates = sorted(
        (Path.home() / ".local/share/ov/data/exts/v2").glob("omni.warp.core-*")
    )
    if not candidates:
        raise RuntimeError("no omni.warp.core-* found under ~/.local/share/ov/data/exts/v2")
    return candidates[-1]


def run_rl_training(
    newton_prebundle: Path,
    warp_ext: Path,
    num_envs: int = 256,
    horizon: int = 90,
    epochs: int = 30,
) -> dict[str, Any]:
    sys.path.insert(0, str(warp_ext))
    sys.path.insert(0, str(newton_prebundle))

    import numpy as np
    import newton
    import warp as wp

    if hasattr(wp.config, "log_level") and hasattr(wp, "LOG_WARNING"):
        wp.config.log_level = wp.LOG_WARNING
    wp.init()
    dev = wp.get_device("cuda:0")

    # Build a single CartPole prototype (2 DOFs: cart x prismatic + pole theta revolute)
    # Use density=100 kg/m^3 so cart is ~1.4 kg and pole is ~0.25 kg (realistic tabletop CartPole)
    proto = newton.ModelBuilder()
    shape_cfg = newton.ModelBuilder.ShapeConfig(density=100.0)
    cart = proto.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()))
    proto.add_shape_box(cart, hx=0.18, hy=0.12, hz=0.08, cfg=shape_cfg)

    pole = proto.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 1.45), wp.quat_identity()))
    proto.add_shape_capsule(pole, radius=0.03, half_height=0.45, cfg=shape_cfg)

    j_cart = proto.add_joint_prismatic(
        parent=-1,
        child=cart,
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
        child_xform=wp.transform_identity(),
        axis=wp.vec3(1.0, 0.0, 0.0),
        limit_lower=-2.5,
        limit_upper=2.5,
        armature=0.05,
    )
    j_pole = proto.add_joint_revolute(
        parent=cart,
        child=pole,
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.08), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, -0.45), wp.quat_identity()),
        axis=wp.vec3(0.0, 1.0, 0.0),
        armature=0.01,
    )
    proto.add_articulation([j_cart, j_pole])

    world = newton.ModelBuilder()
    cols = 16
    for env_idx in range(num_envs):
        r, c = divmod(env_idx, cols)
        world.add_builder(
            proto,
            xform=wp.transform(wp.vec3(c * 6.0, r * 3.0, 0.0), wp.quat_identity()),
        )

    model = world.finalize(device="cuda:0")
    solver = newton.solvers.SolverFeatherstone(model)
    s0, s1 = model.state(), model.state()
    ctrl = model.control()

    # Policy architecture: residual skip + 1-hidden-layer tanh MLP packed per-env
    # Parameter layout per env:
    #   W1 (8*4=32) [0..31], b1 (8) [32..39], W2 (8) [40..47], b2 (1) [48], W_skip (4) [49..52]
    n_obs = 4
    n_hid = 8
    n_params = n_hid * n_obs + n_hid + n_hid + 1 + n_obs

    @wp.kernel
    def k_policy_and_reward(
        joint_q: wp.array(dtype=wp.float32),
        joint_qd: wp.array(dtype=wp.float32),
        params: wp.array(dtype=wp.float32),
        joint_f: wp.array(dtype=wp.float32),
        rewards: wp.array(dtype=wp.float32),
        alive: wp.array(dtype=wp.int32),
        n_params_per_env: int,
        force_scale: float,
    ):
        env = wp.tid()
        base_dof = env * 2
        x = joint_q[base_dof + 0]
        theta = joint_q[base_dof + 1]
        xd = joint_qd[base_dof + 0]
        thetad = joint_qd[base_dof + 1]

        pbase = env * n_params_per_env
        acc = (
            params[pbase + 48]
            + params[pbase + 49] * x
            + params[pbase + 50] * theta
            + params[pbase + 51] * xd
            + params[pbase + 52] * thetad
        )
        for h in range(8):
            wbase = pbase + h * 4
            z = (
                params[wbase + 0] * x
                + params[wbase + 1] * theta
                + params[wbase + 2] * xd
                + params[wbase + 3] * thetad
                + params[pbase + 32 + h]
            )
            a = wp.tanh(z)
            acc = acc + params[pbase + 40 + h] * a

        u = wp.tanh(acc) * force_scale
        joint_f[base_dof + 0] = u
        joint_f[base_dof + 1] = 0.0

        # Standard Isaac Lab / Gym CartPole survival + upright centering reward
        is_alive = alive[env]
        if wp.abs(theta) > 0.7 or wp.abs(x) > 2.2:
            is_alive = 0
            alive[env] = 0
        if is_alive == 1:
            r = 1.0 - 0.5 * theta * theta - 0.05 * x * x - 0.01 * thetad * thetad
            rewards[env] = rewards[env] + r

    rng = np.random.default_rng(20261208)
    theta_vec = np.zeros(n_params, dtype=np.float32)
    theta_vec[:32] = rng.normal(0.0, 0.15, size=32).astype(np.float32)
    params_gpu = wp.zeros(num_envs * n_params, dtype=wp.float32, device="cuda:0")
    rewards_gpu = wp.zeros(num_envs, dtype=wp.float32, device="cuda:0")
    alive_gpu = wp.ones(num_envs, dtype=wp.int32, device="cuda:0")

    init_q_base = np.zeros(num_envs * 2, dtype=np.float32)
    init_qd_base = np.zeros(num_envs * 2, dtype=np.float32)
    dt = 1.0 / 60.0
    force_scale = 35.0

    def rollout(param_matrix: np.ndarray, initial_angles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nonlocal s0, s1
        init_q_base[0::2] = 0.0
        init_q_base[1::2] = initial_angles
        init_qd_base[:] = 0.0
        wp.copy(s0.joint_q, wp.array(init_q_base, dtype=wp.float32, device="cuda:0"))
        wp.copy(s0.joint_qd, wp.array(init_qd_base, dtype=wp.float32, device="cuda:0"))
        newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
        wp.copy(params_gpu, wp.array(param_matrix.reshape(-1), dtype=wp.float32, device="cuda:0"))
        rewards_gpu.zero_()
        alive_gpu.fill_(1)

        for _ in range(horizon):
            s0.clear_forces()
            wp.launch(
                k_policy_and_reward,
                dim=num_envs,
                inputs=[
                    s0.joint_q,
                    s0.joint_qd,
                    params_gpu,
                    ctrl.joint_f,
                    rewards_gpu,
                    alive_gpu,
                    n_params,
                    force_scale,
                ],
                device="cuda:0",
            )
            solver.step(s0, s1, ctrl, None, dt)
            s0, s1 = s1, s0

        wp.synchronize_device("cuda:0")
        final_angles = s0.joint_q.numpy()[1::2].copy()
        return rewards_gpu.numpy().copy(), final_angles

    # Deterministic evaluation initial angles (pole starts tilted off vertical so gravity topples it)
    eval_angles = rng.uniform(-0.28, 0.28, size=num_envs).astype(np.float32)
    eval_angles = np.where(np.abs(eval_angles) < 0.08, np.sign(eval_angles + 1e-4) * 0.15, eval_angles)

    # Evaluate untrained policy
    eval_params_before = np.tile(theta_vec, (num_envs, 1))
    ret_before, ang_before = rollout(eval_params_before, eval_angles)
    mean_ret_before = float(ret_before.mean())
    upright_before = float(np.mean(np.abs(ang_before) < 0.25))

    # Parallel antithetic NES + Adam training loop on RX 7800 XT
    sigma = 0.25
    lr = 0.08
    beta1, beta2, eps_adam = 0.9, 0.999, 1e-8
    m_vec = np.zeros(n_params, dtype=np.float32)
    v_vec = np.zeros(n_params, dtype=np.float32)
    half = num_envs // 2
    history: list[float] = []

    t_train_start = time.perf_counter()
    for ep in range(epochs):
        eps = rng.standard_normal((half, n_params)).astype(np.float32)
        pop = np.empty((num_envs, n_params), dtype=np.float32)
        pop[:half] = theta_vec[None, :] + sigma * eps
        pop[half:] = theta_vec[None, :] - sigma * eps

        # Shared initial conditions for each antithetic pair to cut variance
        pair_angles = rng.uniform(-0.25, 0.25, size=half).astype(np.float32)
        train_angles = np.concatenate([pair_angles, pair_angles])
        rets, _ = rollout(pop, train_angles)
        history.append(float(rets.mean()))

        diff = rets[:half] - rets[half:]
        std = float(diff.std()) + 1e-6
        adv = (diff / std).astype(np.float32)
        grad = (adv[:, None] * eps).mean(axis=0) / sigma

        t_step = ep + 1
        m_vec = beta1 * m_vec + (1.0 - beta1) * grad
        v_vec = beta2 * v_vec + (1.0 - beta2) * (grad * grad)
        m_hat = m_vec / (1.0 - beta1**t_step)
        v_hat = v_vec / (1.0 - beta2**t_step)
        theta_vec = theta_vec + lr * m_hat / (np.sqrt(v_hat) + eps_adam)
    t_train_elapsed = time.perf_counter() - t_train_start

    # Evaluate trained policy on the exact same held-out initial conditions
    eval_params_after = np.tile(theta_vec, (num_envs, 1))
    ret_after, ang_after = rollout(eval_params_after, eval_angles)
    mean_ret_after = float(ret_after.mean())
    upright_after = float(np.mean(np.abs(ang_after) < 0.25))

    total_env_steps = epochs * num_envs * horizon
    env_steps_per_sec = total_env_steps / max(t_train_elapsed, 1e-9)

    passed = (
        math.isfinite(mean_ret_after)
        and (mean_ret_after > mean_ret_before + 20.0)
        and (upright_after >= 0.85)
    )
    return {
        "device": str(dev.name),
        "newton_version": getattr(newton, "__version__", None),
        "warp_version": getattr(wp, "__version__", None),
        "num_envs": num_envs,
        "horizon": horizon,
        "epochs": epochs,
        "total_train_env_steps": total_env_steps,
        "train_elapsed_s": t_train_elapsed,
        "train_env_steps_per_sec": env_steps_per_sec,
        "eval_return_before": mean_ret_before,
        "eval_return_after": mean_ret_after,
        "return_gain": mean_ret_after - mean_ret_before,
        "upright_ratio_before": upright_before,
        "upright_ratio_after": upright_after,
        "mean_abs_angle_before_rad": float(np.mean(np.abs(ang_before))),
        "mean_abs_angle_after_rad": float(np.mean(np.abs(ang_after))),
        "epoch_return_first5": history[:5],
        "epoch_return_last5": history[-5:],
        "pass": passed,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--isaac-root",
        type=Path,
        default=Path(os.environ.get("ISAAC_ROOT", Path.home() / "isaacsim")),
    )
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--horizon", type=int, default=120)
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args(argv)

    report = run_rl_training(
        default_newton_prebundle(args.isaac_root),
        default_warp_ext(),
        num_envs=args.num_envs,
        horizon=args.horizon,
        epochs=args.epochs,
    )
    print("RADEON_ZLUDA_NEWTON_RL_TRAIN=" + json.dumps(report, sort_keys=True))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
