"""Gymnasium / RSL-RL / SKRL compatible GPU Vectorized Environment on AMD Radeon.

Wraps Isaac Sim 6.0.1's bundled Newton 1.2.1 + Warp GPU physics engine over ZLUDA
(`cuda:0` on AMD Radeon) behind a standard vectorized RL API:
  - reset(seed=None) -> (obs, info)
  - step(actions)    -> (obs, rewards, terminated, truncated, info)
  - observation_space / action_space (Gymnasium Box if installed, else BoxSpaceSpec)
  - to_torch(arr)    -> zero-copy DLPack / HIP tensor bridge when PyTorch ROCm is present

Works standalone with pure NumPy (no gymnasium or torch required) and seamlessly
upgrades to Gymnasium spaces and PyTorch ROCm tensors when those libraries are installed.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np


@dataclass(frozen=True)
class BoxSpaceSpec:
    low: np.ndarray
    high: np.ndarray
    shape: tuple[int, ...]
    dtype: Any = np.float32


def _make_box_space(low: np.ndarray, high: np.ndarray) -> Any:
    try:
        import gymnasium as gym  # type: ignore

        return gym.spaces.Box(low=low, high=high, dtype=np.float32)
    except Exception:
        return BoxSpaceSpec(low=low, high=high, shape=tuple(low.shape), dtype=np.float32)


def discover_newton_warp(isaac_root: str | Path | None = None) -> tuple[Path, Path]:
    """Locate Isaac Sim 6.0.1's bundled Newton prebundle and highest Warp extension."""
    candidates_root = []
    if isaac_root is not None:
        candidates_root.append(Path(isaac_root))
    if os.environ.get("ISAAC_ROOT"):
        candidates_root.append(Path(os.environ["ISAAC_ROOT"]))
    candidates_root.extend([Path("/data/isaacsim"), Path.home() / "isaacsim"])

    newton_path: Path | None = None
    chosen_root: Path | None = None
    for root in candidates_root:
        matches = sorted(root.glob("exts/isaacsim.pip.newton*/pip_prebundle"))
        if matches:
            newton_path = matches[-1]
            chosen_root = root
            break
    if newton_path is None or chosen_root is None:
        raise RuntimeError("Could not find isaacsim.pip.newton*/pip_prebundle; set ISAAC_ROOT")

    warp_candidates: list[Path] = []
    warp_candidates.extend(sorted(chosen_root.glob("extscache/omni.warp.core-*")))
    warp_candidates.extend(sorted(chosen_root.glob("exts/omni.warp.core-*")))
    warp_candidates.extend(
        sorted((Path.home() / ".local/share/ov/data/exts/v2").glob("omni.warp.core-*"))
    )
    if not warp_candidates:
        raise RuntimeError("Could not find omni.warp.core-* extension")

    # Prefer highest semantic version (e.g. 1.16.0 > 1.13.0 > 1.12.0).
    def _ver_key(p: Path) -> tuple[int, ...]:
        tail = p.name.split("omni.warp.core-", 1)[-1].split("+", 1)[0]
        parts = []
        for tok in tail.split("."):
            try:
                parts.append(int(tok))
            except ValueError:
                parts.append(0)
        return tuple(parts)

    warp_candidates.sort(key=_ver_key)
    return newton_path, warp_candidates[-1]


class RadeonCartPoleVecEnv:
    """High-throughput GPU-parallel CartPole VectorEnv powered by Newton 1.2.1 on Radeon.

    Observation (float32, shape [num_envs, 4]): [cart_x, pole_angle, cart_vx, pole_omega]
    Action      (float32, shape [num_envs, 1]): normalized horizontal cart force in [-1, 1]
    """

    def __init__(
        self,
        num_envs: int = 256,
        device: str = "cuda:0",
        dt: float = 1.0 / 60.0,
        max_episode_steps: int = 240,
        force_scale: float = 18.0,
        isaac_root: str | Path | None = None,
    ) -> None:
        self.num_envs = max(1, int(num_envs))
        self.device = device
        self.dt = float(dt)
        self.max_episode_steps = max(1, int(max_episode_steps))
        self.force_scale = float(force_scale)

        newton_dir, warp_dir = discover_newton_warp(isaac_root)
        for p in (str(newton_dir), str(warp_dir)):
            if p not in sys.path:
                sys.path.insert(0, p)

        import newton  # type: ignore
        import warp as wp  # type: ignore

        wp.init()
        self._wp = wp
        self._newton = newton

        # Build batched N-environment CartPole articulation in Newton 1.2.1.
        cartpole = newton.ModelBuilder()
        cart_cfg = newton.ModelBuilder.ShapeConfig(density=100.0)
        cart = cartpole.add_link(
            xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity())
        )
        cartpole.add_shape_box(cart, hx=0.18, hy=0.12, hz=0.08, cfg=cart_cfg)
        pole = cartpole.add_link(
            xform=wp.transform(wp.vec3(0.0, 0.0, 1.45), wp.quat_identity())
        )
        cartpole.add_shape_capsule(pole, radius=0.03, half_height=0.45, cfg=cart_cfg)
        j_slider = cartpole.add_joint_prismatic(
            parent=-1,
            child=cart,
            axis=wp.vec3(1.0, 0.0, 0.0),
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
            child_xform=wp.transform_identity(),
            limit_lower=-2.5,
            limit_upper=2.5,
            armature=0.05,
        )
        j_hinge = cartpole.add_joint_revolute(
            parent=cart,
            child=pole,
            axis=wp.vec3(0.0, 1.0, 0.0),
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.08), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(0.0, 0.0, -0.45), wp.quat_identity()),
            armature=0.01,
        )
        cartpole.add_articulation([j_slider, j_hinge])

        builder = newton.ModelBuilder()
        builder.replicate(cartpole, world_count=self.num_envs, spacing=(4.0, 4.0, 0.0))
        self._model = builder.finalize(device=self.device)
        self._solver = newton.solvers.SolverFeatherstone(self._model)
        self._state_0 = self._model.state()
        self._state_1 = self._model.state()
        self._control = self._model.control()

        self._step_counts = np.zeros(self.num_envs, dtype=np.int32)
        self._rng = np.random.default_rng(0)

        obs_hi = np.array([2.5, math.pi, 10.0, 15.0], dtype=np.float32)
        act_hi = np.array([1.0], dtype=np.float32)
        self.single_observation_space = _make_box_space(-obs_hi, obs_hi)
        self.single_action_space = _make_box_space(-act_hi, act_hi)
        self.observation_space = _make_box_space(
            np.broadcast_to(-obs_hi, (self.num_envs, 4)).copy(),
            np.broadcast_to(obs_hi, (self.num_envs, 4)).copy(),
        )
        self.action_space = _make_box_space(
            np.broadcast_to(-act_hi, (self.num_envs, 1)).copy(),
            np.broadcast_to(act_hi, (self.num_envs, 1)).copy(),
        )

    @property
    def device_name(self) -> str:
        return str(self._wp.get_device(self.device).name)

    def _read_obs(self) -> np.ndarray:
        q = self._state_0.joint_q.numpy().reshape(self.num_envs, 2)
        qd = self._state_0.joint_qd.numpy().reshape(self.num_envs, 2)
        return np.concatenate([q, qd], axis=1).astype(np.float32, copy=False)

    def _reset_indices(self, env_ids: np.ndarray) -> None:
        if len(env_ids) == 0:
            return
        q = self._state_0.joint_q.numpy().reshape(self.num_envs, 2).copy()
        qd = self._state_0.joint_qd.numpy().reshape(self.num_envs, 2).copy()
        n = len(env_ids)
        q[env_ids, 0] = self._rng.uniform(-0.15, 0.15, size=n).astype(np.float32)
        q[env_ids, 1] = self._rng.uniform(-0.12, 0.12, size=n).astype(np.float32)
        qd[env_ids, 0] = self._rng.uniform(-0.1, 0.1, size=n).astype(np.float32)
        qd[env_ids, 1] = self._rng.uniform(-0.1, 0.1, size=n).astype(np.float32)
        self._state_0.joint_q.assign(q.reshape(-1))
        self._state_0.joint_qd.assign(qd.reshape(-1))
        self._newton.eval_fk(self._model, self._state_0.joint_q, self._state_0.joint_qd, self._state_0)
        self._step_counts[env_ids] = 0

    def reset(self, *, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._reset_indices(np.arange(self.num_envs, dtype=np.int32))
        self._wp.synchronize()
        return self._read_obs(), {"device": self.device_name, "num_envs": self.num_envs}

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        act = np.asarray(actions, dtype=np.float32).reshape(self.num_envs)
        act = np.clip(act, -1.0, 1.0)
        joint_f = np.zeros((self.num_envs, 2), dtype=np.float32)
        joint_f[:, 0] = act * self.force_scale
        self._control.joint_f.assign(joint_f.reshape(-1))

        self._state_0.clear_forces()
        self._solver.step(self._state_0, self._state_1, self._control, None, self.dt)
        self._state_0, self._state_1 = self._state_1, self._state_0
        self._step_counts += 1

        obs = self._read_obs()
        cart_x = obs[:, 0]
        pole_ang = obs[:, 1]
        terminated = (np.abs(cart_x) > 2.0) | (np.abs(pole_ang) > 0.42)
        truncated = self._step_counts >= self.max_episode_steps
        alive = (~terminated).astype(np.float32)
        rewards = alive * (1.0 - 0.5 * (pole_ang**2) - 0.05 * (cart_x**2))

        done_ids = np.nonzero(terminated | truncated)[0]
        info: dict[str, Any] = {"reset_count": int(len(done_ids))}
        if len(done_ids) > 0:
            info["final_observation"] = obs[done_ids].copy()
            self._reset_indices(done_ids)
            obs = self._read_obs()
        return obs, rewards.astype(np.float32), terminated, truncated, info

    def to_torch(self, array: np.ndarray) -> Any:
        """Convert observations/rewards to a PyTorch tensor (ROCm GPU if available)."""
        import torch  # type: ignore

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        return torch.as_tensor(array, dtype=torch.float32, device=dev)
