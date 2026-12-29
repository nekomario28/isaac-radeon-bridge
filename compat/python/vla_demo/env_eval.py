# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Kitless Isaac Lab Franka Panda tabletop environment, demo collection, and closed-loop evaluation."""

from __future__ import annotations

import ctypes
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .act_policy import PolicyConfig, VisuomotorACTPolicy
from .dataset_io import (
    CUBE_REST_Z,
    CUBE_SIZE,
    CUBE_X_RANGE,
    CUBE_Y_RANGE,
    DEFAULT_IMG_SIZE,
    DEFAULT_TASK_TEXT,
    EPISODE_STEPS,
    LIFT_SUCCESS_DELTA_Z,
    ROBOT_BASE_Z,
    TABLE_TOP_Z,
    save_lerobot_dataset,
)
from .video_io import _annotate_eval_frame, open_video_writer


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


def _look_at_glsl_zup_batch(
    eyes: np.ndarray,
    targets: np.ndarray,
    ups: np.ndarray,
    width: int,
    height: int,
    fovy_deg: float = 58.0,
    near: float = 0.02,
    far: float = 50.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized column-major GLSL `(N, 16)` camera matrices from per-env `(eye, target, up)` vectors."""
    e = np.asarray(eyes, dtype=np.float64)
    t = np.asarray(targets, dtype=np.float64)
    up_hint = np.asarray(ups, dtype=np.float64)
    n = int(e.shape[0])

    fwd = t - e
    fwd /= np.maximum(np.linalg.norm(fwd, axis=-1, keepdims=True), 1e-8)
    right = np.cross(fwd, up_hint)
    r_norm = np.linalg.norm(right, axis=-1, keepdims=True)
    alt_up = np.broadcast_to(np.array([0.0, 0.0, 1.0], dtype=np.float64), (n, 3))
    alt_right = np.cross(fwd, alt_up)
    alt_norm = np.linalg.norm(alt_right, axis=-1, keepdims=True)
    alt_right2 = np.cross(fwd, np.broadcast_to(np.array([1.0, 0.0, 0.0], dtype=np.float64), (n, 3)))
    alt_right = np.where(alt_norm > 1e-6, alt_right, alt_right2)
    right = np.where(r_norm > 1e-6, right, alt_right)
    right /= np.maximum(np.linalg.norm(right, axis=-1, keepdims=True), 1e-8)
    u = np.cross(right, fwd)
    u /= np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-8)

    rot_c2w = np.stack([right, u, -fwd], axis=-1)
    c2w = np.broadcast_to(np.eye(4, dtype=np.float64), (n, 4, 4)).copy()
    c2w[:, :3, :3] = rot_c2w
    c2w[:, :3, 3] = e
    rot_t = np.swapaxes(rot_c2w, 1, 2)
    w2c = np.broadcast_to(np.eye(4, dtype=np.float64), (n, 4, 4)).copy()
    w2c[:, :3, :3] = rot_t
    w2c[:, :3, 3] = -np.einsum("nij,nj->ni", rot_t, e)

    f = 1.0 / math.tan(math.radians(fovy_deg) * 0.5)
    aspect = float(width) / float(height)
    proj = np.zeros((4, 4), dtype=np.float64)
    proj[0, 0] = f / aspect
    proj[1, 1] = f
    proj[2, 2] = -(far + near) / (far - near)
    proj[2, 3] = -(2.0 * far * near) / (far - near)
    proj[3, 2] = -1.0
    inv_p = np.linalg.inv(proj)

    inv_vs = np.ascontiguousarray(np.swapaxes(c2w, 1, 2), dtype=np.float32).reshape(n, 16)
    inv_ps = np.ascontiguousarray(np.broadcast_to(inv_p.T, (n, 4, 4)), dtype=np.float32).reshape(n, 16)
    vps = np.ascontiguousarray(np.swapaxes(proj @ w2c, 1, 2), dtype=np.float32).reshape(n, 16)
    return inv_vs, inv_ps, vps


class FrankaTabletopVlaEnv:
    """Kitless Isaac Lab Franka Panda tabletop pick-and-lift env with Vulkan Path Tracer RGB camera(s)."""

    def __init__(self, num_envs: int = 8, img_size: int = DEFAULT_IMG_SIZE, use_wrist_cam: bool = False) -> None:
        rl_fast = os.environ.get("ISAAC_RADEON_PT_RL_FAST", "").strip().lower() in ("1", "true", "yes", "on")
        os.environ["ISAAC_RADEON_RENDERER"] = "pathtracer"
        if not rl_fast:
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
        self.use_wrist_cam = bool(use_wrist_cam)
        self._last_wrist_rgb: torch.Tensor | None = None
        self.device = torch.device("cuda:0")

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
                    samples_per_frame=2 if rl_fast else 4,
                    max_bounces=2 if rl_fast else 4,
                    temporal_history=False,
                    denoiser_mode="" if rl_fast else "neural-wmma",
                    upscaler="taau",
                    radiance_cache="on",
                    batch_views=True,
                    rl_fast=rl_fast,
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
        cube_pose[:, 6] = 1.0
        cube_vel = torch.zeros((self.num_envs, 6), device=self.device)
        self.cube.write_root_link_pose_to_sim_index(root_pose=cube_pose)
        self.cube.write_root_com_velocity_to_sim_index(root_velocity=cube_vel)

        for _ in range(6):
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(dt=self.sim.cfg.dt)
        self.sim.render()
        self.camera.update(dt=self.sim.cfg.dt * 4)
        if self.use_wrist_cam:
            self._last_wrist_rgb = self.render_wrist_batch()
        return self.get_obs()

    def get_obs(self) -> tuple[torch.Tensor, torch.Tensor]:
        rgb = self.camera.data.output["rgb"].torch.clone()
        state = self.robot.data.joint_pos.torch.clone()
        return rgb, state

    def get_wrist_obs(self) -> torch.Tensor | None:
        return self._last_wrist_rgb.clone() if self._last_wrist_rgb is not None else None

    def render_wrist_batch(self) -> torch.Tensor:
        """Render eye-in-hand wrist RGB `(N, H, W, 3)` uint8 on GPU reusing the existing Vulkan Path Tracer atlas."""
        from radeon_renderer.geometry_camera import quat_xyzw_to_rotmat

        hand_w = self.robot.data.body_pos_w.torch[:, self.hand_body_idx, :].detach().cpu().numpy()
        hand_q = self.robot.data.body_quat_w.torch[:, self.hand_body_idx, :].detach().cpu().numpy()
        rot_h = quat_xyzw_to_rotmat(hand_q)
        palm_norm = rot_h[:, :, 0]
        down_dir = rot_h[:, :, 2]

        eyes = hand_w + 0.062 * palm_norm + 0.015 * down_dir
        targets = hand_w + 0.145 * down_dir
        ups = -palm_norm

        w = h = self.img_size
        n_views = self.num_envs
        inv_vs, inv_ps, vps = _look_at_glsl_zup_batch(eyes, targets, ups, w, h, fovy_deg=60.0, near=0.02, far=20.0)
        c_cols = ctypes.c_uint32(1)
        c_rows = ctypes.c_uint32(1)
        self.renderer._lib.rpt_reset_accumulation(self.renderer._engine, 1)
        ok = self.renderer._lib.rpt_render_batch(
            self.renderer._engine,
            w,
            h,
            n_views,
            inv_vs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            inv_ps.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            vps.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            max(int(self.renderer.cfg.samples_per_frame), 1),
            max(int(self.renderer.cfg.max_bounces), 1),
            float(self.renderer.cfg.exposure),
            1 if self.renderer.cfg.enable_denoise else 0,
            1,
            0,
            ctypes.byref(c_cols),
            ctypes.byref(c_rows),
        )
        assert ok == 1, f"rpt_render_batch failed for wrist camera (n_views={n_views})"
        atlas_cols, atlas_rows = int(c_cols.value), int(c_rows.value)
        aw, ah = atlas_cols * w, atlas_rows * h
        atlas_t = self.renderer._get_mapped_aov(aw, ah, "color").as_torch_tensor()
        if int(atlas_t.shape[0]) != ah or int(atlas_t.shape[1]) != aw:
            atlas_t = self.renderer._resize_aov_hwc(atlas_t, ah, aw, mode="bilinear")
        c_dim = atlas_t.shape[-1]
        tiles = (
            atlas_t.reshape(atlas_rows, h, atlas_cols, w, c_dim)
            .permute(0, 2, 1, 3, 4)
            .reshape(atlas_rows * atlas_cols, h, w, c_dim)[:n_views]
        )
        return self.renderer._linear_to_srgb_u8(tiles[:, :, :, :3]).clone()

    def cube_pos_local(self) -> torch.Tensor:
        return self.cube.data.root_pos_w.torch - self.env_origins

    def step_action(self, action_8: torch.Tensor, substeps: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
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
        if self.use_wrist_cam:
            self._last_wrist_rgb = self.render_wrist_batch()
        return self.get_obs()

    def compute_expert_action(self, step_idx: int) -> torch.Tensor:
        """Smooth cosine-interpolated DifferentialIK pick-and-lift expert (for data collection ONLY)."""
        c_xy = self._last_cube_init_xy
        hover_tgt = torch.zeros((self.num_envs, 3), device=self.device)
        hover_tgt[:, 0] = c_xy[:, 0]
        hover_tgt[:, 1] = c_xy[:, 1]
        hover_tgt[:, 2] = CUBE_REST_Z + 0.11

        if step_idx < 24:
            s = 0.5 - 0.5 * math.cos(math.pi * (step_idx + 1) / 24.0)
            pad_tgt = self.home_pad_w + s * (hover_tgt - self.home_pad_w)
            grip_val = 0.04
        elif step_idx < 42:
            s = 0.5 - 0.5 * math.cos(math.pi * (step_idx - 23) / 18.0)
            pad_tgt = hover_tgt.clone()
            pad_tgt[:, 2] = CUBE_REST_Z + 0.11 * (1.0 - s)
            grip_val = 0.04
        elif step_idx < 50:
            pad_tgt = hover_tgt.clone()
            pad_tgt[:, 2] = CUBE_REST_Z
            grip_val = 0.0
        elif step_idx < 72:
            s = 0.5 - 0.5 * math.cos(math.pi * (step_idx - 49) / 22.0)
            pad_tgt = hover_tgt.clone()
            pad_tgt[:, 2] = CUBE_REST_Z + 0.18 * s
            grip_val = 0.0
        else:
            pad_tgt = hover_tgt.clone()
            pad_tgt[:, 2] = CUBE_REST_Z + 0.18
            grip_val = 0.0

        hand_w = self.robot.data.body_pos_w.torch[:, self.hand_body_idx, :] - self.env_origins
        fl_w = self.robot.data.body_pos_w.torch[:, self.left_finger_idx, :] - self.env_origins
        fr_w = self.robot.data.body_pos_w.torch[:, self.right_finger_idx, :] - self.env_origins
        pad_w = 0.5 * (fl_w + fr_w)
        pad_w[:, 2] -= 0.036
        pad_offset_w = pad_w - hand_w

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


def collect_demonstrations(
    out_dir: Path,
    *,
    num_envs: int = 8,
    target_episodes: int = 64,
    img_size: int = DEFAULT_IMG_SIZE,
    seed: int = 100,
    use_wrist_cam: bool = False,
    dataset_format: str = "npz",
    task_text: str = DEFAULT_TASK_TEXT,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    env = FrankaTabletopVlaEnv(num_envs=num_envs, img_size=img_size, use_wrist_cam=use_wrist_cam)
    kept: list[dict[str, np.ndarray]] = []
    attempted = 0
    t0 = time.perf_counter()
    try:
        while len(kept) < target_episodes:
            rgb, state = env.reset_random(rng)
            wrist = env.get_wrist_obs() if use_wrist_cam else None
            ep_rgb = [[] for _ in range(num_envs)]
            ep_wrist = [[] for _ in range(num_envs)] if use_wrist_cam else None
            ep_st = [[] for _ in range(num_envs)]
            ep_ac = [[] for _ in range(num_envs)]
            init_xy = env._last_cube_init_xy.detach().cpu().numpy().copy()

            for step in range(EPISODE_STEPS):
                act = env.compute_expert_action(step)
                rgb_cpu = rgb.detach().cpu().numpy()
                wrist_cpu = wrist.detach().cpu().numpy() if wrist is not None else None
                st_cpu = state.detach().cpu().numpy()
                ac_cpu = act.detach().cpu().numpy()
                for e in range(num_envs):
                    ep_rgb[e].append(rgb_cpu[e])
                    if ep_wrist is not None and wrist_cpu is not None:
                        ep_wrist[e].append(wrist_cpu[e])
                    ep_st[e].append(st_cpu[e])
                    ep_ac[e].append(ac_cpu[e])
                rgb, state = env.step_action(act)
                wrist = env.get_wrist_obs() if use_wrist_cam else None

            final_z = env.cube_pos_local()[:, 2].detach().cpu().numpy()
            attempted += num_envs
            batch_ok = 0
            for e in range(num_envs):
                if final_z[e] >= CUBE_REST_Z + LIFT_SUCCESS_DELTA_Z and len(kept) < target_episodes:
                    ep_dict: dict[str, Any] = {
                        "observation.images.top": np.stack(ep_rgb[e], axis=0),
                        "observation.state": np.stack(ep_st[e], axis=0),
                        "action": np.stack(ep_ac[e], axis=0),
                        "cube_init_xy": init_xy[e],
                        "final_cube_z": float(final_z[e]),
                    }
                    if ep_wrist is not None:
                        ep_dict["observation.images.wrist"] = np.stack(ep_wrist[e], axis=0)
                    kept.append(ep_dict)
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
        task_text=task_text,
        dataset_format=dataset_format,
        extra_meta={
            "expert_success_rate": round(len(kept) / max(1, attempted), 4),
            "collection_wall_s": round(elapsed_s, 2),
        },
    )
    res = {
        "dataset_dir": str(out_dir),
        "dataset_format": dataset_format,
        "codebase_version": info.get("codebase_version"),
        "use_wrist_cam": use_wrist_cam,
        "episodes": len(kept),
        "attempted": attempted,
        "expert_success_rate": round(len(kept) / max(1, attempted), 4),
        "total_frames": info["total_frames"],
        "wall_s": round(elapsed_s, 2),
    }
    print(f"VLA_COLLECT_DONE={json.dumps(res, sort_keys=True)}", flush=True)
    return res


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
    task_text: str = DEFAULT_TASK_TEXT,
) -> dict[str, Any]:
    is_smolvla = ckpt_path.is_dir() and (ckpt_path / "config.json").is_file()
    smolvla_policy = None
    smolvla_pre = None
    smolvla_post = None
    model = None
    cfg: PolicyConfig | None = None
    st_mean = st_std = ac_mean = ac_std = None

    if is_smolvla:
        os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        sm_cfg = SmolVLAConfig.from_pretrained(ckpt_path)
        sm_cfg.device = "cuda"
        sm_cfg.n_action_steps = int(min(exec_horizon, sm_cfg.chunk_size))
        smolvla_policy = SmolVLAPolicy.from_pretrained(ckpt_path, config=sm_cfg)
        smolvla_pre, smolvla_post = make_pre_post_processors(sm_cfg, pretrained_path=ckpt_path)
        smolvla_policy.eval()
        use_wrist_cam = "observation.images.wrist" in (sm_cfg.input_features or {})
        top_feat = (sm_cfg.input_features or {}).get("observation.images.top")
        img_size = int(top_feat.shape[1]) if top_feat is not None and len(top_feat.shape) == 3 else DEFAULT_IMG_SIZE
        policy_label = "SmolVLA 450M (ROCm Vision+Lang Closed-Loop)"
        tm_path = ckpt_path / "train_metrics.json"
        if tm_path.is_file():
            task_text = json.loads(tm_path.read_text(encoding="utf-8")).get("task_text", task_text)
    else:
        blob = torch.load(ckpt_path, map_location="cuda:0", weights_only=False)
        cfg = PolicyConfig(**blob["cfg"])
        model = VisuomotorACTPolicy(cfg).to("cuda:0")
        model.load_state_dict(blob["state_dict"])
        model.eval()
        st_mean = torch.tensor(blob["stats"]["observation.state"]["mean"], device="cuda:0", dtype=torch.float32)
        st_std = torch.tensor(blob["stats"]["observation.state"]["std"], device="cuda:0", dtype=torch.float32)
        ac_mean = torch.tensor(blob["stats"]["action"]["mean"], device="cuda:0", dtype=torch.float32)
        ac_std = torch.tensor(blob["stats"]["action"]["std"], device="cuda:0", dtype=torch.float32)
        use_wrist_cam = bool(cfg.use_wrist_cam)
        img_size = int(cfg.img_size)
        policy_label = (
            "LeRobot ACT Policy (Top+Wrist Closed-Loop)"
            if use_wrist_cam
            else "LeRobot ACT Policy (RGB-Only Closed-Loop)"
        )

    rng = np.random.default_rng(seed)
    env = FrankaTabletopVlaEnv(num_envs=num_envs, img_size=img_size, use_wrist_cam=use_wrist_cam)
    ff = None
    video_encoder: str | None = None
    if save_video is not None:
        ff, video_encoder = open_video_writer(save_video, 1280, 720, fps=30)
        print(f"[VIDEO] Encoding {save_video} via {video_encoder}", flush=True)

    total_eps = 0
    total_ok = 0
    final_zs: list[float] = []
    infer_ms_list: list[float] = []
    t0 = time.perf_counter()
    saved_still = False
    n_record_batches = min(2, eval_batches)
    task_batch = [task_text] * num_envs
    try:
        with torch.no_grad():
            if not is_smolvla and model is not None and cfg is not None:
                _w_img = torch.zeros((num_envs, 3, cfg.img_size, cfg.img_size), device="cuda:0")
                _w_st = torch.zeros((num_envs, cfg.state_dim), device="cuda:0")
                _w_wrist = _w_img if use_wrist_cam else None
                for _ in range(3):
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                        _ = model(_w_img, _w_st, wrist_nchw=_w_wrist)
                torch.cuda.synchronize()
            elif is_smolvla and smolvla_policy is not None and smolvla_pre is not None and smolvla_post is not None:
                _w_obs: dict[str, Any] = {
                    "observation.images.top": torch.zeros((num_envs, 3, img_size, img_size), device="cuda:0"),
                    "observation.state": torch.zeros((num_envs, 9), device="cuda:0"),
                    "task": task_batch,
                }
                if use_wrist_cam:
                    _w_obs["observation.images.wrist"] = torch.zeros((num_envs, 3, img_size, img_size), device="cuda:0")
                smolvla_policy.reset()
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _ = smolvla_post(smolvla_policy.select_action(smolvla_pre(_w_obs)))
                smolvla_policy.reset()
                torch.cuda.synchronize()

            for b_idx in range(eval_batches):
                rgb, state = env.reset_random(rng)
                wrist = env.get_wrist_obs() if use_wrist_cam else None
                if is_smolvla and smolvla_policy is not None:
                    smolvla_policy.reset()
                chunk = None
                chunk_ptr = 0
                pred_history: list[torch.Tensor] = []
                last_act: torch.Tensor | None = None
                record_this_batch = ff is not None and b_idx < n_record_batches
                last_frame_arr: np.ndarray | None = None

                if record_this_batch and ff is not None and ff.stdin is not None:
                    hero0 = env.render_hero_frame(0, 1280, 720, az_deg=-34.0)
                    pip0 = rgb[0].detach().cpu().numpy()
                    w_pip0 = wrist[0].detach().cpu().numpy() if wrist is not None else None
                    ms_disp = float(np.mean(infer_ms_list[-8:])) if infer_ms_list else 2.5
                    ready_arr = _annotate_eval_frame(
                        hero0,
                        pip0,
                        rollout_idx=b_idx + 1,
                        rollout_total=n_record_batches,
                        status_text="READY",
                        lifted=False,
                        infer_ms=ms_disp,
                        wrist_rgb=w_pip0,
                        policy_label=policy_label,
                    )
                    for k in range(12):
                        if b_idx > 0 and k < 6:
                            alpha = (k + 1) / 6.0
                            ff.stdin.write((ready_arr.astype(np.float32) * alpha).astype(np.uint8).tobytes())
                        else:
                            ff.stdin.write(ready_arr.tobytes())

                for step in range(EPISODE_STEPS):
                    if is_smolvla and smolvla_policy is not None and smolvla_pre is not None and smolvla_post is not None:
                        ti0 = time.perf_counter()
                        obs_d: dict[str, Any] = {
                            "observation.images.top": rgb.permute(0, 3, 1, 2).float() / 255.0,
                            "observation.state": state.float(),
                            "task": task_batch,
                        }
                        if wrist is not None:
                            obs_d["observation.images.wrist"] = wrist.permute(0, 3, 1, 2).float() / 255.0
                        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                            act = smolvla_post(smolvla_policy.select_action(smolvla_pre(obs_d))).float().to("cuda:0")
                        torch.cuda.synchronize()
                        infer_ms_list.append((time.perf_counter() - ti0) * 1000.0)
                    elif temporal_ensemble and model is not None and cfg is not None:
                        assert st_mean is not None and st_std is not None and ac_mean is not None and ac_std is not None
                        ti0 = time.perf_counter()
                        imgs = rgb.permute(0, 3, 1, 2).float() / 255.0
                        w_imgs = (wrist.permute(0, 3, 1, 2).float() / 255.0) if wrist is not None else None
                        st_norm = (state - st_mean) / st_std
                        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                            pred_norm = model(imgs, st_norm, wrist_nchw=w_imgs).float()
                        cur_chunk = pred_norm * ac_std + ac_mean
                        torch.cuda.synchronize()
                        infer_ms_list.append((time.perf_counter() - ti0) * 1000.0)
                        pred_history.append(cur_chunk)
                        k_len = cfg.chunk_size
                        start_t = max(0, step - k_len + 1)
                        acts = [pred_history[t_p][:, step - t_p, :] for t_p in range(start_t, step + 1)]
                        ws = torch.tensor(
                            [math.exp(-ensemble_k * (step - t_p)) for t_p in range(start_t, step + 1)],
                            device="cuda:0",
                            dtype=torch.float32,
                        )
                        ws = ws / ws.sum()
                        act = (torch.stack(acts, dim=0) * ws.view(-1, 1, 1)).sum(dim=0)
                    else:
                        assert model is not None and st_mean is not None and st_std is not None and ac_mean is not None and ac_std is not None
                        if chunk is None or chunk_ptr >= exec_horizon:
                            ti0 = time.perf_counter()
                            imgs = rgb.permute(0, 3, 1, 2).float() / 255.0
                            w_imgs = (wrist.permute(0, 3, 1, 2).float() / 255.0) if wrist is not None else None
                            st_norm = (state - st_mean) / st_std
                            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                                pred_norm = model(imgs, st_norm, wrist_nchw=w_imgs).float()
                            chunk = pred_norm * ac_std + ac_mean
                            torch.cuda.synchronize()
                            infer_ms_list.append((time.perf_counter() - ti0) * 1000.0)
                            chunk_ptr = 0
                        act = chunk[:, chunk_ptr, :]
                        chunk_ptr += 1

                    last_act = act
                    rgb, state = env.step_action(act)
                    wrist = env.get_wrist_obs() if use_wrist_cam else None

                    if record_this_batch and ff is not None and ff.stdin is not None:
                        cz0 = float(env.cube_pos_local()[0, 2].item())
                        delta_cm = max(0.0, (cz0 - CUBE_REST_Z) * 100.0)
                        lifted0 = cz0 >= CUBE_REST_Z + LIFT_SUCCESS_DELTA_Z
                        az = -34.0 + 16.0 * (step / max(1, EPISODE_STEPS - 1))
                        hero = env.render_hero_frame(0, 1280, 720, az_deg=az)
                        pip_rgb = rgb[0].detach().cpu().numpy()
                        w_pip = wrist[0].detach().cpu().numpy() if wrist is not None else None
                        status = f"LIFTED (+{delta_cm:.1f} cm)" if lifted0 else f"step {step + 1:02d}/{EPISODE_STEPS}"
                        frame_arr = _annotate_eval_frame(
                            hero,
                            pip_rgb,
                            rollout_idx=b_idx + 1,
                            rollout_total=n_record_batches,
                            status_text=status,
                            lifted=lifted0,
                            infer_ms=float(np.mean(infer_ms_list[-16:])),
                            wrist_rgb=w_pip,
                            policy_label=policy_label,
                        )
                        last_frame_arr = frame_arr
                        ff.stdin.write(frame_arr.tobytes())
                        if save_still is not None and not saved_still and step == EPISODE_STEPS - 2 and lifted0:
                            from PIL import Image

                            save_still.parent.mkdir(parents=True, exist_ok=True)
                            Image.fromarray(frame_arr).save(save_still, optimize=True)
                            saved_still = True

                if record_this_batch and ff is not None and ff.stdin is not None and last_act is not None:
                    for h_i in range(18):
                        rgb, state = env.step_action(last_act)
                        wrist = env.get_wrist_obs() if use_wrist_cam else None
                        cz0 = float(env.cube_pos_local()[0, 2].item())
                        delta_cm = max(0.0, (cz0 - CUBE_REST_Z) * 100.0)
                        lifted0 = cz0 >= CUBE_REST_Z + LIFT_SUCCESS_DELTA_Z
                        az = -18.0 + 4.0 * ((h_i + 1) / 18.0)
                        hero = env.render_hero_frame(0, 1280, 720, az_deg=az)
                        pip_rgb = rgb[0].detach().cpu().numpy()
                        w_pip = wrist[0].detach().cpu().numpy() if wrist is not None else None
                        status = f"LIFTED (+{delta_cm:.1f} cm)" if lifted0 else f"HOLD ({delta_cm:.1f} cm)"
                        frame_arr = _annotate_eval_frame(
                            hero,
                            pip_rgb,
                            rollout_idx=b_idx + 1,
                            rollout_total=n_record_batches,
                            status_text=status,
                            lifted=lifted0,
                            infer_ms=float(np.mean(infer_ms_list[-16:])),
                            wrist_rgb=w_pip,
                            policy_label=policy_label,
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
        "policy_type": "smolvla" if is_smolvla else "act",
        "use_wrist_cam": use_wrist_cam,
        "ckpt_path": str(ckpt_path),
        "held_out_episodes": total_eps,
        "success_count": total_ok,
        "success_rate": round(total_ok / max(1, total_eps), 4),
        "mean_final_cube_z_m": round(float(np.mean(final_zs)), 4),
        "mean_lift_delta_m": round(float(np.mean(final_zs)) - CUBE_REST_Z, 4),
        "policy_infer_ms": round(float(np.mean(infer_ms_list)), 3),
        "wall_s": round(time.perf_counter() - t0, 2),
        "video_path": str(save_video) if save_video else None,
        "video_encoder": video_encoder,
        "still_path": str(save_still) if (save_still and saved_still) else None,
    }
    print(f"VLA_EVAL_DONE={json.dumps(res, sort_keys=True)}", flush=True)
    return res
