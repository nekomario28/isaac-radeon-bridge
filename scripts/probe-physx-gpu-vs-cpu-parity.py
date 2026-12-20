#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""1-to-1 PhysX 5 GPU (AMD Radeon via patched ZLUDA) vs PhysX 5 CPU parity & determinism suite.

Runs identical USD scenes under PhysX 5 CPU (TGS + MBP) and PhysX 5 GPU (TGS + GPU broadphase)
in isolated subprocesses and compares full-trajectory kinematics, contact forces, articulation
joint dynamics, non-convex mesh collisions, and GPU-vs-GPU repeatability:

  1. ballistics_and_bounce          - free-fall analytic check + restitution bounce trajectory parity
  2. friction_sliding               - Coulomb sliding stopping distance & full trajectory parity
  3. stacked_boxes_and_contacts     - 4-box tower stability + RigidContactView normal force parity
  4. articulation_drive_and_pendulum- 2-DoF PD-driven arm + coupled passive pendulum (ArticulationView)
  5. mesh_convex_decomp_vs_trimesh  - convexDecomposition torus vs concave triangleMesh bowl parity
  6. gpu_determinism_repeat         - fresh-subprocess GPU run-1 vs GPU run-2 exact repeatability

Usage:
  ./python.sh -B scripts/probe-physx-gpu-vs-cpu-parity.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SCENARIOS = (
    "ballistics_and_bounce",
    "friction_sliding",
    "stacked_boxes_and_contacts",
    "articulation_drive_and_pendulum",
    "mesh_convex_decomp_vs_trimesh",
)

DT = 1.0 / 60.0
GRAVITY = 9.81


def _rmse(seq_a: list[float], seq_b: list[float]) -> float:
    n = min(len(seq_a), len(seq_b))
    if n == 0:
        return float("inf")
    return math.sqrt(sum((seq_a[i] - seq_b[i]) ** 2 for i in range(n)) / n)


def _max_abs_diff(seq_a: list[float], seq_b: list[float]) -> float:
    n = min(len(seq_a), len(seq_b))
    if n == 0:
        return float("inf")
    return max(abs(seq_a[i] - seq_b[i]) for i in range(n))


def _pos_series_errors(
    traj_a: list[list[float]], traj_b: list[list[float]]
) -> tuple[float, float]:
    n = min(len(traj_a), len(traj_b))
    if n == 0:
        return float("inf"), float("inf")
    dists = [
        math.sqrt(
            (traj_a[i][0] - traj_b[i][0]) ** 2
            + (traj_a[i][1] - traj_b[i][1]) ** 2
            + (traj_a[i][2] - traj_b[i][2]) ** 2
        )
        for i in range(n)
    ]
    return math.sqrt(sum(d * d for d in dists) / n), max(dists)


def _all_finite(values: Any) -> bool:
    if isinstance(values, (int, float)):
        return math.isfinite(float(values))
    if isinstance(values, list):
        return all(_all_finite(v) for v in values)
    if isinstance(values, dict):
        return all(_all_finite(v) for v in values.values())
    return True


def evaluate_scenario_parity(
    scenario: str, gpu_data: dict[str, Any], cpu_data: dict[str, Any]
) -> dict[str, Any]:
    """Compare one scenario's GPU (ZLUDA) trace against its CPU reference trace."""
    finite_ok = _all_finite(gpu_data) and _all_finite(cpu_data)
    if not finite_ok:
        return {"scenario": scenario, "passed": False, "error": "non-finite state detected"}

    if scenario == "ballistics_and_bounce":
        pos_rmse, max_pos_err = _pos_series_errors(gpu_data["positions"], cpu_data["positions"])
        apex_gpu = float(gpu_data["bounce_apex_z"])
        apex_cpu = float(cpu_data["bounce_apex_z"])
        apex_err = abs(apex_gpu - apex_cpu)
        freefall_err_gpu = float(gpu_data["freefall_analytic_err_m"])
        freefall_err_cpu = float(cpu_data["freefall_analytic_err_m"])
        final_x_err = abs(gpu_data["positions"][-1][0] - cpu_data["positions"][-1][0])
        passed = (
            pos_rmse <= 0.03
            and max_pos_err <= 0.06
            and apex_err <= 0.04
            and apex_gpu > 0.55
            and freefall_err_gpu <= 0.04
            and freefall_err_cpu <= 0.04
            and final_x_err <= 0.06
        )
        return {
            "scenario": scenario,
            "passed": bool(passed),
            "pos_rmse_m": round(pos_rmse, 6),
            "max_pos_err_m": round(max_pos_err, 6),
            "bounce_apex_gpu_m": round(apex_gpu, 5),
            "bounce_apex_cpu_m": round(apex_cpu, 5),
            "bounce_apex_err_m": round(apex_err, 5),
            "freefall_analytic_err_gpu_m": round(freefall_err_gpu, 5),
            "freefall_analytic_err_cpu_m": round(freefall_err_cpu, 5),
            "final_x_err_m": round(final_x_err, 5),
        }

    if scenario == "friction_sliding":
        pos_rmse, max_pos_err = _pos_series_errors(gpu_data["positions"], cpu_data["positions"])
        final_x_gpu = float(gpu_data["positions"][-1][0])
        final_x_cpu = float(cpu_data["positions"][-1][0])
        final_x_err = abs(final_x_gpu - final_x_cpu)
        analytic_d = float(gpu_data["analytic_stop_x_m"])
        v_end_gpu = float(gpu_data["final_speed_mps"])
        v_end_cpu = float(cpu_data["final_speed_mps"])
        passed = (
            pos_rmse <= 0.04
            and max_pos_err <= 0.08
            and final_x_err <= 0.06
            and abs(final_x_gpu - analytic_d) <= 0.15
            and v_end_gpu <= 0.08
            and v_end_cpu <= 0.08
        )
        return {
            "scenario": scenario,
            "passed": bool(passed),
            "pos_rmse_m": round(pos_rmse, 6),
            "max_pos_err_m": round(max_pos_err, 6),
            "final_x_gpu_m": round(final_x_gpu, 5),
            "final_x_cpu_m": round(final_x_cpu, 5),
            "analytic_stop_x_m": round(analytic_d, 5),
            "final_x_err_m": round(final_x_err, 5),
            "final_speed_gpu_mps": round(v_end_gpu, 5),
            "final_speed_cpu_mps": round(v_end_cpu, 5),
        }

    if scenario == "stacked_boxes_and_contacts":
        box_errs = []
        for g_pos, c_pos in zip(gpu_data["final_box_positions"], cpu_data["final_box_positions"]):
            box_errs.append(
                math.sqrt(
                    (g_pos[0] - c_pos[0]) ** 2
                    + (g_pos[1] - c_pos[1]) ** 2
                    + (g_pos[2] - c_pos[2]) ** 2
                )
            )
        max_box_err = max(box_errs) if box_errs else float("inf")
        top_z_gpu = float(gpu_data["final_box_positions"][-1][2])
        top_z_cpu = float(cpu_data["final_box_positions"][-1][2])
        force_gpu = float(gpu_data["bottom_contact_force_n"])
        force_cpu = float(cpu_data["bottom_contact_force_n"])
        expected_w = float(gpu_data["expected_stack_weight_n"])
        force_rel_err = abs(force_gpu - force_cpu) / max(abs(force_cpu), 1.0)
        gpu_weight_rel_err = abs(force_gpu - expected_w) / max(expected_w, 1.0)
        passed = (
            len(box_errs) == 4
            and max_box_err <= 0.03
            and 1.34 <= top_z_gpu <= 1.46
            and 1.34 <= top_z_cpu <= 1.46
            and force_rel_err <= 0.15
            and gpu_weight_rel_err <= 0.15
        )
        return {
            "scenario": scenario,
            "passed": bool(passed),
            "max_box_pos_err_m": round(max_box_err, 6),
            "top_box_z_gpu_m": round(top_z_gpu, 5),
            "top_box_z_cpu_m": round(top_z_cpu, 5),
            "bottom_contact_force_gpu_n": round(force_gpu, 3),
            "bottom_contact_force_cpu_n": round(force_cpu, 3),
            "expected_stack_weight_n": round(expected_w, 3),
            "contact_force_rel_err": round(force_rel_err, 5),
        }

    if scenario == "articulation_drive_and_pendulum":
        q0_gpu = [step[0] for step in gpu_data["dof_positions"]]
        q0_cpu = [step[0] for step in cpu_data["dof_positions"]]
        q1_gpu = [step[1] for step in gpu_data["dof_positions"]]
        q1_cpu = [step[1] for step in cpu_data["dof_positions"]]
        q0_rmse = _rmse(q0_gpu, q0_cpu)
        q1_rmse = _rmse(q1_gpu, q1_cpu)
        max_q_err = max(_max_abs_diff(q0_gpu, q0_cpu), _max_abs_diff(q1_gpu, q1_cpu))
        target = float(gpu_data["target_q0_rad"])
        q0_track_err_gpu = abs(q0_gpu[-1] - target)
        q0_track_err_cpu = abs(q0_cpu[-1] - target)
        passed = (
            q0_rmse <= 0.03
            and q1_rmse <= 0.06
            and max_q_err <= 0.12
            and q0_track_err_gpu <= 0.08
            and q0_track_err_cpu <= 0.08
        )
        return {
            "scenario": scenario,
            "passed": bool(passed),
            "q0_rmse_rad": round(q0_rmse, 6),
            "q1_rmse_rad": round(q1_rmse, 6),
            "max_joint_err_rad": round(max_q_err, 6),
            "q0_final_gpu_rad": round(q0_gpu[-1], 5),
            "q0_final_cpu_rad": round(q0_cpu[-1], 5),
            "q1_final_gpu_rad": round(q1_gpu[-1], 5),
            "q1_final_cpu_rad": round(q1_cpu[-1], 5),
        }

    if scenario == "mesh_convex_decomp_vs_trimesh":
        z_gpu = float(gpu_data["final_pos"][2])
        z_cpu = float(cpu_data["final_pos"][2])
        z_err = abs(z_gpu - z_cpu)
        r_gpu = math.hypot(gpu_data["final_pos"][0], gpu_data["final_pos"][1])
        r_cpu = math.hypot(cpu_data["final_pos"][0], cpu_data["final_pos"][1])
        r_err = abs(r_gpu - r_cpu)
        # Early free-fall trajectory before contact should match closely too
        early_rmse, _ = _pos_series_errors(
            gpu_data["positions"][:15], cpu_data["positions"][:15]
        )
        passed = (
            0.48 <= z_gpu <= 0.85
            and 0.48 <= z_cpu <= 0.85
            and z_err <= 0.05
            and r_err <= 0.15
            and early_rmse <= 0.02
            and float(gpu_data["final_speed_mps"]) <= 0.35
        )
        return {
            "scenario": scenario,
            "passed": bool(passed),
            "final_z_gpu_m": round(z_gpu, 5),
            "final_z_cpu_m": round(z_cpu, 5),
            "final_z_err_m": round(z_err, 5),
            "final_r_gpu_m": round(r_gpu, 5),
            "final_r_cpu_m": round(r_cpu, 5),
            "final_r_err_m": round(r_err, 5),
            "early_freefall_rmse_m": round(early_rmse, 6),
            "final_speed_gpu_mps": round(float(gpu_data["final_speed_mps"]), 5),
        }

    raise ValueError(f"Unknown scenario: {scenario}")


def evaluate_gpu_determinism(
    run1: dict[str, Any], run2: dict[str, Any]
) -> dict[str, Any]:
    q0_1 = [step[0] for step in run1["dof_positions"]]
    q0_2 = [step[0] for step in run2["dof_positions"]]
    q1_1 = [step[1] for step in run1["dof_positions"]]
    q1_2 = [step[1] for step in run2["dof_positions"]]
    v0_1 = [step[0] for step in run1["dof_velocities"]]
    v0_2 = [step[0] for step in run2["dof_velocities"]]
    v1_1 = [step[1] for step in run1["dof_velocities"]]
    v1_2 = [step[1] for step in run2["dof_velocities"]]
    max_q_diff = max(_max_abs_diff(q0_1, q0_2), _max_abs_diff(q1_1, q1_2))
    max_v_diff = max(_max_abs_diff(v0_1, v0_2), _max_abs_diff(v1_1, v1_2))
    passed = _all_finite(run1) and _all_finite(run2) and max_q_diff <= 1e-4 and max_v_diff <= 1e-3
    return {
        "scenario": "gpu_determinism_repeat",
        "passed": bool(passed),
        "max_joint_diff_rad": round(max_q_diff, 8),
        "max_vel_diff_radps": round(max_v_diff, 8),
    }


def _make_torus(major_r: float = 0.25, minor_r: float = 0.08, seg_u: int = 20, seg_v: int = 12):
    pts = []
    for i in range(seg_u):
        u = 2.0 * math.pi * i / seg_u
        cu, su = math.cos(u), math.sin(u)
        for j in range(seg_v):
            v = 2.0 * math.pi * j / seg_v
            cv, sv = math.cos(v), math.sin(v)
            r = major_r + minor_r * cv
            pts.append((r * cu, r * su, minor_r * sv))
    indices = []
    counts = []
    for i in range(seg_u):
        ni = (i + 1) % seg_u
        for j in range(seg_v):
            nj = (j + 1) % seg_v
            a = i * seg_v + j
            b = ni * seg_v + j
            c = ni * seg_v + nj
            d = i * seg_v + nj
            indices.extend([a, b, c, a, c, d])
            counts.extend([3, 3])
    return pts, counts, indices


def _apply_physics_material(stage, mat_path: str, prim, mu_s: float, mu_d: float, restitution: float):
    from pxr import UsdPhysics, UsdShade

    mat = UsdShade.Material.Define(stage, mat_path)
    pmat = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pmat.CreateStaticFrictionAttr(mu_s)
    pmat.CreateDynamicFrictionAttr(mu_d)
    pmat.CreateRestitutionAttr(restitution)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")


def _run_worker(scenarios: list[str], backend: str, out_file: str | None = None) -> int:
    import traceback

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
    rc = 0
    try:
        import carb.settings
        import numpy as np
        import omni.physics.tensors
        import omni.physx
        import omni.usd
        from omni.physx.scripts import physicsUtils
        from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics, UsdUtils, Vt

        use_gpu = backend == "gpu"
        wp = None
        if use_gpu:
            import warp as wp

            wp.init()

        settings = carb.settings.get_settings()
        settings.set("/physics/suppressReadback", use_gpu)
        settings.set("/physics/cudaDevice", 0 if use_gpu else -1)
        settings.set("/persistent/physics/useGpu", use_gpu)

        ctx = omni.usd.get_context()
        physx_sim = omni.physx.get_physx_simulation_interface()

        def _to_numpy(arr) -> np.ndarray:
            if use_gpu and hasattr(arr, "numpy"):
                assert wp is not None
                wp.synchronize()
                return np.array(arr.numpy(), dtype=np.float64, copy=True)
            return np.array(arr, dtype=np.float64, copy=True)

        def _make_tensor(arr_np: np.ndarray):
            if use_gpu:
                assert wp is not None
                return wp.array(arr_np, device="cuda:0")
            return arr_np

        def _start_stage_sim(stage):
            for _ in range(2):
                app.update()
            stage_id = UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
            attached = bool(physx_sim.attach_stage(stage_id))
            if not attached:
                raise RuntimeError(f"PhysX attach_stage returned false for stage_id={stage_id}")
            physx_sim.simulate(DT, 0.0)
            physx_sim.fetch_results()
            sim_view = omni.physics.tensors.create_simulation_view("warp" if use_gpu else "numpy")
            sim_view.set_subspace_roots("/World")
            return stage_id, sim_view

        def _assert_backend_device(tensor_obj, scenario_name: str) -> str:
            if use_gpu:
                dev = str(getattr(tensor_obj, "device", ""))
                if not dev.startswith("cuda"):
                    raise RuntimeError(
                        f"Expected GPU tensor device (cuda:*) for scenario={scenario_name}, got '{dev}'"
                    )
                return dev
            return "cpu"

        worker_results: dict[str, dict[str, Any]] = {}

        for scenario in scenarios:
            ctx.new_stage()
            stage = ctx.get_stage()
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
            UsdGeom.SetStageMetersPerUnit(stage, 1.0)

            scene = UsdPhysics.Scene.Define(stage, Sdf.Path("/World/PhysicsScene"))
            scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
            scene.CreateGravityMagnitudeAttr().Set(GRAVITY)
            px_scene = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
            px_scene.CreateEnableGPUDynamicsAttr(use_gpu)
            px_scene.CreateBroadphaseTypeAttr("GPU" if use_gpu else "MBP")
            px_scene.CreateSolverTypeAttr("TGS")
            px_scene.CreateTimeStepsPerSecondAttr(60)
            px_scene.CreateEnableCCDAttr(False)

            physicsUtils.add_ground_plane(stage, "/World/GroundPlane", "Z", 50.0, Gf.Vec3f(0.0), Gf.Vec3f(0.5))
            ground_col = stage.GetPrimAtPath("/World/GroundPlane/CollisionPlane")
            if not ground_col or not ground_col.IsValid():
                ground_col = stage.GetPrimAtPath("/World/GroundPlane")

            out: dict[str, Any] = {"scenario": scenario, "backend": backend, "use_gpu": use_gpu}

            try:
                if scenario == "ballistics_and_bounce":
                    _apply_physics_material(stage, "/World/MatBounce", ground_col, 0.05, 0.05, 0.60)
                    sp = UsdGeom.Sphere.Define(stage, "/World/Ball")
                    sp.CreateRadiusAttr(0.25)
                    sp.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 2.0))
                    UsdPhysics.RigidBodyAPI.Apply(sp.GetPrim())
                    UsdPhysics.CollisionAPI.Apply(sp.GetPrim())
                    UsdPhysics.MassAPI.Apply(sp.GetPrim()).CreateMassAttr(1.0)
                    _apply_physics_material(stage, "/World/MatBall", sp.GetPrim(), 0.05, 0.05, 0.60)

                    _, sim_view = _start_stage_sim(stage)
                    rb_view = sim_view.create_rigid_body_view("/World/Ball")
                    out["tensor_device"] = _assert_backend_device(rb_view.get_transforms(), scenario)

                    # Set exact identical t=0 state via tensor API on both GPU and CPU
                    idx0 = _make_tensor(np.array([0], dtype=np.int32))
                    tf_init = _make_tensor(np.array([[0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32))
                    vel_init = _make_tensor(np.array([[1.5, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32))
                    rb_view.set_transforms(tf_init, idx0)
                    rb_view.set_velocities(vel_init, idx0)

                    positions: list[list[float]] = []
                    for k in range(90):
                        physx_sim.simulate(DT, float(k + 1) * DT)
                        physx_sim.fetch_results()
                        tf = _to_numpy(rb_view.get_transforms())[0]
                        positions.append([float(tf[0]), float(tf[1]), float(tf[2])])

                    t_check = 24 * DT
                    z_analytic = 2.0 - 0.5 * GRAVITY * t_check * t_check
                    freefall_err = abs(positions[23][2] - z_analytic)
                    min_idx = min(range(len(positions)), key=lambda i: positions[i][2])
                    bounce_apex = max(p[2] for p in positions[min_idx:])
                    out.update(
                        {
                            "positions": positions,
                            "freefall_analytic_err_m": freefall_err,
                            "bounce_apex_z": bounce_apex,
                        }
                    )

                elif scenario == "friction_sliding":
                    mu = 0.40
                    v0 = 3.0
                    _apply_physics_material(stage, "/World/MatSlideFloor", ground_col, mu, mu, 0.0)
                    box = UsdGeom.Cube.Define(stage, "/World/SlideBox")
                    box.CreateSizeAttr(0.5)
                    box.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.25))
                    UsdPhysics.RigidBodyAPI.Apply(box.GetPrim())
                    UsdPhysics.CollisionAPI.Apply(box.GetPrim())
                    UsdPhysics.MassAPI.Apply(box.GetPrim()).CreateMassAttr(2.0)
                    _apply_physics_material(stage, "/World/MatSlideBox", box.GetPrim(), mu, mu, 0.0)

                    _, sim_view = _start_stage_sim(stage)
                    rb_view = sim_view.create_rigid_body_view("/World/SlideBox")
                    out["tensor_device"] = _assert_backend_device(rb_view.get_transforms(), scenario)

                    idx0 = _make_tensor(np.array([0], dtype=np.int32))
                    tf_init = _make_tensor(np.array([[0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32))
                    vel_init = _make_tensor(np.array([[v0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32))
                    rb_view.set_transforms(tf_init, idx0)
                    rb_view.set_velocities(vel_init, idx0)

                    positions = []
                    for k in range(120):
                        physx_sim.simulate(DT, float(k + 1) * DT)
                        physx_sim.fetch_results()
                        tf = _to_numpy(rb_view.get_transforms())[0]
                        positions.append([float(tf[0]), float(tf[1]), float(tf[2])])

                    p_prev = positions[-2]
                    p_last = positions[-1]
                    v_end = math.sqrt(sum((p_last[i] - p_prev[i]) ** 2 for i in range(3))) / DT
                    out.update(
                        {
                            "positions": positions,
                            "analytic_stop_x_m": (v0 * v0) / (2.0 * mu * GRAVITY),
                            "final_speed_mps": v_end,
                        }
                    )

                elif scenario == "stacked_boxes_and_contacts":
                    _apply_physics_material(stage, "/World/MatStackFloor", ground_col, 0.60, 0.60, 0.0)
                    for i in range(4):
                        c = UsdGeom.Cube.Define(stage, f"/World/StackBox_{i}")
                        c.CreateSizeAttr(0.4)
                        c.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.20 + 0.40 * i))
                        UsdPhysics.RigidBodyAPI.Apply(c.GetPrim())
                        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
                        UsdPhysics.MassAPI.Apply(c.GetPrim()).CreateMassAttr(1.0)
                        _apply_physics_material(stage, f"/World/MatStack_{i}", c.GetPrim(), 0.60, 0.60, 0.0)
                        # Keep boxes awake so steady-state contact forces are reported identically on CPU & GPU
                        PhysxSchema.PhysxRigidBodyAPI.Apply(c.GetPrim()).CreateSleepThresholdAttr(0.0)
                        cr = PhysxSchema.PhysxContactReportAPI.Apply(c.GetPrim())
                        cr.CreateThresholdAttr(0.0)

                    stage_id, sim_view = _start_stage_sim(stage)
                    rb_views = [sim_view.create_rigid_body_view(f"/World/StackBox_{i}") for i in range(4)]
                    contact_views = [
                        sim_view.create_rigid_contact_view(
                            f"/World/StackBox_{i}", filter_patterns=[], max_contact_data_count=16
                        )
                        for i in range(4)
                    ]
                    out["tensor_device"] = _assert_backend_device(rb_views[0].get_transforms(), scenario)

                    force_samples: list[float] = []
                    for k in range(120):
                        physx_sim.simulate(DT, float(k + 1) * DT)
                        physx_sim.fetch_results()
                        if k >= 90:
                            # By Newton's 3rd law, internal box-box contact forces cancel; sum = total floor support = 4*m*g
                            total_fz = sum(
                                float(_to_numpy(cv.get_net_contact_forces(dt=DT))[0, 2]) for cv in contact_views
                            )
                            force_samples.append(total_fz)
                    final_positions = []
                    for rv in rb_views:
                        tf = _to_numpy(rv.get_transforms())[0]
                        final_positions.append([float(tf[0]), float(tf[1]), float(tf[2])])
                    avg_force = float(sum(force_samples) / max(len(force_samples), 1))
                    out.update(
                        {
                            "stage_id": int(stage_id),
                            "final_box_positions": final_positions,
                            "bottom_contact_force_n": avg_force,
                            "expected_stack_weight_n": 4.0 * 1.0 * GRAVITY,
                        }
                    )

                elif scenario == "articulation_drive_and_pendulum":
                    root = UsdGeom.Xform.Define(stage, "/World/Arm")
                    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())

                    base = UsdGeom.Cube.Define(stage, "/World/Arm/Base")
                    base.CreateSizeAttr(0.3)
                    base.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 1.5))
                    UsdPhysics.RigidBodyAPI.Apply(base.GetPrim())
                    UsdPhysics.CollisionAPI.Apply(base.GetPrim())
                    UsdPhysics.MassAPI.Apply(base.GetPrim()).CreateMassAttr(5.0)

                    fixed = UsdPhysics.FixedJoint.Define(stage, "/World/Arm/FixedBase")
                    fixed.CreateBody1Rel().SetTargets(["/World/Arm/Base"])
                    fixed.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 1.5))
                    fixed.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))

                    link0 = UsdGeom.Cube.Define(stage, "/World/Arm/Link0")
                    link0.CreateSizeAttr(0.2)
                    link0.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 1.85))
                    UsdPhysics.RigidBodyAPI.Apply(link0.GetPrim())
                    UsdPhysics.CollisionAPI.Apply(link0.GetPrim())
                    UsdPhysics.MassAPI.Apply(link0.GetPrim()).CreateMassAttr(1.0)

                    j0 = UsdPhysics.RevoluteJoint.Define(stage, "/World/Arm/Joint0")
                    j0.CreateAxisAttr("Y")
                    j0.CreateBody0Rel().SetTargets(["/World/Arm/Base"])
                    j0.CreateBody1Rel().SetTargets(["/World/Arm/Link0"])
                    j0.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.20))
                    j0.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, -0.15))
                    drv0 = UsdPhysics.DriveAPI.Apply(j0.GetPrim(), "angular")
                    drv0.CreateTypeAttr("force")
                    drv0.CreateStiffnessAttr(400.0)
                    drv0.CreateDampingAttr(40.0)
                    drv0.CreateMaxForceAttr(500.0)
                    drv0.CreateTargetPositionAttr(0.0)

                    link1 = UsdGeom.Cube.Define(stage, "/World/Arm/Link1")
                    link1.CreateSizeAttr(0.16)
                    link1.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 2.15))
                    UsdPhysics.RigidBodyAPI.Apply(link1.GetPrim())
                    UsdPhysics.CollisionAPI.Apply(link1.GetPrim())
                    UsdPhysics.MassAPI.Apply(link1.GetPrim()).CreateMassAttr(0.6)

                    j1 = UsdPhysics.RevoluteJoint.Define(stage, "/World/Arm/Joint1")
                    j1.CreateAxisAttr("Y")
                    j1.CreateBody0Rel().SetTargets(["/World/Arm/Link0"])
                    j1.CreateBody1Rel().SetTargets(["/World/Arm/Link1"])
                    j1.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.15))
                    j1.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, -0.15))
                    drv1 = UsdPhysics.DriveAPI.Apply(j1.GetPrim(), "angular")
                    drv1.CreateTypeAttr("force")
                    drv1.CreateStiffnessAttr(0.0)
                    drv1.CreateDampingAttr(0.5)
                    drv1.CreateMaxForceAttr(50.0)
                    drv1.CreateTargetPositionAttr(0.0)

                    _, sim_view = _start_stage_sim(stage)
                    art_view = sim_view.create_articulation_view("/World/Arm")
                    out["tensor_device"] = _assert_backend_device(art_view.get_dof_positions(), scenario)

                    target_q0 = 0.75
                    if use_gpu:
                        assert wp is not None
                        targets = wp.array([[target_q0, 0.0]], dtype=wp.float32, device="cuda:0")
                        indices = wp.array([0], dtype=wp.int32, device="cuda:0")
                    else:
                        targets = np.array([[target_q0, 0.0]], dtype=np.float32)
                        indices = np.array([0], dtype=np.int32)
                    art_view.set_dof_position_targets(targets, indices)

                    dof_positions: list[list[float]] = []
                    dof_velocities: list[list[float]] = []
                    for k in range(120):
                        physx_sim.simulate(DT, float(k) * DT)
                        physx_sim.fetch_results()
                        q = _to_numpy(art_view.get_dof_positions())[0]
                        dq = _to_numpy(art_view.get_dof_velocities())[0]
                        dof_positions.append([float(q[0]), float(q[1])])
                        dof_velocities.append([float(dq[0]), float(dq[1])])
                    out.update(
                        {
                            "target_q0_rad": target_q0,
                            "dof_positions": dof_positions,
                            "dof_velocities": dof_velocities,
                        }
                    )

                elif scenario == "mesh_convex_decomp_vs_trimesh":
                    n = 24
                    pts, counts, idx = [], [], []
                    for i in range(n + 1):
                        for j in range(n + 1):
                            x = (i / n - 0.5) * 4.0
                            y = (j / n - 0.5) * 4.0
                            z = 0.50 + 0.15 * (x * x + y * y)
                            pts.append(Gf.Vec3f(x, y, z))
                    for i in range(n):
                        for j in range(n):
                            a = i * (n + 1) + j
                            b = a + 1
                            c = a + (n + 1) + 1
                            d = a + (n + 1)
                            idx.extend([a, d, c, a, c, b])
                            counts.extend([3, 3])
                    bowl = UsdGeom.Mesh.Define(stage, "/World/BowlTrimesh")
                    bowl.CreatePointsAttr(Vt.Vec3fArray(pts))
                    bowl.CreateFaceVertexCountsAttr(Vt.IntArray(counts))
                    bowl.CreateFaceVertexIndicesAttr(Vt.IntArray(idx))
                    UsdPhysics.CollisionAPI.Apply(bowl.GetPrim())
                    UsdPhysics.MeshCollisionAPI.Apply(bowl.GetPrim()).CreateApproximationAttr().Set("none")
                    _apply_physics_material(stage, "/World/MatBowl", bowl.GetPrim(), 0.50, 0.50, 0.05)

                    t_pts, t_counts, t_idx = _make_torus()
                    torus = UsdGeom.Mesh.Define(stage, "/World/DynTorus")
                    torus.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in t_pts]))
                    torus.CreateFaceVertexCountsAttr(Vt.IntArray(t_counts))
                    torus.CreateFaceVertexIndicesAttr(Vt.IntArray(t_idx))
                    UsdGeom.Xformable(torus.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(0.05, 0.02, 1.10))
                    UsdPhysics.RigidBodyAPI.Apply(torus.GetPrim())
                    UsdPhysics.CollisionAPI.Apply(torus.GetPrim())
                    UsdPhysics.MeshCollisionAPI.Apply(torus.GetPrim()).CreateApproximationAttr().Set(
                        "convexDecomposition"
                    )
                    _apply_physics_material(stage, "/World/MatTorus", torus.GetPrim(), 0.50, 0.50, 0.05)

                    _, sim_view = _start_stage_sim(stage)
                    rb_view = sim_view.create_rigid_body_view("/World/DynTorus")
                    out["tensor_device"] = _assert_backend_device(rb_view.get_transforms(), scenario)

                    positions = []
                    for k in range(120):
                        physx_sim.simulate(DT, float(k) * DT)
                        physx_sim.fetch_results()
                        tf = _to_numpy(rb_view.get_transforms())[0]
                        positions.append([float(tf[0]), float(tf[1]), float(tf[2])])

                    p_prev = positions[-2]
                    p_last = positions[-1]
                    v_end = math.sqrt(sum((p_last[i] - p_prev[i]) ** 2 for i in range(3))) / DT
                    out.update(
                        {
                            "positions": positions,
                            "final_pos": p_last,
                            "final_speed_mps": v_end,
                        }
                    )
                else:
                    raise ValueError(f"Unknown scenario: {scenario}")
            finally:
                try:
                    physx_sim.detach_stage()
                except Exception:
                    pass

            worker_results[scenario] = out

        payload = json.dumps(worker_results, separators=(",", ":"))
        if out_file:
            Path(out_file).write_text(payload, encoding="utf-8")
        else:
            print("PHYSX_PARITY_WORKER=" + payload, flush=True)
    except Exception:
        traceback.print_exc(file=sys.stderr)
        rc = 1
    finally:
        app.close()
        os._exit(rc)
    return rc


def _invoke_worker_batch(scenarios: list[str], backend: str) -> dict[str, dict[str, Any]]:
    import tempfile

    with tempfile.TemporaryDirectory(prefix=f"physx-parity-{backend}-") as td:
        out_path = Path(td) / "worker.json"
        log_path = Path(td) / "worker.log"
        cmd = [
            sys.executable,
            "-B",
            str(Path(__file__).resolve()),
            "--worker",
            "--scenarios",
            ",".join(scenarios),
            "--backend",
            backend,
            "--out-file",
            str(out_path),
        ]
        # Use posix_spawn (vfork+exec, never fork) so LD_PRELOAD background threads cannot deadlock child startup.
        file_actions = [
            (os.POSIX_SPAWN_OPEN, 1, str(log_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600),
            (os.POSIX_SPAWN_DUP2, 1, 2),
        ]
        pid = os.posix_spawn(cmd[0], cmd, os.environ, file_actions=file_actions)
        deadline = time.monotonic() + 180.0
        rc = -1
        while True:
            wpid, status = os.waitpid(pid, os.WNOHANG)
            if wpid == pid:
                rc = os.waitstatus_to_exitcode(status)
                break
            if time.monotonic() > deadline:
                try:
                    os.kill(pid, 9)
                    os.waitpid(pid, 0)
                except OSError:
                    pass
                raise TimeoutError(f"Worker timed out after 180s for backend={backend}")
            time.sleep(0.05)
        if rc == 0 and out_path.is_file():
            return json.loads(out_path.read_text(encoding="utf-8"))
        tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-35:])
        raise RuntimeError(
            f"Worker failed for scenarios={scenarios} backend={backend} rc={rc}:\n{tail}"
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--scenarios", help="Comma-separated scenarios for worker mode")
    parser.add_argument("--backend", choices=["gpu", "cpu"])
    parser.add_argument("--out-file", help="Path to write worker JSON payload")
    parser.add_argument("--only", help="Comma-separated subset of scenarios")
    parser.add_argument("--json-out", help="Optional path to write JSON parity report")
    args = parser.parse_args()

    if args.worker:
        if not args.scenarios or not args.backend:
            raise SystemExit("--worker requires --scenarios and --backend")
        req = [s.strip() for s in args.scenarios.split(",") if s.strip()]
        for s in req:
            if s not in SCENARIOS:
                raise SystemExit(f"Unknown scenario in --scenarios: {s}")
        return _run_worker(req, args.backend, out_file=args.out_file)

    selected = list(SCENARIOS)
    if args.only:
        selected = [s.strip() for s in args.only.split(",") if s.strip()]
        for s in selected:
            if s not in SCENARIOS:
                raise SystemExit(f"Unknown scenario in --only: {s}")

    t0 = time.perf_counter()
    print(f"[physx-parity] Running {len(selected)} scenarios on PhysX 5 CPU (TGS/MBP)...", flush=True)
    cpu_batch = _invoke_worker_batch(selected, "cpu")
    print(f"[physx-parity] Running {len(selected)} scenarios on PhysX 5 GPU (TGS/GPU via ZLUDA)...", flush=True)
    gpu_batch = _invoke_worker_batch(selected, "gpu")

    results: dict[str, dict[str, Any]] = {}
    for scenario in selected:
        r = evaluate_scenario_parity(scenario, gpu_batch[scenario], cpu_batch[scenario])
        r["gpu_tensor_device"] = gpu_batch[scenario].get("tensor_device", "")
        r["cpu_tensor_device"] = cpu_batch[scenario].get("tensor_device", "")
        results[scenario] = r
        print(
            f"[physx-parity] {'PASS' if r['passed'] else 'FAIL'} {scenario} "
            f"(gpu={r['gpu_tensor_device']}, cpu={r['cpu_tensor_device']})",
            flush=True,
        )

    if "articulation_drive_and_pendulum" in gpu_batch:
        print("[physx-parity] Running fresh-subprocess GPU determinism repeat...", flush=True)
        gpu_repeat = _invoke_worker_batch(["articulation_drive_and_pendulum"], "gpu")[
            "articulation_drive_and_pendulum"
        ]
        det = evaluate_gpu_determinism(gpu_batch["articulation_drive_and_pendulum"], gpu_repeat)
        det["gpu_tensor_device"] = gpu_repeat.get("tensor_device", "")
        results["gpu_determinism_repeat"] = det
        print(
            f"[physx-parity] {'PASS' if det['passed'] else 'FAIL'} gpu_determinism_repeat "
            f"(max_joint_diff={det['max_joint_diff_rad']} rad)",
            flush=True,
        )

    all_pass = bool(results) and all(bool(r.get("passed")) for r in results.values())
    report = {
        "comparison_reference": (
            "PhysX 5 CPU (TGS/MBP) on local host vs PhysX 5 GPU (TGS/GPU) on AMD Radeon via patched ZLUDA; "
            "no NVIDIA GPU reference is present on this host."
        ),
        "dt_s": DT,
        "duration_s": round(time.perf_counter() - t0, 2),
        "scenarios": results,
        "passed_count": sum(1 for r in results.values() if r.get("passed")),
        "total_count": len(results),
        "all_pass": all_pass,
    }
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("PHYSX_GPU_CPU_PARITY=" + json.dumps(report, sort_keys=True), flush=True)
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
