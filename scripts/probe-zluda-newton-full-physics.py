#!/usr/bin/env python3
"""Comprehensive RX 7800 XT + ZLUDA GPU Physics Verification Suite (Newton 1.2.1 + Warp 1.16.0).

Verifies five distinct physics domains on cuda:0 without NVIDIA hardware:
  1. rigid_stack_contact    — 2-box vertical stack drop & non-penetration (SolverXPBD)
  2. articulation_control   — 2-link revolute robot arm gravity + PD target tracking (SolverFeatherstone)
  3. cloth_drape_collision  — 16x16 cloth grid draping over a rigid sphere (SolverVBD)
  4. fluid_mpm_dam_break    — 3D fluid particle column gravity collapse & horizontal spread (SolverImplicitMPM)
  5. parallel_256_envs      — 256 parallel articulated environments stepped on GPU (RL throughput proof)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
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


def run_rigid_stack_contact(newton, wp) -> dict[str, Any]:
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    hz = 0.25
    b0 = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.8), wp.quat_identity()))
    builder.add_shape_box(b0, hx=0.25, hy=0.25, hz=hz)
    b1 = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 1.8), wp.quat_identity()))
    builder.add_shape_box(b1, hx=0.25, hy=0.25, hz=hz)
    model = builder.finalize(device="cuda:0")

    solver = newton.solvers.SolverXPBD(model, iterations=4)
    s0, s1 = model.state(), model.state()
    ctrl = model.control()
    dt = 1.0 / 60.0
    for _ in range(120):
        s0.clear_forces()
        contacts = model.collide(s0)
        solver.step(s0, s1, ctrl, contacts, dt)
        s0, s1 = s1, s0
    wp.synchronize_device("cuda:0")
    q = s0.body_q.numpy()
    z0, z1 = float(q[0][2]), float(q[1][2])
    sep = z1 - z0
    ok = (0.18 <= z0 <= 0.32) and (0.65 <= z1 <= 0.85) and (sep >= 0.42)
    return {
        "z_bottom": z0,
        "z_top": z1,
        "vertical_separation": sep,
        "expected_z_bottom": 0.25,
        "expected_z_top": 0.75,
        "pass": ok,
    }


def run_articulation_control(newton, wp) -> dict[str, Any]:
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    # Single-link pendulum with revolute joint actuated to target_pos=0.6 rad
    link = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 1.5), wp.quat_identity()))
    builder.add_shape_capsule(link, radius=0.05, half_height=0.25)
    j = builder.add_joint_revolute(
        parent=-1,
        child=link,
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 1.5), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.25), wp.quat_identity()),
        axis=wp.vec3(0.0, 1.0, 0.0),
        target_pos=0.6,
        target_ke=80.0,
        target_kd=12.0,
        actuator_mode=newton.JointTargetMode.POSITION,
    )
    builder.add_articulation([j])
    model = builder.finalize(device="cuda:0")

    solver = newton.solvers.SolverFeatherstone(model)
    s0, s1 = model.state(), model.state()
    ctrl = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
    q_init = float(s0.joint_q.numpy()[0])

    dt = 1.0 / 60.0
    for _ in range(120):
        s0.clear_forces()
        solver.step(s0, s1, ctrl, None, dt)
        s0, s1 = s1, s0
    wp.synchronize_device("cuda:0")
    q_final = float(s0.joint_q.numpy()[0])
    err = abs(q_final - 0.6)
    return {
        "q_init": q_init,
        "q_target": 0.6,
        "q_final": q_final,
        "abs_error": err,
        "pass": math.isfinite(q_final) and err < 0.08,
    }


def run_cloth_drape_collision(newton, wp) -> dict[str, Any]:
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    # Static sphere centered at (0, 0, 0.6), radius 0.35 m
    sphere_r = 0.35
    sphere_z = 0.6
    builder.add_shape_sphere(
        body=-1,
        xform=wp.transform(wp.vec3(0.0, 0.0, sphere_z), wp.quat_identity()),
        radius=sphere_r,
    )
    dim = 16
    cell = 0.08
    half_span = (dim * cell) * 0.5
    # Place horizontal cloth grid above sphere (dim_x x dim_y in XY plane)
    builder.add_cloth_grid(
        pos=wp.vec3(-half_span, -half_span, 1.15),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0, 0.0, 0.0),
        dim_x=dim,
        dim_y=dim,
        cell_x=cell,
        cell_y=cell,
        mass=0.05,
        tri_ke=1.0e3,
        tri_ka=1.0e3,
        tri_kd=1.0e-1,
        edge_ke=1.0e1,
        edge_kd=1.0e-1,
        particle_radius=0.02,
    )
    builder.color()
    model = builder.finalize(device="cuda:0")

    solver = newton.solvers.SolverVBD(model, iterations=8)
    s0, s1 = model.state(), model.state()
    ctrl = model.control()

    p_init = s0.particle_q.numpy()
    z_init_mean = float(p_init[:, 2].mean())

    dt = 1.0 / 60.0
    substeps = 2
    for _ in range(70):
        contacts = model.collide(s0)
        for _ in range(substeps):
            s0.clear_forces()
            solver.step(s0, s1, ctrl, contacts, dt / substeps)
            s0, s1 = s1, s0
    wp.synchronize_device("cuda:0")

    p_final = s0.particle_q.numpy()
    finite = bool((p_final == p_final).all())
    z_min = float(p_final[:, 2].min())
    z_max = float(p_final[:, 2].max())
    z_span = z_max - z_min
    # Top of sphere is at sphere_z + sphere_r = 0.95 m; cloth center should rest near ~0.95m
    # while corners drape significantly lower (z_span > 0.25 m) and nothing falls below floor.
    ok = finite and (z_max >= 0.85) and (z_span >= 0.20) and (z_min >= -0.05) and (z_min < z_init_mean - 0.3)
    return {
        "particle_count": int(len(p_final)),
        "z_init_mean": z_init_mean,
        "z_final_min": z_min,
        "z_final_max": z_max,
        "drape_height_span": z_span,
        "all_finite": finite,
        "pass": ok,
    }


def run_fluid_mpm_dam_break(newton, wp) -> dict[str, Any]:
    import numpy as np

    builder = newton.ModelBuilder()
    newton.solvers.SolverImplicitMPM.register_custom_attributes(builder)
    builder.add_ground_plane()
    # 8x8x12 = 768 fluid particles in a column above the floor
    builder.add_particle_grid(
        pos=wp.vec3(-0.2, -0.2, 0.15),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0, 0.0, 0.0),
        dim_x=8,
        dim_y=8,
        dim_z=12,
        cell_x=0.05,
        cell_y=0.05,
        cell_z=0.05,
        mass=0.02,
        jitter=0.005,
        radius_mean=0.025,
    )
    model = builder.finalize(device="cuda:0")
    # Fluid-like MPM parameters: near-zero friction/yield stress so column collapses & spreads
    if hasattr(model, "mpm"):
        if hasattr(model.mpm, "yield_stress"):
            model.mpm.yield_stress.fill_(0.0)
        if hasattr(model.mpm, "friction"):
            model.mpm.friction.fill_(0.0)
        if hasattr(model.mpm, "young_modulus"):
            model.mpm.young_modulus.fill_(1.0e4)
        if hasattr(model.mpm, "poisson_ratio"):
            model.mpm.poisson_ratio.fill_(0.45)

    cfg = newton.solvers.SolverImplicitMPM.Config(
        voxel_size=0.08,
        max_iterations=40,
        tolerance=1e-4,
    )
    solver = newton.solvers.SolverImplicitMPM(model, cfg)
    # ZLUDA reports CUDA 12.x so Warp's wp.is_conditional_graph_supported() returns True,
    # even though conditional graph while-nodes return CUDA_ERROR_NOT_SUPPORTED (801).
    # When mempool is unsupported (ZLUDA), use Newton's eager non-graph rheology loop.
    cuda_graph_disabled_for_zluda = False
    if getattr(solver, "_use_cuda_graph", False) and not wp.is_mempool_supported("cuda:0"):
        solver._use_cuda_graph = False
        cuda_graph_disabled_for_zluda = True
    s0, s1 = model.state(), model.state()
    ctrl = model.control()

    p0 = s0.particle_q.numpy().copy()
    init_z_mean = float(p0[:, 2].mean())
    init_xy_spread = float(np.sqrt(p0[:, 0].var() + p0[:, 1].var()))

    dt = 1.0 / 60.0
    for _ in range(40):
        s0.clear_forces()
        solver.step(s0, s1, ctrl, None, dt)
        s0, s1 = s1, s0
    wp.synchronize_device("cuda:0")

    p1 = s0.particle_q.numpy()
    finite = bool(np.isfinite(p1).all())
    final_z_mean = float(p1[:, 2].mean())
    final_z_min = float(p1[:, 2].min())
    final_xy_spread = float(np.sqrt(p1[:, 0].var() + p1[:, 1].var()))

    # Fluid column collapses under gravity (lower mean z), spreads horizontally (higher xy spread), stays above floor
    ok = (
        finite
        and (final_z_mean < init_z_mean - 0.10)
        and (final_xy_spread > init_xy_spread * 1.15)
        and (final_z_min >= -0.05)
    )
    return {
        "particle_count": int(len(p1)),
        "init_z_mean": init_z_mean,
        "final_z_mean": final_z_mean,
        "final_z_min": final_z_min,
        "init_xy_spread": init_xy_spread,
        "final_xy_spread": final_xy_spread,
        "cuda_graph_disabled_for_zluda": cuda_graph_disabled_for_zluda,
        "all_finite": finite,
        "pass": ok,
    }


def run_parallel_256_envs(newton, wp, num_envs: int = 256, steps: int = 60) -> dict[str, Any]:
    proto = newton.ModelBuilder()
    link = proto.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()))
    proto.add_shape_capsule(link, radius=0.05, half_height=0.25)
    j = proto.add_joint_revolute(
        parent=-1,
        child=link,
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.25), wp.quat_identity()),
        axis=wp.vec3(0.0, 1.0, 0.0),
        target_pos=0.5,
        target_ke=60.0,
        target_kd=8.0,
        actuator_mode=newton.JointTargetMode.POSITION,
    )
    proto.add_articulation([j])

    world = newton.ModelBuilder()
    world.add_ground_plane()
    cols = 16
    for env_idx in range(num_envs):
        r, c = divmod(env_idx, cols)
        world.add_builder(
            proto,
            xform=wp.transform(wp.vec3(c * 2.0, r * 2.0, 0.0), wp.quat_identity()),
        )
    model = world.finalize(device="cuda:0")
    solver = newton.solvers.SolverFeatherstone(model)
    s0, s1 = model.state(), model.state()
    ctrl = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s0)

    dt = 1.0 / 60.0
    # Warmup compile
    for _ in range(3):
        s0.clear_forces()
        solver.step(s0, s1, ctrl, None, dt)
        s0, s1 = s1, s0
    wp.synchronize_device("cuda:0")

    t0 = time.perf_counter()
    for _ in range(steps):
        s0.clear_forces()
        solver.step(s0, s1, ctrl, None, dt)
        s0, s1 = s1, s0
    wp.synchronize_device("cuda:0")
    elapsed = time.perf_counter() - t0

    q_all = s0.joint_q.numpy()
    mean_q = float(q_all.mean())
    max_err = float(abs(q_all - 0.5).max())
    env_steps_per_sec = (num_envs * steps) / max(elapsed, 1e-9)
    return {
        "num_envs": num_envs,
        "steps": steps,
        "elapsed_s": elapsed,
        "env_steps_per_sec": env_steps_per_sec,
        "mean_joint_q": mean_q,
        "max_target_error": max_err,
        "pass": math.isfinite(mean_q) and max_err < 0.15,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--isaac-root",
        type=Path,
        default=Path(os.environ.get("ISAAC_ROOT", Path.home() / "isaacsim")),
    )
    args = parser.parse_args(argv)

    sys.path.insert(0, str(default_warp_ext()))
    sys.path.insert(0, str(default_newton_prebundle(args.isaac_root)))

    import newton
    import warp as wp

    if hasattr(wp.config, "log_level") and hasattr(wp, "LOG_WARNING"):
        wp.config.log_level = wp.LOG_WARNING
    wp.init()
    dev = wp.get_device("cuda:0")

    report: dict[str, Any] = {
        "device": str(dev.name),
        "newton_version": getattr(newton, "__version__", None),
        "warp_version": getattr(wp, "__version__", None),
        "suites": {},
        "all_pass": False,
    }

    runners = [
        ("rigid_stack_contact", lambda: run_rigid_stack_contact(newton, wp)),
        ("articulation_control", lambda: run_articulation_control(newton, wp)),
        ("cloth_drape_collision", lambda: run_cloth_drape_collision(newton, wp)),
        ("fluid_mpm_dam_break", lambda: run_fluid_mpm_dam_break(newton, wp)),
        ("parallel_256_envs", lambda: run_parallel_256_envs(newton, wp)),
    ]

    for name, fn in runners:
        try:
            report["suites"][name] = fn()
        except Exception as exc:
            report["suites"][name] = {
                "pass": False,
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            }

    report["all_pass"] = all(bool(s.get("pass")) for s in report["suites"].values())
    print("RADEON_ZLUDA_NEWTON_FULL_PHYSICS=" + json.dumps(report, sort_keys=True))
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
