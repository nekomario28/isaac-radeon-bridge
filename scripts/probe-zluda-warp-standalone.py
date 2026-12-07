#!/usr/bin/env python3
"""Standalone Warp + ZLUDA semantic execution oracle on AMD Radeon (no Kit required).

Discovers the cached omni.warp.core extension (or --warp-ext), runs a multi-kernel
robotics/physics-representative suite on cuda:0 through ZLUDA + the PCI-scoped
RADV UUID shim, and validates every GPU readback against an independent CPU oracle:
  1. scalar elementwise kernel (add_one)
  2. 3D rigid-body transform kernel (vec3 + quat rotation/translation)
  3. GPU atomic reduction kernel (wp.atomic_add)
  4. multi-step ballistic + ground-bounce integrator (10 steps)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import traceback
from pathlib import Path
from typing import Any


def default_warp_ext() -> Path:
    candidates = sorted(
        (Path.home() / ".local/share/ov/data/exts/v2").glob("omni.warp.core-*")
    )
    if not candidates:
        raise RuntimeError(
            "no cached omni.warp.core-* extension found under ~/.local/share/ov/data/exts/v2; "
            "pass --warp-ext explicitly"
        )
    return candidates[-1]


def run_suite(warp_ext: Path) -> dict[str, Any]:
    sys.path.insert(0, str(warp_ext))
    report: dict[str, Any] = {
        "warp_ext": str(warp_ext),
        "warp_version": None,
        "cuda_available": False,
        "device_name": None,
        "device_arch": None,
        "mempool_supported": None,
        "tests": {},
        "all_pass": False,
    }

    import numpy as np
    import warp as wp

    report["warp_version"] = getattr(wp, "__version__", None)
    if hasattr(wp.config, "log_level") and hasattr(wp, "LOG_WARNING"):
        wp.config.log_level = wp.LOG_WARNING
    wp.init()
    report["cuda_available"] = bool(wp.is_cuda_available())
    if not report["cuda_available"]:
        report["error"] = "wp.is_cuda_available() is False"
        return report

    dev = wp.get_device("cuda:0")
    report["device_name"] = str(dev.name)
    report["device_arch"] = int(dev.arch)
    report["mempool_supported"] = bool(wp.is_mempool_supported("cuda:0"))

    # 1. Scalar elementwise
    @wp.kernel
    def k_add_one(src: wp.array(dtype=wp.float32), dst: wp.array(dtype=wp.float32)):
        i = wp.tid()
        dst[i] = src[i] + 1.0

    src1 = wp.array([1.0, 2.0, 4.0, 8.0], dtype=wp.float32, device="cuda:0")
    dst1 = wp.zeros(4, dtype=wp.float32, device="cuda:0")
    wp.launch(k_add_one, dim=4, inputs=[src1, dst1], device="cuda:0")
    wp.synchronize_device("cuda:0")
    vals1 = dst1.numpy().tolist()
    report["tests"]["scalar_add_one"] = {
        "output": vals1,
        "pass": vals1 == [2.0, 3.0, 5.0, 9.0],
    }

    # 2. 3D rigid-body transform (90 deg rotation around Z + translation)
    @wp.kernel
    def k_rigid_transform(
        pts: wp.array(dtype=wp.vec3),
        q: wp.quat,
        t: wp.vec3,
        out: wp.array(dtype=wp.vec3),
    ):
        i = wp.tid()
        out[i] = wp.quat_rotate(q, pts[i]) + t

    pts_np = np.array([[1.0, 0.0, 2.0], [0.0, 1.0, -1.0], [2.0, -3.0, 0.5]], dtype=np.float32)
    angle = math.pi * 0.5
    q = wp.quat(0.0, 0.0, math.sin(angle * 0.5), math.cos(angle * 0.5))
    t = wp.vec3(10.0, -5.0, 3.0)
    pts_gpu = wp.array(pts_np, dtype=wp.vec3, device="cuda:0")
    out_gpu = wp.zeros(len(pts_np), dtype=wp.vec3, device="cuda:0")
    wp.launch(k_rigid_transform, dim=len(pts_np), inputs=[pts_gpu, q, t, out_gpu], device="cuda:0")
    wp.synchronize_device("cuda:0")
    got2 = out_gpu.numpy()
    # Exact 90 deg CCW around Z: (x, y, z) -> (-y + 10, x - 5, z + 3)
    exp2 = np.stack([-pts_np[:, 1] + 10.0, pts_np[:, 0] - 5.0, pts_np[:, 2] + 3.0], axis=1)
    err2 = float(np.max(np.abs(got2 - exp2)))
    report["tests"]["rigid_transform_3d"] = {
        "max_abs_error": err2,
        "pass": err2 < 1e-5,
    }

    # 3. GPU atomic reduction
    @wp.kernel
    def k_atomic_sum(vals: wp.array(dtype=wp.float32), acc: wp.array(dtype=wp.float32)):
        i = wp.tid()
        wp.atomic_add(acc, 0, vals[i])

    n_atomic = 1024
    vals_np = np.arange(1, n_atomic + 1, dtype=np.float32)
    vals_gpu = wp.array(vals_np, dtype=wp.float32, device="cuda:0")
    acc_gpu = wp.zeros(1, dtype=wp.float32, device="cuda:0")
    wp.launch(k_atomic_sum, dim=n_atomic, inputs=[vals_gpu, acc_gpu], device="cuda:0")
    wp.synchronize_device("cuda:0")
    got_sum = float(acc_gpu.numpy()[0])
    exp_sum = float(n_atomic * (n_atomic + 1) // 2)
    report["tests"]["atomic_add_1024"] = {
        "observed": got_sum,
        "expected": exp_sum,
        "pass": abs(got_sum - exp_sum) < 1e-2,
    }

    # 4. 10-step semi-implicit Euler physics + ground plane restitution
    @wp.kernel
    def k_physics_step(
        pos: wp.array(dtype=wp.vec3),
        vel: wp.array(dtype=wp.vec3),
        dt: float,
        restitution: float,
    ):
        i = wp.tid()
        p = pos[i]
        v = vel[i] + wp.vec3(0.0, 0.0, -9.81) * dt
        p = p + v * dt
        if p[2] < 0.0:
            p = wp.vec3(p[0], p[1], 0.0)
            if v[2] < 0.0:
                v = wp.vec3(v[0], v[1], -v[2] * restitution)
        pos[i] = p
        vel[i] = v

    n_bodies = 256
    p0 = np.zeros((n_bodies, 3), dtype=np.float32)
    p0[:, 0] = np.linspace(0.0, 10.0, n_bodies, dtype=np.float32)
    p0[:, 2] = np.linspace(0.05, 1.5, n_bodies, dtype=np.float32)
    v0 = np.zeros((n_bodies, 3), dtype=np.float32)
    v0[:, 0] = 1.0

    pos_gpu = wp.array(p0, dtype=wp.vec3, device="cuda:0")
    vel_gpu = wp.array(v0, dtype=wp.vec3, device="cuda:0")
    dt = 1.0 / 60.0
    restitution = 0.5
    steps = 10
    for _ in range(steps):
        wp.launch(
            k_physics_step,
            dim=n_bodies,
            inputs=[pos_gpu, vel_gpu, dt, restitution],
            device="cuda:0",
        )
    wp.synchronize_device("cuda:0")

    # Independent CPU oracle
    p_cpu = p0.copy()
    v_cpu = v0.copy()
    for _ in range(steps):
        v_cpu[:, 2] += np.float32(-9.81 * dt)
        p_cpu += v_cpu * np.float32(dt)
        hit = p_cpu[:, 2] < 0.0
        p_cpu[hit, 2] = 0.0
        bounce = hit & (v_cpu[:, 2] < 0.0)
        v_cpu[bounce, 2] = -v_cpu[bounce, 2] * np.float32(restitution)

    pos_err = float(np.max(np.abs(pos_gpu.numpy() - p_cpu)))
    vel_err = float(np.max(np.abs(vel_gpu.numpy() - v_cpu)))
    bounced_count = int(np.sum(p0[:, 2] < 0.15))
    report["tests"]["physics_integrator_10step_256bodies"] = {
        "max_pos_error": pos_err,
        "max_vel_error": vel_err,
        "ground_contacts_exercised": bounced_count > 0,
        "pass": pos_err < 1e-4 and vel_err < 1e-4 and bounced_count > 0,
    }

    report["all_pass"] = all(bool(t["pass"]) for t in report["tests"].values())
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run standalone Warp + ZLUDA robotics/physics kernel oracle suite."
    )
    parser.add_argument("--warp-ext", type=Path, help="Path to omni.warp.core-* directory.")
    args = parser.parse_args(argv)

    warp_ext = args.warp_ext or default_warp_ext()
    try:
        report = run_suite(warp_ext)
    except Exception as exc:
        report = {
            "warp_ext": str(warp_ext),
            "all_pass": False,
            "error": repr(exc),
            "traceback": traceback.format_exc(),
        }

    print("RADEON_ZLUDA_WARP_STANDALONE=" + json.dumps(report, sort_keys=True))
    return 0 if report.get("all_pass") else 1


if __name__ == "__main__":
    raise SystemExit(main())
