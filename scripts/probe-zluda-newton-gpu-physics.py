#!/usr/bin/env python3
"""Live Newton GPU physics (Warp + ZLUDA) rigid-body drop & contact oracle on AMD Radeon.

Exercises Isaac Sim 6.0.1's bundled Newton physics engine (SolverXPBD) on cuda:0
through ZLUDA + the PCI-scoped RADV UUID shim, comparing final GPU resting height
against a ground plane contact at z = +hz (0.25 m for a 0.5 m cube dropped from z = 2.0 m).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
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


def run_newton_gpu_drop(newton_prebundle: Path, warp_ext: Path, steps: int = 45) -> dict[str, Any]:
    sys.path.insert(0, str(warp_ext))
    sys.path.insert(0, str(newton_prebundle))

    import newton
    import warp as wp

    if hasattr(wp.config, "log_level") and hasattr(wp, "LOG_WARNING"):
        wp.config.log_level = wp.LOG_WARNING
    wp.init()
    dev = wp.get_device("cuda:0")

    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    body = builder.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.0, 2.0), wp.quat_identity())
    )
    hz = 0.25
    builder.add_shape_box(body, hx=0.25, hy=0.25, hz=hz)
    model = builder.finalize(device="cuda:0")

    solver = newton.solvers.SolverXPBD(model)
    state_0 = model.state()
    state_1 = model.state()
    control = model.control()

    z_init = float(state_0.body_q.numpy()[0][2])
    dt = 1.0 / 60.0
    for _ in range(steps):
        state_0.clear_forces()
        contacts = model.collide(state_0)
        solver.step(state_0, state_1, control, contacts, dt)
        state_0, state_1 = state_1, state_0
    wp.synchronize_device("cuda:0")
    z_final = float(state_0.body_q.numpy()[0][2])

    return {
        "newton_version": getattr(newton, "__version__", None),
        "warp_version": getattr(wp, "__version__", None),
        "device": str(dev.name),
        "device_arch": int(dev.arch),
        "mempool_supported": bool(wp.is_mempool_supported("cuda:0")),
        "steps": steps,
        "z_init": z_init,
        "z_final": z_final,
        "expected_rest_z": hz,
        "fell_and_landed": z_final < z_init - 1.0 and 0.1 <= z_final <= 0.6,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run live Newton SolverXPBD GPU physics drop oracle on AMD Radeon via ZLUDA."
    )
    parser.add_argument(
        "--isaac-root",
        type=Path,
        default=Path(os.environ.get("ISAAC_ROOT", Path.home() / "isaacsim")),
    )
    parser.add_argument("--newton-prebundle", type=Path)
    parser.add_argument("--warp-ext", type=Path)
    parser.add_argument("--steps", type=int, default=45)
    args = parser.parse_args(argv)

    try:
        newton_dir = args.newton_prebundle or default_newton_prebundle(args.isaac_root)
        warp_dir = args.warp_ext or default_warp_ext()
        report = run_newton_gpu_drop(newton_dir, warp_dir, steps=args.steps)
    except Exception as exc:
        report = {
            "fell_and_landed": False,
            "error": repr(exc),
            "traceback": traceback.format_exc(),
        }

    print("RADEON_ZLUDA_NEWTON_GPU_PHYSICS=" + json.dumps(report, sort_keys=True))
    return 0 if report.get("fell_and_landed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
