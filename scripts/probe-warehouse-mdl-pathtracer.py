#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Live RX 7800 XT verification probe for Omniverse Warehouse MDL/Textures + Newton + HdRadeonPathTracer.

Launches `compat/apps/isaacsim.exp.full.newton.kit` with `HdRadeonRendererPlugin` and verifies:
  1. `full_warehouse.usd` (3,400+ UE4/OmniPBR MDL materials, ~130 remote textures, 140+ deduped BLASes):
     - real textured rendering (cardboard boxes, glowing ceiling lamps, orange cones, yellow wet-floor signs,
       crisp aisle signs) with non-degenerate luminance/contrast/saturation;
     - real moving-camera interactive frame rate at 1047x580 (`realtime` preset).
  2. `small_warehouse_digital_twin.usd` (100+ OmniPBR/OmniGlass MDL materials, 125 remote textures):
     - real textured rendering + moving-camera interactive frame rate.
  3. Live Newton MuJoCo-Warp GPU physics (`cuda:0` via ZLUDA) coexisting in the exact same Kit process
     without manual monkeypatching (relies on `isaac.radeon.stage.autoroute` disabling unsupported
     CUDA 12.4+ conditional graph capture).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


FULL_WAREHOUSE_URL = (
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com"
    "/Assets/Isaac/6.0/Isaac/Environments/Simple_Warehouse/full_warehouse.usd"
)
DIGITAL_TWIN_WAREHOUSE_URL = (
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com"
    "/Assets/Isaac/6.0/Isaac/Environments/Digital_Twin_Warehouse/small_warehouse_digital_twin.usd"
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/radeon-warehouse-verify"))
    ap.add_argument("--width", type=int, default=1047)
    ap.add_argument("--height", type=int, default=580)
    ap.add_argument("--bench-frames", type=int, default=40)
    ap.add_argument("--min-fps", type=float, default=45.0)
    ap.add_argument("--skip-newton-step", action="store_true")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    exp_kit = str(repo_root / "compat" / "apps" / "isaacsim.exp.full.newton.kit")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("ISAAC_RADEON_PATHTRACER", "1")
    os.environ.setdefault("ISAAC_RADEON_PT_QUALITY", "realtime")

    import numpy as np
    from PIL import Image
    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": True,
            "width": args.width,
            "height": args.height,
            "renderer": "HdRadeonRendererPlugin",
        },
        experience=exp_kit,
    )

    import omni.kit.app
    import omni.kit.viewport.utility as vp_util
    import omni.timeline
    import omni.usd
    import usdrt
    from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics

    ext_mgr = omni.kit.app.get_app().get_extension_manager()
    newton_enabled = bool(ext_mgr.is_extension_enabled("isaacsim.physics.newton"))
    assert newton_enabled, "isaacsim.physics.newton must be enabled in isaacsim.exp.full.newton.kit"

    ctx = omni.usd.get_context()
    results: dict[str, object] = {
        "experience": exp_kit,
        "resolution": [args.width, args.height],
        "newton_ext_enabled": newton_enabled,
        "captures": {},
    }

    def capture_and_check(vp, name: str, settle: int = 12) -> dict[str, float]:
        for _ in range(settle):
            app.update()
        out_path = args.out_dir / f"{name}.png"
        if out_path.exists():
            out_path.unlink()
        vp_util.capture_viewport_to_file(vp, str(out_path))
        for _ in range(30):
            app.update()
            if out_path.is_file() and out_path.stat().st_size > 1024:
                break
        assert out_path.is_file() and out_path.stat().st_size > 1024, f"capture missing: {out_path}"
        arr = np.asarray(Image.open(out_path).convert("RGB"), dtype=np.float32)
        mean_luma = float(arr.mean())
        std_luma = float(arr.std())
        sat = float(np.mean(np.max(arr, axis=2) - np.min(arr, axis=2)))
        assert np.isfinite(arr).all(), f"non-finite pixels in {name}"
        assert 45.0 <= mean_luma <= 215.0, f"{name} exposure out of range: mean={mean_luma:.1f}"
        assert std_luma >= 25.0, f"{name} low contrast: std={std_luma:.1f}"
        assert sat >= 8.0, f"{name} desaturated (textures missing?): sat={sat:.1f}"
        metrics = {
            "path": str(out_path),
            "mean": round(mean_luma, 2),
            "std": round(std_luma, 2),
            "sat": round(sat, 2),
        }
        results["captures"][name] = metrics  # type: ignore[index]
        print(f"CAPTURE {name}: {metrics}", flush=True)
        return metrics

    # 1. Full Warehouse (3,471 MDL mats, ~131 textures, 141 BLASes)
    t0 = time.perf_counter()
    assert ctx.open_stage(FULL_WAREHOUSE_URL), "failed to open full_warehouse.usd"
    for _ in range(4):
        app.update()
    full_open_s = time.perf_counter() - t0
    stage = ctx.get_stage()
    vp = vp_util.get_active_viewport()

    cam = UsdGeom.Camera.Define(stage, "/World/VerifyCam")
    cam.GetFocalLengthAttr().Set(18.0)
    op = UsdGeom.Xformable(cam).AddTransformOp()

    def set_cam(eye, target):
        m = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse()
        op.Set(m)

    vp.camera_path = "/World/VerifyCam"
    set_cam((-2.5, 1.0, 2.0), (-2.5, 18.0, 1.6))
    capture_and_check(vp, "full_warehouse_aisle", settle=12)
    set_cam((-12.0, -5.0, 4.2), (5.0, 9.0, 1.5))
    capture_and_check(vp, "full_warehouse_overview", settle=12)

    for i in range(5):
        set_cam((-12.0 + i * 0.05, -5.0, 4.2), (5.0, 9.0, 1.5))
        app.update()
    t1 = time.perf_counter()
    for i in range(args.bench_frames):
        set_cam((-12.0 + i * 0.08, -5.0 + i * 0.04, 4.2), (5.0, 9.0, 1.5))
        app.update()
    dt_full = time.perf_counter() - t1
    full_fps = args.bench_frames / dt_full
    results["full_warehouse"] = {
        "open_s": round(full_open_s, 2),
        "moving_fps": round(full_fps, 2),
        "frame_ms": round(dt_full * 1000.0 / args.bench_frames, 2),
    }
    print(f"FULL_WAREHOUSE_MOVING_FPS={full_fps:.2f} ({dt_full*1000.0/args.bench_frames:.2f}ms)", flush=True)
    assert full_fps >= args.min_fps, f"full_warehouse FPS {full_fps:.2f} < {args.min_fps}"

    # 2. Digital Twin Warehouse (100 MDL mats, 125 textures, 117 BLASes)
    t0 = time.perf_counter()
    assert ctx.open_stage(DIGITAL_TWIN_WAREHOUSE_URL), "failed to open small_warehouse_digital_twin.usd"
    for _ in range(4):
        app.update()
    dt_open_s = time.perf_counter() - t0
    stage = ctx.get_stage()
    vp = vp_util.get_active_viewport()
    vp.camera_path = "/OmniverseKit_Persp"
    capture_and_check(vp, "digital_twin_warehouse_persp", settle=12)

    cam_p = stage.GetPrimAtPath("/OmniverseKit_Persp")
    base_m = UsdGeom.Xformable(cam_p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    cam2 = UsdGeom.Camera.Define(stage, "/World/BenchCam")
    cam2.GetFocalLengthAttr().Set(18.0)
    op2 = UsdGeom.Xformable(cam2).AddTransformOp()
    vp.camera_path = "/World/BenchCam"
    for i in range(5):
        op2.Set(base_m * Gf.Matrix4d().SetTranslate(Gf.Vec3d(0.01 * i, 0.0, 0.0)))
        app.update()
    t1 = time.perf_counter()
    for i in range(args.bench_frames):
        op2.Set(base_m * Gf.Matrix4d().SetTranslate(Gf.Vec3d(0.03 * i, 0.01 * i, 0.0)))
        app.update()
    dt_dt = time.perf_counter() - t1
    dt_fps = args.bench_frames / dt_dt
    results["digital_twin_warehouse"] = {
        "open_s": round(dt_open_s, 2),
        "moving_fps": round(dt_fps, 2),
        "frame_ms": round(dt_dt * 1000.0 / args.bench_frames, 2),
    }
    print(f"DIGITAL_TWIN_MOVING_FPS={dt_fps:.2f} ({dt_dt*1000.0/args.bench_frames:.2f}ms)", flush=True)
    assert dt_fps >= args.min_fps, f"digital_twin FPS {dt_fps:.2f} < {args.min_fps}"

    # 3. Live Newton MuJoCo-Warp GPU physics coexistence (NO manual monkeypatching!)
    if not args.skip_newton_step:
        ctx.new_stage()
        stage = ctx.get_stage()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")

        plane = UsdGeom.Mesh.Define(stage, "/World/Ground")
        plane.CreatePointsAttr([(-10, -10, 0), (10, -10, 0), (10, 10, 0), (-10, 10, 0)])
        plane.CreateFaceVertexCountsAttr([4])
        plane.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        plane.CreateDisplayColorAttr([(0.35, 0.36, 0.38)])
        UsdPhysics.CollisionAPI.Apply(plane.GetPrim())

        cube = UsdGeom.Cube.Define(stage, "/World/DropCube")
        cube.GetSizeAttr().Set(0.4)
        cube.CreateDisplayColorAttr([(0.95, 0.42, 0.10)])
        UsdGeom.Xformable(cube).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 2.0))
        UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())

        UsdLux.DistantLight.Define(stage, "/World/Sun").CreateIntensityAttr(3.0)
        ncam = UsdGeom.Camera.Define(stage, "/World/Cam")
        UsdGeom.Xformable(ncam).AddTransformOp().Set(
            Gf.Matrix4d().SetLookAt(Gf.Vec3d(3.5, -3.5, 2.2), Gf.Vec3d(0, 0, 0.6), Gf.Vec3d(0, 0, 1)).GetInverse()
        )
        vp.camera_path = "/World/Cam"

        rt_stage = usdrt.Usd.Stage.Attach(ctx.get_stage_id())
        tl = omni.timeline.get_timeline_interface()
        tl.play()
        z_samples: list[float] = []
        for step in range(60):
            app.update()
            if step in (0, 15, 30, 59):
                p = rt_stage.GetPrimAtPath("/World/DropCube")
                mat = p.GetAttribute("omni:fabric:worldMatrix").Get()
                z_samples.append(round(float(mat[3][2]), 4))
        tl.stop()
        results["newton_gpu_drop_z"] = z_samples
        print(f"NEWTON_GPU_DROP_Z={z_samples}", flush=True)
        assert z_samples[0] > 1.8 and 0.15 <= z_samples[-1] <= 0.25, f"Newton drop failed: {z_samples}"

    print("WAREHOUSE_MDL_PATHTRACER_RESULT=" + json.dumps(results, sort_keys=True), flush=True)
    print("WAREHOUSE_MDL_PATHTRACER_VERIFY=PASS", flush=True)
    app.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
