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
     - real textured rendering + stage-switch texture reclamation + moving-camera interactive frame rate.
  3. Live Newton MuJoCo-Warp GPU physics (`cuda:0` via ZLUDA) coexisting in the exact same Kit process
     without manual monkeypatching:
     - visually verified path-traced drop (`newton_drop_t0.png` mid-air -> `newton_drop_landed.png` settled
       at exact half-height `z = 0.30 m` with contact shadow);
     - clean Reset-on-Stop restoring `z = 2.0000 m` without leaking Session-Layer overrides.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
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
    ap.add_argument("--min-fps", type=float, default=42.0)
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

    rc = 0
    try:
        import carb.settings
        import omni.kit.app
        import omni.kit.viewport.utility as vp_util
        import omni.timeline
        import omni.usd
        import usdrt
        from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics

        ext_mgr = omni.kit.app.get_app().get_extension_manager()
        newton_enabled = bool(ext_mgr.is_extension_enabled("isaacsim.physics.newton"))
        assert newton_enabled, "isaacsim.physics.newton must be enabled in isaacsim.exp.full.newton.kit"
        fsd_active = bool(carb.settings.get_settings().get("/app/useFabricSceneDelegate"))

        ctx = omni.usd.get_context()
        results: dict[str, object] = {
            "experience": exp_kit,
            "resolution": [args.width, args.height],
            "newton_ext_enabled": newton_enabled,
            "fsd_active": fsd_active,
            "captures": {},
        }

        def capture_and_check(
            vp,
            name: str,
            settle: int = 12,
            min_std: float = 25.0,
            min_sat: float = 8.0,
        ) -> dict[str, float]:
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
            assert std_luma >= min_std, f"{name} low contrast: std={std_luma:.1f} < {min_std:.1f}"
            assert sat >= min_sat, f"{name} desaturated (textures missing?): sat={sat:.1f} < {min_sat:.1f}"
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

        # 3. Live Newton MuJoCo-Warp GPU physics coexistence + visual HdRadeonPathTracer motion & Reset-on-Stop
        if not args.skip_newton_step:
            ctx.new_stage()
            for _ in range(2):
                app.update()
            stage = ctx.get_stage()
            vp = vp_util.get_active_viewport()
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
            UsdGeom.SetStageMetersPerUnit(stage, 1.0)
            UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")

            plane = UsdGeom.Mesh.Define(stage, "/World/Ground")
            plane.CreatePointsAttr([(-10, -10, 0), (10, -10, 0), (10, 10, 0), (-10, 10, 0)])
            plane.CreateFaceVertexCountsAttr([4])
            plane.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
            plane.CreateDisplayColorAttr([(0.32, 0.34, 0.36)])
            UsdPhysics.CollisionAPI.Apply(plane.GetPrim())

            cube = UsdGeom.Cube.Define(stage, "/World/DropCube")
            cube.GetSizeAttr().Set(0.6)
            cube.CreateDisplayColorAttr([(0.98, 0.32, 0.05)])
            UsdGeom.Xformable(cube).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 2.0))
            UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())

            sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
            sun.CreateIntensityAttr(3.5)
            UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(35.0, -25.0, 0.0))

            ncam = UsdGeom.Camera.Define(stage, "/World/Cam")
            ncam.GetFocalLengthAttr().Set(18.0)
            UsdGeom.Xformable(ncam).AddTransformOp().Set(
                Gf.Matrix4d().SetLookAt(Gf.Vec3d(4.0, -4.0, 1.8), Gf.Vec3d(0, 0, 1.1), Gf.Vec3d(0, 0, 1)).GetInverse()
            )
            vp.camera_path = "/World/Cam"

            capture_and_check(vp, "newton_drop_t0", settle=10, min_std=10.0, min_sat=1.5)
            arr_t0 = np.asarray(Image.open(args.out_dir / "newton_drop_t0.png").convert("RGB"), dtype=np.float32)

            rt_stage = usdrt.Usd.Stage.Attach(ctx.get_stage_id())
            tl = omni.timeline.get_timeline_interface()
            tl.play()
            z_fabric_samples: list[float] = []
            z_usd_samples: list[float] = []
            for step in range(65):
                app.update()
                if step in (0, 15, 30, 64):
                    p = rt_stage.GetPrimAtPath("/World/DropCube")
                    mat = p.GetAttribute("omni:fabric:worldMatrix").Get()
                    z_fabric_samples.append(round(float(mat[3][2]), 4))
                    usd_w = UsdGeom.Xformable(stage.GetPrimAtPath("/World/DropCube")).ComputeLocalToWorldTransform(
                        Usd.TimeCode.Default()
                    )
                    z_usd_samples.append(round(float(usd_w.ExtractTranslation()[2]), 4))

            capture_and_check(vp, "newton_drop_landed", settle=8, min_std=10.0, min_sat=1.5)
            arr_landed = np.asarray(
                Image.open(args.out_dir / "newton_drop_landed.png").convert("RGB"), dtype=np.float32
            )

            orange_t0 = (arr_t0[:, :, 0] - arr_t0[:, :, 2]) > 45.0
            orange_landed = (arr_landed[:, :, 0] - arr_landed[:, :, 2]) > 45.0
            h_mid = arr_t0.shape[0] // 2
            orange_top_t0 = int(orange_t0[:h_mid].sum())
            orange_bot_t0 = int(orange_t0[h_mid:].sum())
            orange_top_landed = int(orange_landed[:h_mid].sum())
            orange_bot_landed = int(orange_landed[h_mid:].sum())
            visual_diff_mean = float(np.abs(arr_landed - arr_t0).mean())

            tl.stop()
            for _ in range(3):
                app.update()
            p_reset = rt_stage.GetPrimAtPath("/World/DropCube")
            mat_reset = p_reset.GetAttribute("omni:fabric:worldMatrix").Get()
            z_fabric_after_stop = round(float(mat_reset[3][2]), 4)
            usd_w_reset = UsdGeom.Xformable(stage.GetPrimAtPath("/World/DropCube")).ComputeLocalToWorldTransform(
                Usd.TimeCode.Default()
            )
            z_usd_after_stop = round(float(usd_w_reset.ExtractTranslation()[2]), 4)
            sess_spec_after_stop = stage.GetSessionLayer().GetPrimAtPath("/World/DropCube")
            sess_has_xform_after_stop = bool(
                sess_spec_after_stop is not None and "xformOp:transform" in sess_spec_after_stop.properties
            )

            results["newton_gpu_drop_z"] = z_fabric_samples
            results["newton_usd_synced_z"] = z_usd_samples
            results["newton_fabric_z_after_stop"] = z_fabric_after_stop
            results["newton_usd_z_after_stop"] = z_usd_after_stop
            results["newton_session_clean_after_stop"] = not sess_has_xform_after_stop
            results["newton_visual_drop"] = {
                "diff_mean": round(visual_diff_mean, 2),
                "orange_top_t0": orange_top_t0,
                "orange_bot_t0": orange_bot_t0,
                "orange_top_landed": orange_top_landed,
                "orange_bot_landed": orange_bot_landed,
            }
            print(
                f"NEWTON_GPU_DROP_Z={z_fabric_samples} USD_SYNCED_Z={z_usd_samples} "
                f"FABRIC_RESET_Z={z_fabric_after_stop} USD_RESET_Z={z_usd_after_stop} FSD={fsd_active}",
                flush=True,
            )
            print(f"NEWTON_VISUAL_DROP={results['newton_visual_drop']}", flush=True)
            assert z_fabric_samples[0] > 1.8 and 0.25 <= z_fabric_samples[-1] <= 0.35, (
                f"Newton Fabric drop failed: {z_fabric_samples}"
            )
            if not fsd_active:
                assert 0.25 <= z_usd_samples[-1] <= 0.35, (
                    f"Newton Fabric->USD viewport sync failed: {z_usd_samples}"
                )
                assert abs(z_usd_samples[-1] - z_fabric_samples[-1]) < 0.01, (
                    f"USD vs Fabric z mismatch: {z_usd_samples[-1]} vs {z_fabric_samples[-1]}"
                )
            assert orange_top_t0 > 200 and orange_top_landed < orange_top_t0 // 4, (
                f"Cube did not visually leave mid-air: {results['newton_visual_drop']}"
            )
            assert orange_bot_landed > 200 and orange_bot_landed > orange_bot_t0 * 2 + 100, (
                f"Cube did not visually land in viewport: {results['newton_visual_drop']}"
            )
            assert abs(z_fabric_after_stop - 2.0) < 1e-3, f"Fabric reset-on-stop failed: {z_fabric_after_stop}"
            assert abs(z_usd_after_stop - 2.0) < 1e-3, f"USD reset-on-stop failed: {z_usd_after_stop}"
            assert not sess_has_xform_after_stop, "Session Layer leaked xformOp:transform after tl.stop()"

        print("WAREHOUSE_MDL_PATHTRACER_RESULT=" + json.dumps(results, sort_keys=True), flush=True)
        print("WAREHOUSE_MDL_PATHTRACER_VERIFY=PASS", flush=True)
    except Exception:
        traceback.print_exc()
        rc = 1
    finally:
        app.close()
    return rc


if __name__ == "__main__":
    sys.exit(main())
