#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Live AMD Radeon verification of Multi-Camera Zero-Copy Vision-RL Bridge:

  HdRadeonPathTracer v7.1 (Vulkan RT + ReSTIR-GI Spatial Reuse)
    -> VK_KHR_external_memory_fd (all 5 AOVs: color, depth, normal, albedo, ids)
    -> ROCm HIP external memory import (zero CPU round-trip)
    -> PyTorch ROCm GPU batched `(N=4, C, H, W)` Vision-RL CNN forward + backward step!

Usage:
  ./python.sh -B scripts/probe-radeon-pathtracer-multicam-zerocopy-rl.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def main() -> int:
    os.environ.setdefault("ISAAC_RADEON_PT_SPP_PER_FRAME", "4")
    os.environ.setdefault("ISAAC_RADEON_PT_MAX_SAMPLES", "24")
    os.environ.setdefault("ISAAC_RADEON_PT_DENOISE", "1")
    os.environ.setdefault("ISAAC_RADEON_PT_RESTIR_GI", "1")
    os.environ.setdefault("ISAAC_RADEON_PT_RESTIR_GI_SPATIAL", "1")

    from isaacsim import SimulationApp

    width, height = 320, 240
    app = SimulationApp(
        {
            "headless": True,
            "width": width,
            "height": height,
            "renderer": "pxr",
            "extra_args": [
                "--/renderer/enabled=pxr",
                "--/renderer/active=pxr",
                "--/pxr/rendermode=HdRadeonRendererPlugin",
                "--/app/runLoops/main/rateLimitEnabled=false",
                "--/app/runLoops/rendering_0/rateLimitEnabled=false",
            ],
        }
    )

    import carb.settings
    import numpy as np
    import omni.kit.viewport.utility as vp_util
    import omni.usd
    import torch
    import torch.nn as nn
    from PIL import Image
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

    from compat.radeon_pathtracer_tensor_bridge import RadeonPathTracerTensorBridge

    carb.settings.get_settings().set("/pxr/rendermode", "HdRadeonRendererPlugin")

    omni.usd.get_context().new_stage()
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    def make_mat(path: str, diffuse, roughness=0.45, metallic=0.0, emissive=None):
        mat = UsdShade.Material.Define(stage, path)
        sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*diffuse))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
        if emissive is not None:
            sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive))
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        return mat

    # Robotic manipulation workstation scene (table + bin + grasp targets + robot pedestal/arm)
    m_table = make_mat("/World/Mats/Table", (0.62, 0.56, 0.48), roughness=0.6)
    m_red = make_mat("/World/Mats/RedBlock", (0.85, 0.14, 0.12), roughness=0.35)
    m_green = make_mat("/World/Mats/GreenCyl", (0.12, 0.72, 0.25), roughness=0.3)
    m_blue = make_mat("/World/Mats/BlueSphere", (0.14, 0.36, 0.88), roughness=0.2, metallic=0.25)
    m_arm = make_mat("/World/Mats/RobotMetal", (0.82, 0.84, 0.88), roughness=0.22, metallic=0.85)
    m_beacon = make_mat("/World/Mats/Beacon", (0.1, 0.1, 0.1), emissive=(4.0, 2.8, 0.8))

    def add_box(path: str, pos, scale, mat):
        c = UsdGeom.Cube.Define(stage, path)
        c.CreateSizeAttr(1.0)
        xf = UsdGeom.Xformable(c)
        xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
        xf.AddScaleOp().Set(Gf.Vec3f(*scale))
        UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(mat)

    add_box("/World/Table", (0.0, 0.0, -0.05), (1.8, 1.4, 0.1), m_table)
    add_box("/World/RedTarget", (-0.22, 0.12, 0.08), (0.14, 0.14, 0.16), m_red)
    add_box("/World/RobotBase", (0.0, -0.42, 0.18), (0.18, 0.18, 0.36), m_arm)
    add_box("/World/RobotArm", (0.0, -0.22, 0.40), (0.10, 0.42, 0.10), m_arm)
    add_box("/World/EmissiveBeacon", (0.35, 0.30, 0.06), (0.10, 0.10, 0.12), m_beacon)

    cyl = UsdGeom.Cylinder.Define(stage, "/World/GreenTarget")
    cyl.CreateRadiusAttr(0.065)
    cyl.CreateHeightAttr(0.18)
    UsdGeom.Xformable(cyl).AddTranslateOp().Set(Gf.Vec3d(0.18, 0.05, 0.09))
    UsdShade.MaterialBindingAPI.Apply(cyl.GetPrim()).Bind(m_green)

    sph = UsdGeom.Sphere.Define(stage, "/World/BlueTarget")
    sph.CreateRadiusAttr(0.075)
    UsdGeom.Xformable(sph).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.20, 0.075))
    UsdShade.MaterialBindingAPI.Apply(sph.GetPrim()).Bind(m_blue)

    # Studio lighting
    dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
    dome.CreateIntensityAttr(0.45)
    dome.CreateColorAttr(Gf.Vec3f(0.85, 0.90, 1.0))

    key = UsdLux.RectLight.Define(stage, "/World/KeyLight")
    key.CreateWidthAttr(1.4)
    key.CreateHeightAttr(1.0)
    key.CreateIntensityAttr(14.0)
    key.CreateColorAttr(Gf.Vec3f(1.0, 0.95, 0.88))
    kxf = UsdGeom.Xformable(key)
    kxf.AddTranslateOp().Set(Gf.Vec3d(0.4, -0.8, 1.8))
    kxf.AddRotateXOp().Set(24.0)

    # 4-camera multi-view robotic rig
    cam_defs = [
        ("/World/Cams/Overhead", (0.0, -0.05, 1.45), (0.0, 0.02, 0.05)),
        ("/World/Cams/Wrist", (0.0, 0.02, 0.34), (0.0, 0.24, 0.06)),
        ("/World/Cams/LeftShoulder", (-1.05, -0.75, 0.65), (0.0, 0.05, 0.12)),
        ("/World/Cams/RightShoulder", (1.05, -0.75, 0.65), (0.0, 0.05, 0.12)),
    ]
    for path, eye, tgt in cam_defs:
        cam = UsdGeom.Camera.Define(stage, path)
        cam.CreateFocalLengthAttr(26.0)
        cam.CreateHorizontalApertureAttr(36.0)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 50.0))
        up = Gf.Vec3d(0.0, 1.0, 0.0) if "Overhead" in path else Gf.Vec3d(0.0, 0.0, 1.0)
        m = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*tgt), up).GetInverse()
        UsdGeom.Xformable(cam).AddTransformOp().Set(m)

    vp = vp_util.get_active_viewport()
    vp.camera_path = cam_defs[0][0]
    for _ in range(6):
        app.update()

    plugin_so = REPO / "build" / "hd-radeon-pathtracer" / "plugin" / "libhdRadeonPathTracer.so"
    aovs = ("color", "depth", "normal", "albedo", "ids")
    fd_before = len(os.listdir("/proc/self/fd"))
    t0 = time.perf_counter()
    with RadeonPathTracerTensorBridge(plugin_path=plugin_so) as bridge:
        batched, meta = bridge.capture_multicam_batch(
            app=app,
            viewport=vp,
            camera_paths=[c[0] for c in cam_defs],
            aovs=aovs,
            settle_frames=8,
        )
    capture_s = time.perf_counter() - t0
    fd_after = len(os.listdir("/proc/self/fd"))
    fd_delta = fd_after - fd_before

    # Verify all 4 views are distinct & finite on GPU (zero-copy ptr match across all 5 AOVs)
    color = batched["color"]  # (4, H, W, 4) float16 on cuda:0
    depth = batched["depth"]  # (4, H, W) float32 on cuda:0
    normal = batched["normal"]
    albedo = batched["albedo"]
    ids = batched["ids"]

    view_diffs = [
        float((color[0].float() - color[i].float()).abs().mean().item())
        for i in range(1, len(cam_defs))
    ]
    distinct_views = all(d > 0.02 for d in view_diffs)
    all_finite = bool(
        torch.isfinite(color).all()
        and torch.isfinite(depth).all()
        and torch.isfinite(normal).all()
        and torch.isfinite(albedo).all()
    )
    nonzero_ids = int((ids[..., 0] >= 0).sum().item())

    # Feed batched zero-copy RGB-D (4, 4, H, W) directly into a PyTorch ROCm Vision-RL CNN encoder!
    rgb_nchw = color[..., :3].float().clamp(0.0, 10.0).permute(0, 3, 1, 2)
    depth_nchw = depth.clamp(0.0, 10.0).unsqueeze(1) / 10.0
    rgbd = torch.cat([rgb_nchw, depth_nchw], dim=1)  # (4, 4, H, W) on cuda:0

    encoder = nn.Sequential(
        nn.Conv2d(4, 16, kernel_size=5, stride=2, padding=2),
        nn.ReLU(),
        nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d((4, 4)),
        nn.Flatten(),
        nn.Linear(32 * 16, 7),  # 7-DoF robot arm action head
    ).to("cuda:0")
    opt = torch.optim.Adam(encoder.parameters(), lr=1e-3)
    target_action = torch.zeros((len(cam_defs), 7), device="cuda:0")

    t_nn = time.perf_counter()
    losses = []
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        pred = encoder(rgbd)
        loss = nn.functional.mse_loss(pred, target_action)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    torch.cuda.synchronize()
    nn_ms = (time.perf_counter() - t_nn) * 1000.0

    # Save 2x2 visual contact sheet (tonemapped sRGB) for audit
    out_png = os.environ.get("ISAAC_RADEON_MULTICAM_PNG", "/tmp/multicam_zerocopy_vision_rl.png")
    c_np = color[..., :3].float().cpu().numpy()
    c_tm = np.clip(c_np / (1.0 + np.maximum(c_np, 0.0)), 0.0, 1.0)
    c_u8 = np.clip(np.power(c_tm, 1.0 / 2.2) * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    grid = np.zeros((height * 2, width * 2, 3), dtype=np.uint8)
    grid[0:height, 0:width] = c_u8[0]
    grid[0:height, width : width * 2] = c_u8[1]
    grid[height : height * 2, 0:width] = c_u8[2]
    grid[height : height * 2, width : width * 2] = c_u8[3]
    Image.fromarray(grid).save(out_png)

    all_pass = bool(
        all(meta["zero_copy_ptr_match"].values())
        and all_finite
        and distinct_views
        and nonzero_ids > 10000
        and all(np.isfinite(losses))
        and losses[-1] < losses[0]
        and fd_delta <= 2
    )
    report = {
        "capture_elapsed_s": round(capture_s, 3),
        "fd_delta": fd_delta,
        "meta": meta,
        "view_diffs_vs_cam0": [round(d, 4) for d in view_diffs],
        "distinct_views": distinct_views,
        "all_finite": all_finite,
        "valid_prim_id_pixels": nonzero_ids,
        "rgbd_tensor_shape": list(rgbd.shape),
        "rgbd_device": str(rgbd.device),
        "cnn_5step_ms": round(nn_ms, 2),
        "cnn_loss_start": round(losses[0], 6),
        "cnn_loss_end": round(losses[-1], 6),
        "contact_sheet_png": out_png,
        "all_pass": all_pass,
    }
    print("RADEON_MULTICAM_ZEROCOPY_RL=" + json.dumps(report, sort_keys=True), flush=True)
    app.close()
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
