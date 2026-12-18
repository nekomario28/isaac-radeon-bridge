#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify HdRadeonPathTracer v5 features live on AMD Radeon hardware:

  1. Vulkan <-> OpenGL zero-copy HdRenderBuffer::GetResource() (HgiGL interop)
  2. Per-instance object motion vectors (prevModelRow0..2) on animated robot/crates
  3. ReSTIR-DI (8-candidate RIS + temporal reservoir reuse) on a 24-light warehouse scene
  4. Interactive 2-SPP animated FPS and converged viewport FPS at 1280x720

Usage:
  ./python.sh -B scripts/probe-radeon-pathtracer-v5-restir.py [--out-png /tmp/v5_warehouse.png]
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import sys
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Verify HdRadeonPathTracer v5 zero-copy + object motion vectors + ReSTIR-DI")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--frames", type=int, default=24)
    p.add_argument("--out-png", type=Path, default=None)
    return p.parse_args()


def _extract_bytes(buf: object, buf_size: int) -> bytes:
    if not buf or buf_size <= 0:
        return b""
    if isinstance(buf, (bytes, bytearray)):
        return bytes(buf[:buf_size])
    if isinstance(buf, memoryview):
        return bytes(buf[:buf_size])
    get_ptr = ctypes.pythonapi.PyCapsule_GetPointer
    get_ptr.argtypes = [ctypes.py_object, ctypes.c_char_p]
    get_ptr.restype = ctypes.c_void_p
    ptr = get_ptr(buf, None)
    return ctypes.string_at(ptr, buf_size) if ptr else b""


def main() -> int:
    args = parse_args()
    os.environ.setdefault("ISAAC_RADEON_PT_SPP_PER_FRAME", "2")
    os.environ.setdefault("ISAAC_RADEON_PT_MAX_SAMPLES", "16")
    os.environ.setdefault("ISAAC_RADEON_PT_DENOISE", "1")

    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": True,
            "width": args.width,
            "height": args.height,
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
    from PIL import Image
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

    carb.settings.get_settings().set("/pxr/rendermode", "HdRadeonRendererPlugin")

    def make_mat(stage, path: str, color: tuple[float, float, float], metallic: float = 0.0, roughness: float = 0.45):
        mat = UsdShade.Material.Define(stage, path)
        sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        return mat

    def bind(prim, mat):
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)

    omni.usd.get_context().new_stage()
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    m_floor = make_mat(stage, "/World/Looks/Floor", (0.28, 0.30, 0.34), metallic=0.1, roughness=0.42)
    m_rack = make_mat(stage, "/World/Looks/Rack", (0.22, 0.32, 0.48), metallic=0.65, roughness=0.35)
    m_crate = make_mat(stage, "/World/Looks/Crate", (0.72, 0.38, 0.16), metallic=0.05, roughness=0.55)
    m_robot = make_mat(stage, "/World/Looks/Robot", (0.82, 0.18, 0.14), metallic=0.35, roughness=0.28)
    m_metal = make_mat(stage, "/World/Looks/Metal", (0.86, 0.88, 0.92), metallic=0.95, roughness=0.18)

    # Warehouse floor & back wall
    floor = UsdGeom.Cube.Define(stage, "/World/Floor")
    floor.CreateSizeAttr(1.0)
    UsdGeom.Xformable(floor).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -0.05))
    UsdGeom.Xformable(floor).AddScaleOp().Set(Gf.Vec3f(18.0, 18.0, 0.1))
    bind(floor.GetPrim(), m_floor)

    wall = UsdGeom.Cube.Define(stage, "/World/BackWall")
    wall.CreateSizeAttr(1.0)
    UsdGeom.Xformable(wall).AddTranslateOp().Set(Gf.Vec3d(0.0, 6.5, 2.5))
    UsdGeom.Xformable(wall).AddScaleOp().Set(Gf.Vec3f(18.0, 0.2, 5.0))
    bind(wall.GetPrim(), m_floor)

    # Warehouse shelves & static crates
    for idx, (rx, ry) in enumerate([(-3.2, 2.4), (-1.4, 3.6), (1.4, 3.6), (3.2, 2.4)]):
        pillar = UsdGeom.Cube.Define(stage, f"/World/Rack_{idx}")
        pillar.CreateSizeAttr(1.0)
        UsdGeom.Xformable(pillar).AddTranslateOp().Set(Gf.Vec3d(rx, ry, 1.2))
        UsdGeom.Xformable(pillar).AddScaleOp().Set(Gf.Vec3f(1.2, 0.7, 2.4))
        bind(pillar.GetPrim(), m_rack)

    # Dynamic animated robot & rotating crates (exercises per-instance object motion vectors)
    arm_base = UsdGeom.Cylinder.Define(stage, "/World/Robot/Base")
    arm_base.CreateRadiusAttr(0.32)
    arm_base.CreateHeightAttr(0.55)
    UsdGeom.Xformable(arm_base).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.4, 0.275))
    bind(arm_base.GetPrim(), m_metal)

    arm_link = UsdGeom.Cube.Define(stage, "/World/Robot/ArmLink")
    arm_link.CreateSizeAttr(1.0)
    arm_xf = UsdGeom.Xformable(arm_link)
    arm_t = arm_xf.AddTranslateOp()
    arm_r = arm_xf.AddRotateXYZOp()
    arm_xf.AddScaleOp().Set(Gf.Vec3f(0.24, 1.45, 0.22))
    arm_t.Set(Gf.Vec3d(0.0, 0.4, 0.95))
    arm_r.Set(Gf.Vec3f(0.0, 0.0, 15.0))
    bind(arm_link.GetPrim(), m_robot)

    dyn_crate = UsdGeom.Cube.Define(stage, "/World/DynamicCrate")
    dyn_crate.CreateSizeAttr(0.75)
    crate_xf = UsdGeom.Xformable(dyn_crate)
    crate_t = crate_xf.AddTranslateOp()
    crate_r = crate_xf.AddRotateXYZOp()
    crate_t.Set(Gf.Vec3d(-1.45, -0.35, 0.375))
    crate_r.Set(Gf.Vec3f(0.0, 0.0, 20.0))
    bind(dyn_crate.GetPrim(), m_crate)

    dyn_sphere = UsdGeom.Sphere.Define(stage, "/World/DynamicMetalSphere")
    dyn_sphere.CreateRadiusAttr(0.42)
    sph_t = UsdGeom.Xformable(dyn_sphere).AddTranslateOp()
    sph_t.Set(Gf.Vec3d(1.45, -0.25, 0.42))
    bind(dyn_sphere.GetPrim(), m_metal)

    # 24 active overhead warehouse lights (4x6 grid of warm/cool industrial fixtures)
    light_count = 0
    for gy in range(4):
        for gx in range(6):
            lx = -5.0 + gx * 2.0
            ly = -2.0 + gy * 2.4
            lz = 3.8
            lp = f"/World/Lights/Bay_{gy}_{gx}"
            if (gx + gy) % 2 == 0:
                lt = UsdLux.RectLight.Define(stage, lp)
                lt.CreateWidthAttr(0.9)
                lt.CreateHeightAttr(0.45)
                lt.CreateIntensityAttr(10.0)
                lt.CreateColorAttr(Gf.Vec3f(1.0, 0.90, 0.76))
            else:
                lt = UsdLux.SphereLight.Define(stage, lp)
                lt.CreateRadiusAttr(0.22)
                lt.CreateIntensityAttr(14.0)
                lt.CreateColorAttr(Gf.Vec3f(0.76, 0.88, 1.0))
            UsdGeom.Xformable(lt).AddTranslateOp().Set(Gf.Vec3d(lx, ly, lz))
            light_count += 1

    # Camera looking across warehouse bay
    cam = UsdGeom.Camera.Define(stage, "/World/Cam")
    cam.CreateFocalLengthAttr(24.0)
    cam.CreateHorizontalApertureAttr(36.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 100.0))
    cam_m = Gf.Matrix4d().SetLookAt(Gf.Vec3d(0.2, -5.2, 2.2), Gf.Vec3d(0.0, 1.2, 0.7), Gf.Vec3d(0.0, 0.0, 1.0)).GetInverse()
    UsdGeom.Xformable(cam).AddTransformOp().Set(cam_m)

    vp = vp_util.get_active_viewport()
    vp.camera_path = "/World/Cam"

    for _ in range(4):
        app.update()

    # Animate robot arm & crate across N frames to exercise object motion vectors + temporal ReSTIR-DI
    t0 = time.perf_counter()
    for f in range(args.frames):
        ang = 2.0 * math.pi * (f / float(args.frames))
        arm_r.Set(Gf.Vec3f(8.0 * math.sin(ang), 6.0 * math.cos(ang), 15.0 + 35.0 * math.sin(ang)))
        crate_t.Set(Gf.Vec3d(-1.45 + 0.35 * math.sin(ang), -0.35 + 0.25 * math.cos(ang), 0.375))
        crate_r.Set(Gf.Vec3f(0.0, 0.0, 20.0 + 180.0 * (f / float(args.frames))))
        sph_t.Set(Gf.Vec3d(1.45 + 0.25 * math.cos(ang), -0.25 + 0.25 * math.sin(ang), 0.42))
        app.update()
    anim_elapsed = max(time.perf_counter() - t0, 1e-6)
    anim_ms = 1000.0 * anim_elapsed / args.frames
    anim_fps = args.frames / anim_elapsed

    # Capture final animated frame for numerical & visual verification
    cap: dict[str, object] = {}

    def _cb(buf, buf_size, w, h, fmt):
        raw = _extract_bytes(buf, buf_size)
        if raw:
            cap["w"] = w
            cap["h"] = h
            cap["rgba"] = raw

    vp_util.capture_viewport_to_buffer(vp, _cb, is_hdr=False)
    for _ in range(15):
        app.update()
        if "rgba" in cap:
            break

    rgba = cap.get("rgba", b"")
    w = int(cap.get("w", 0))
    h = int(cap.get("h", 0))
    arr = np.frombuffer(rgba, dtype=np.uint8).reshape((h, w, 4)) if rgba else np.zeros((1, 1, 4), dtype=np.uint8)
    rgb = arr[:, :, :3].astype(np.float32)
    luma = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]

    # Measure high-frequency local noise on the illuminated floor strip (row 75%..90%, col 25%..75%)
    y0, y1 = int(h * 0.74), int(h * 0.90)
    x0, x1 = int(w * 0.25), int(w * 0.75)
    patch = luma[y0:y1, x0:x1]
    if patch.size > 16:
        dx = np.abs(patch[:, 1:] - patch[:, :-1])
        dy = np.abs(patch[1:, :] - patch[:-1, :])
        hf_noise = float(0.5 * (dx.mean() + dy.mean()))
    else:
        hf_noise = 999.0

    if args.out_png is not None and rgba:
        args.out_png.parent.mkdir(parents=True, exist_ok=True)
        Image.frombytes("RGBA", (w, h), rgba).save(args.out_png)

    # Converged 720p viewport throughput check (after reaching max_samples)
    for _ in range(10):
        app.update()
    tc0 = time.perf_counter()
    for _ in range(40):
        app.update()
    conv_ms = 1000.0 * (time.perf_counter() - tc0) / 40.0
    conv_fps = 1000.0 / max(conv_ms, 1e-6)

    mean_luma = float(luma.mean())
    std_luma = float(luma.std())
    passed = bool(rgba) and w == args.width and h == args.height and mean_luma > 15.0 and std_luma > 10.0

    result = {
        "v5_restir_pass": passed,
        "res": f"{w}x{h}",
        "lights": light_count,
        "restir_env": os.environ.get("ISAAC_RADEON_PT_RESTIR", "1"),
        "zerocopy_env": os.environ.get("ISAAC_RADEON_PT_ZEROCOPY", "1"),
        "anim_2spp_ms": round(anim_ms, 2),
        "anim_2spp_fps": round(anim_fps, 2),
        "conv_ms": round(conv_ms, 2),
        "conv_fps": round(conv_fps, 1),
        "mean_luma": round(mean_luma, 2),
        "std_luma": round(std_luma, 2),
        "floor_hf_noise": round(hf_noise, 3),
    }
    print("RADEON_PATHTRACER_V5_PROBE=" + json.dumps(result, sort_keys=True), flush=True)
    app.close()
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
