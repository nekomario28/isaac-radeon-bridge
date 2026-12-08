#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Live Isaac Sim 6.0.1 showcase & benchmark for the AMD Radeon Vulkan Ray-Query
Hardware Path Tracer OpenUSD Hydra Render Delegate (HdRadeonRendererPlugin).

Renders two 1280x720, 128-SPP, 6-bounce path-traced scenes directly through
Isaac Sim 6.0.1's `omni.hydra.pxr` viewport on AMD Radeon GPUs:
  1. Studio Material & Optics Showcase (chrome mirror, dielectric glass refraction,
     brushed gold GGX, soft area shadows, crimson/teal multi-bounce GI).
  2. Robotics Lab Showcase (articulated metallic/anodized 6-DOF manipulator arm
     holding a crystal lens orb on a glossy workbench under industrial area lights).
"""

from __future__ import annotations

import argparse
import ctypes
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("ISAAC_RADEON_PT_SPP_PER_FRAME", "8")
os.environ.setdefault("ISAAC_RADEON_PT_MAX_SAMPLES", "128")
os.environ.setdefault("ISAAC_RADEON_PT_MAX_BOUNCES", "6")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render live Isaac Sim 6.0.1 Radeon Path Tracer showcase.")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/assets"))
    parser.add_argument("--passes", type=int, default=18, help="Viewport update frames per scene (~128 SPP at 8 spp/frame)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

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
            ],
        }
    )

    import carb.settings
    import omni.kit.viewport.utility as vp_util
    import omni.usd
    from PIL import Image
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

    settings = carb.settings.get_settings()
    settings.set("/pxr/rendermode", "HdRadeonRendererPlugin")

    def make_pbr_mat(
        stage,
        path: str,
        color: tuple[float, float, float],
        *,
        metallic: float = 0.0,
        roughness: float = 0.4,
        opacity: float = 1.0,
        ior: float = 1.5,
        clearcoat: float = 0.0,
        emissive: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ):
        mat = UsdShade.Material.Define(stage, path)
        sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
        sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opacity))
        sh.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(float(ior))
        if clearcoat > 0.0:
            sh.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(float(clearcoat))
        if any(c > 0.0 for c in emissive):
            sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive))
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        return mat

    def bind_mat(prim, mat) -> None:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)

    def add_smooth_sphere(stage, path: str, pos, radius: float, mat, stacks: int = 44, slices: int = 64) -> None:
        mesh = UsdGeom.Mesh.Define(stage, path)
        pts = []
        norms = []
        counts = []
        indices = []
        for i in range(stacks + 1):
            phi = math.pi * i / stacks
            sp = math.sin(phi)
            cp = math.cos(phi)
            for j in range(slices + 1):
                theta = 2.0 * math.pi * j / slices
                nx = sp * math.cos(theta)
                ny = sp * math.sin(theta)
                nz = cp
                pts.append(Gf.Vec3f(nx * radius, ny * radius, nz * radius))
                norms.append(Gf.Vec3f(nx, ny, nz))
        stride = slices + 1
        for i in range(stacks):
            for j in range(slices):
                a = i * stride + j
                b = (i + 1) * stride + j
                c = (i + 1) * stride + j + 1
                d = i * stride + j + 1
                counts.extend([3, 3])
                indices.extend([a, b, d, b, c, d])
        mesh.CreatePointsAttr(pts)
        mesh.CreateNormalsAttr(norms)
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        mesh.CreateFaceVertexCountsAttr(counts)
        mesh.CreateFaceVertexIndicesAttr(indices)
        xf = UsdGeom.Xformable(mesh)
        xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
        bind_mat(mesh.GetPrim(), mat)

    def add_smooth_cylinder(
        stage,
        path: str,
        pos,
        radius: float,
        height: float,
        mat,
        rot_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
        slices: int = 48,
    ) -> None:
        mesh = UsdGeom.Mesh.Define(stage, path)
        pts = []
        counts = []
        indices = []
        hz = height * 0.5
        # Side ring vertices (bottom + top)
        for j in range(slices):
            th = 2.0 * math.pi * j / slices
            x = radius * math.cos(th)
            y = radius * math.sin(th)
            pts.append(Gf.Vec3f(x, y, -hz))
            pts.append(Gf.Vec3f(x, y, +hz))
        for j in range(slices):
            jn = (j + 1) % slices
            b0, t0 = j * 2, j * 2 + 1
            b1, t1 = jn * 2, jn * 2 + 1
            counts.extend([3, 3])
            indices.extend([b0, b1, t1, b0, t1, t0])
        # Caps
        bot_c = len(pts)
        pts.append(Gf.Vec3f(0.0, 0.0, -hz))
        top_c = len(pts)
        pts.append(Gf.Vec3f(0.0, 0.0, +hz))
        for j in range(slices):
            jn = (j + 1) % slices
            counts.extend([3, 3])
            indices.extend([bot_c, jn * 2, j * 2, top_c, j * 2 + 1, jn * 2 + 1])
        mesh.CreatePointsAttr(pts)
        mesh.CreateFaceVertexCountsAttr(counts)
        mesh.CreateFaceVertexIndicesAttr(indices)
        xf = UsdGeom.Xformable(mesh)
        xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
        if any(abs(r) > 1e-4 for r in rot_xyz):
            xf.AddRotateXYZOp().Set(Gf.Vec3f(*rot_xyz))
        bind_mat(mesh.GetPrim(), mat)

    def add_box(stage, path: str, pos, scale, mat, rot_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> None:
        cube = UsdGeom.Cube.Define(stage, path)
        cube.CreateSizeAttr(1.0)
        xf = UsdGeom.Xformable(cube)
        xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
        if any(abs(r) > 1e-4 for r in rot_xyz):
            xf.AddRotateXYZOp().Set(Gf.Vec3f(*rot_xyz))
        xf.AddScaleOp().Set(Gf.Vec3f(*scale))
        bind_mat(cube.GetPrim(), mat)

    def setup_camera(stage, path: str, eye, target, focal_length: float = 24.0) -> None:
        cam = UsdGeom.Camera.Define(stage, path)
        cam.CreateFocalLengthAttr(focal_length)
        cam.CreateHorizontalApertureAttr(24.0)
        cam.CreateVerticalApertureAttr(24.0 * args.height / args.width)
        look = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0.0, 0.0, 1.0)).GetInverse()
        UsdGeom.Xformable(cam).AddTransformOp().Set(look)

    def capture_viewport_png(vp, out_path: Path) -> dict[str, object]:
        out_path.unlink(missing_ok=True)
        captured: dict[str, object] = {}

        PyCapsule_GetPointer = ctypes.pythonapi.PyCapsule_GetPointer
        PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
        PyCapsule_GetPointer.restype = ctypes.c_void_p

        def _on_buf(buffer, buffer_size, width, height, fmt):
            ptr = PyCapsule_GetPointer(buffer, None) if not isinstance(buffer, int) else buffer
            raw = ctypes.string_at(ptr, buffer_size)
            img = Image.frombytes("RGBA", (width, height), raw)
            img.save(out_path)
            captured["width"] = width
            captured["height"] = height
            captured["bytes"] = out_path.stat().st_size

        vp_util.capture_viewport_to_buffer(vp, _on_buf, is_hdr=False)
        for _ in range(40):
            app.update()
            if captured:
                break
        return captured

    vp = vp_util.get_active_viewport()
    vp.resolution = (args.width, args.height)

    # ── Scene 1: Studio Material & Optics Showcase ───────────────────────────
    omni.usd.get_context().new_stage()
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    m_floor = make_pbr_mat(stage, "/World/Looks/GlossySlate", (0.14, 0.16, 0.20), metallic=0.15, roughness=0.18, clearcoat=0.7)
    m_white = make_pbr_mat(stage, "/World/Looks/StudioWhite", (0.78, 0.78, 0.76), metallic=0.0, roughness=0.85)
    m_red = make_pbr_mat(stage, "/World/Looks/RadeonRed", (0.86, 0.10, 0.14), metallic=0.0, roughness=0.82)
    m_cyan = make_pbr_mat(stage, "/World/Looks/OceanTeal", (0.06, 0.62, 0.74), metallic=0.0, roughness=0.82)
    m_chrome = make_pbr_mat(stage, "/World/Looks/MirrorChrome", (0.97, 0.97, 0.99), metallic=1.0, roughness=0.025)
    m_glass = make_pbr_mat(stage, "/World/Looks/CrystalGlass", (0.76, 0.97, 0.92), metallic=0.0, roughness=0.02, opacity=0.0, ior=1.52)
    m_gold = make_pbr_mat(stage, "/World/Looks/BrushedGold", (0.98, 0.74, 0.24), metallic=1.0, roughness=0.16)
    m_copper = make_pbr_mat(stage, "/World/Looks/PolishedCopper", (0.92, 0.44, 0.30), metallic=1.0, roughness=0.12)

    add_box(stage, "/World/Floor", (0.0, 0.0, -0.05), (9.0, 9.0, 0.1), m_floor)
    add_box(stage, "/World/BackWall", (0.0, 2.6, 1.8), (6.0, 0.1, 3.6), m_white)
    add_box(stage, "/World/LeftWall", (-2.6, 0.0, 1.8), (0.1, 6.0, 3.6), m_red)
    add_box(stage, "/World/RightWall", (2.6, 0.0, 1.8), (0.1, 6.0, 3.6), m_cyan)

    add_smooth_sphere(stage, "/World/ChromeSphere", (-1.22, 0.55, 0.70), 0.70, m_chrome)
    add_smooth_sphere(stage, "/World/GlassSphere", (0.04, -0.35, 0.70), 0.70, m_glass)
    add_smooth_sphere(stage, "/World/GoldSphere", (1.22, 0.50, 0.66), 0.66, m_gold)
    add_box(stage, "/World/CopperBlock", (-1.40, -0.95, 0.22), (0.44, 0.44, 0.44), m_copper, rot_xyz=(0.0, 0.0, 24.0))
    add_box(stage, "/World/WhitePillar", (1.38, -0.90, 0.28), (0.40, 0.40, 0.56), m_white, rot_xyz=(0.0, 0.0, -18.0))

    rect = UsdLux.RectLight.Define(stage, "/World/OverheadAreaLight")
    rect.CreateWidthAttr(2.4)
    rect.CreateHeightAttr(1.6)
    rect.CreateIntensityAttr(5.0)
    rect.CreateColorAttr(Gf.Vec3f(1.0, 0.97, 0.92))
    UsdGeom.Xformable(rect).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.2, 3.1))

    key = UsdLux.SphereLight.Define(stage, "/World/WarmKeyLight")
    key.CreateRadiusAttr(0.35)
    key.CreateIntensityAttr(15.0)
    key.CreateColorAttr(Gf.Vec3f(1.0, 0.88, 0.74))
    UsdGeom.Xformable(key).AddTranslateOp().Set(Gf.Vec3d(-1.8, -2.2, 2.2))

    dome = UsdLux.DomeLight.Define(stage, "/World/StudioDome")
    dome.CreateIntensityAttr(0.32)
    dome.CreateColorAttr(Gf.Vec3f(0.76, 0.85, 1.0))

    setup_camera(stage, "/World/ShowcaseCam", eye=(0.0, -4.4, 1.72), target=(0.0, 0.25, 0.72), focal_length=24.0)
    vp.camera_path = "/World/ShowcaseCam"
    settings.set("/pxr/rendermode", "HdRadeonRendererPlugin")

    # Warmup 2 frames (BLAS/TLAS upload), then benchmark steady-state frames
    for _ in range(2):
        app.update()
    t0 = time.perf_counter()
    for _ in range(args.passes):
        app.update()
    studio_sec = time.perf_counter() - t0
    studio_out = args.out_dir / "radeon-pathtracer-studio-rx7800xt.png"
    studio_info = capture_viewport_png(vp, studio_out)
    print(
        f"SHOWCASE_STUDIO=PASS path={studio_out} res={args.width}x{args.height} "
        f"passes={args.passes} elapsed_s={studio_sec:.3f} ms_per_frame={1000.0 * studio_sec / args.passes:.2f} "
        f"info={studio_info}",
        flush=True,
    )

    # ── Scene 2: Robotics Lab Manipulator + Optical Calibration Workbench ────
    omni.usd.get_context().new_stage()
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    m_bench = make_pbr_mat(stage, "/World/Looks/LabBench", (0.12, 0.14, 0.18), metallic=0.2, roughness=0.20, clearcoat=0.6)
    m_wall = make_pbr_mat(stage, "/World/Looks/LabWall", (0.72, 0.75, 0.80), metallic=0.0, roughness=0.80)
    m_accent = make_pbr_mat(stage, "/World/Looks/LabAccent", (0.10, 0.36, 0.68), metallic=0.0, roughness=0.72)
    m_arm_red = make_pbr_mat(stage, "/World/Looks/AnodizedRed", (0.88, 0.14, 0.18), metallic=0.85, roughness=0.22, clearcoat=0.7)
    m_titanium = make_pbr_mat(stage, "/World/Looks/BrushedTitanium", (0.76, 0.78, 0.82), metallic=0.95, roughness=0.18)
    m_dark_joint = make_pbr_mat(stage, "/World/Looks/CarbonJoint", (0.12, 0.13, 0.15), metallic=0.6, roughness=0.30)
    m_chrome2 = make_pbr_mat(stage, "/World/Looks/ChromeCalib", (0.98, 0.98, 0.99), metallic=1.0, roughness=0.02)
    m_glass2 = make_pbr_mat(stage, "/World/Looks/OpticOrb", (0.78, 0.96, 1.0), metallic=0.0, roughness=0.015, opacity=0.0, ior=1.54)
    m_gold2 = make_pbr_mat(stage, "/World/Looks/GoldTarget", (0.98, 0.76, 0.25), metallic=1.0, roughness=0.14)
    m_led = make_pbr_mat(stage, "/World/Looks/StatusLed", (0.1, 0.9, 1.0), roughness=0.2, emissive=(0.2, 2.2, 3.0))

    # Lab environment
    add_box(stage, "/World/Workbench", (0.0, 0.0, -0.05), (8.0, 8.0, 0.1), m_bench)
    add_box(stage, "/World/BackWall", (0.0, 2.5, 1.8), (8.0, 0.1, 3.8), m_wall)
    add_box(stage, "/World/SideWall", (-2.6, 0.0, 1.8), (0.1, 6.0, 3.8), m_accent)

    # 6-DOF Manipulator Arm Assembly
    add_smooth_cylinder(stage, "/World/Robot/BasePlate", (-0.55, 0.25, 0.05), 0.42, 0.10, m_dark_joint)
    add_smooth_cylinder(stage, "/World/Robot/Turret", (-0.55, 0.25, 0.24), 0.24, 0.30, m_titanium)
    add_smooth_sphere(stage, "/World/Robot/ShoulderJoint", (-0.55, 0.25, 0.45), 0.20, m_dark_joint, 28, 40)
    # Upper arm angled forward-up
    add_smooth_cylinder(stage, "/World/Robot/UpperArm", (-0.30, 0.18, 0.88), 0.11, 0.88, m_arm_red, rot_xyz=(-8.0, 28.0, 0.0))
    add_smooth_sphere(stage, "/World/Robot/ElbowJoint", (-0.06, 0.10, 1.24), 0.16, m_titanium, 28, 40)
    add_smooth_cylinder(stage, "/World/Robot/ElbowRing", (-0.06, 0.10, 1.24), 0.175, 0.06, m_led, rot_xyz=(90.0, 0.0, 0.0))
    # Forearm reaching right-down toward crystal calibration orb
    add_smooth_cylinder(stage, "/World/Robot/ForeArm", (0.38, 0.02, 1.08), 0.085, 0.86, m_arm_red, rot_xyz=(6.0, 108.0, 0.0))
    add_smooth_sphere(stage, "/World/Robot/WristJoint", (0.76, -0.04, 0.94), 0.11, m_chrome2, 28, 40)
    add_smooth_cylinder(stage, "/World/Robot/WristCollar", (0.76, -0.04, 0.80), 0.08, 0.14, m_dark_joint)
    # Parallel gripper fingers framing the lifted crystal orb
    add_box(stage, "/World/Robot/GripperBar", (0.76, -0.04, 0.72), (0.34, 0.09, 0.06), m_titanium)
    add_box(stage, "/World/Robot/FingerL", (0.61, -0.04, 0.56), (0.045, 0.07, 0.28), m_chrome2)
    add_box(stage, "/World/Robot/FingerR", (0.91, -0.04, 0.56), (0.045, 0.07, 0.28), m_chrome2)

    # Crystal lens orb being grasped + calibration targets on workbench
    add_smooth_sphere(stage, "/World/Props/CrystalOrb", (0.76, -0.04, 0.50), 0.22, m_glass2, 44, 64)
    add_smooth_sphere(stage, "/World/Props/ChromeRef", (-1.18, -0.45, 0.36), 0.36, m_chrome2, 44, 64)
    add_smooth_sphere(stage, "/World/Props/GoldRef", (1.32, 0.52, 0.34), 0.34, m_gold2, 44, 64)
    add_box(stage, "/World/Props/CalibPedestal", (0.76, -0.04, 0.08), (0.58, 0.58, 0.16), m_titanium)

    # Studio Lab Lights
    l_top = UsdLux.RectLight.Define(stage, "/World/LabOverheadLight")
    l_top.CreateWidthAttr(2.8)
    l_top.CreateHeightAttr(1.4)
    l_top.CreateIntensityAttr(5.2)
    l_top.CreateColorAttr(Gf.Vec3f(0.98, 0.98, 1.0))
    UsdGeom.Xformable(l_top).AddTranslateOp().Set(Gf.Vec3d(0.2, -0.2, 3.0))

    l_warm = UsdLux.SphereLight.Define(stage, "/World/LabKeyLight")
    l_warm.CreateRadiusAttr(0.35)
    l_warm.CreateIntensityAttr(16.0)
    l_warm.CreateColorAttr(Gf.Vec3f(1.0, 0.86, 0.70))
    UsdGeom.Xformable(l_warm).AddTranslateOp().Set(Gf.Vec3d(2.0, -2.2, 2.0))

    l_dome = UsdLux.DomeLight.Define(stage, "/World/LabDome")
    l_dome.CreateIntensityAttr(0.30)
    l_dome.CreateColorAttr(Gf.Vec3f(0.72, 0.84, 1.0))

    setup_camera(stage, "/World/LabCam", eye=(0.25, -3.55, 1.45), target=(0.15, 0.15, 0.65), focal_length=26.0)
    vp.camera_path = "/World/LabCam"
    settings.set("/pxr/rendermode", "HdRadeonRendererPlugin")

    for _ in range(2):
        app.update()
    t1 = time.perf_counter()
    for _ in range(args.passes):
        app.update()
    robot_sec = time.perf_counter() - t1
    robot_out = args.out_dir / "radeon-pathtracer-robot-rx7800xt.png"
    robot_info = capture_viewport_png(vp, robot_out)
    print(
        f"SHOWCASE_ROBOT=PASS path={robot_out} res={args.width}x{args.height} "
        f"passes={args.passes} elapsed_s={robot_sec:.3f} ms_per_frame={1000.0 * robot_sec / args.passes:.2f} "
        f"info={robot_info}",
        flush=True,
    )

    app.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
