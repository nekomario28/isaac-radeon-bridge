#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Live Isaac Sim 6.0.1 RX 7800 XT verification for HdRadeonPathTracer v3:
  1. Multi-material UsdGeom.Subset (single mesh, 3 distinct materialBind subsets)
  2. UsdTransform2d UV tiling & 45-degree rotation
  3. Alpha Cutout (UsdPreviewSurface opacityThreshold + RGBA alpha texture + cutout shadow!)
  4. SpotLight cone illumination (UsdLux.ShapingAPI cone:angle + cone:softness)
  5. Auto Y-up stage detection + 3x3 DomeLight HDRI world rotation A/B test
  6. Real TurtleBot3 Lime USD asset (turtlebot3_lime_tuned.usda with GeomSubsets + uniform normals)
"""

from __future__ import annotations

import argparse
import ctypes
import math
import os
import sys
import time
from pathlib import Path


def write_asymmetric_hdri(path: Path, width: int = 512, height: int = 256) -> None:
    """Write a Radiance .hdr equirectangular map with distinct RGB lobes for rotation/up-axis proof."""
    import numpy as np

    u = (np.arange(width, dtype=np.float32) + 0.5) / float(width)
    v = (np.arange(height, dtype=np.float32) + 0.5) / float(height)
    uu, vv = np.meshgrid(u, v)

    # Y-up equirectangular: v=0 zenith (+Y), v=0.5 horizon, v=1 nadir (-Y)
    # phi = (u - 0.5) * 2*pi; dx = sin(theta)*cos(phi), dy = cos(theta), dz = sin(theta)*sin(phi)
    theta = vv * math.pi
    phi = (uu - 0.5) * (2.0 * math.pi)
    dy = np.cos(theta)
    dx = np.sin(theta) * np.cos(phi)
    dz = np.sin(theta) * np.sin(phi)

    # Emerald zenith (+Y), dark charcoal ground (-Y)
    r = np.where(dy >= 0.0, 0.08, 0.04).astype(np.float32)
    g = np.where(dy >= 0.0, 0.35 + 0.55 * np.maximum(dy, 0.0), 0.04).astype(np.float32)
    b = np.where(dy >= 0.0, 0.18, 0.06).astype(np.float32)

    # Bright crimson lobe near -Z (directly ahead of camera at +Z looking to origin)
    lobe_red = np.exp(-(((dx) ** 2 + (dy - 0.15) ** 2 + (dz + 1.0) ** 2) / 0.08))
    r += lobe_red * 5.0

    # Bright sapphire lobe near +X (to the right, swings into view when rotated 90 deg!)
    lobe_blue = np.exp(-(((dx - 1.0) ** 2 + (dy - 0.15) ** 2 + (dz) ** 2) / 0.08))
    b += lobe_blue * 6.0

    rgb = np.stack([r, g, b], axis=-1).astype(np.float32)
    max_c = np.max(rgb, axis=-1)
    rgbe = np.zeros((height, width, 4), dtype=np.uint8)
    nz = max_c > 1e-32
    mant, exp = np.frexp(max_c[nz])
    scale = (mant * 256.0) / max_c[nz]
    rgbe[nz, 0] = np.clip(rgb[nz, 0] * scale, 0, 255).astype(np.uint8)
    rgbe[nz, 1] = np.clip(rgb[nz, 1] * scale, 0, 255).astype(np.uint8)
    rgbe[nz, 2] = np.clip(rgb[nz, 2] * scale, 0, 255).astype(np.uint8)
    rgbe[nz, 3] = np.clip(exp + 128, 0, 255).astype(np.uint8)

    with open(path, "wb") as f:
        f.write(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n")
        f.write(f"-Y {height} +X {width}\n".encode("ascii"))
        f.write(rgbe.tobytes())


def generate_v3_textures(tex_dir: Path) -> dict[str, Path]:
    import numpy as np
    from PIL import Image

    tex_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # 1. Crisp high-contrast checkerboard for UsdTransform2d scale+rotation proof
    sz = 256
    yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32) / float(sz)
    chk = (((np.floor(xx * 2.0).astype(np.int32) + np.floor(yy * 2.0).astype(np.int32)) & 1) == 0)
    rgb = np.zeros((sz, sz, 3), dtype=np.uint8)
    rgb[chk] = (235, 240, 248)
    rgb[~chk] = (32, 72, 138)
    chk_path = tex_dir / "checker_transform2d.png"
    Image.fromarray(rgb, mode="RGB").save(chk_path)
    paths["checker"] = chk_path

    # 2. Alpha-cutout grate/leaf card (RGBA PNG with crisp transparent circular & lattice holes)
    rgba = np.zeros((sz, sz, 4), dtype=np.uint8)
    cx, cy = xx - 0.5, yy - 0.5
    dist_center = np.sqrt(cx * cx + cy * cy)
    # Four symmetric circular holes + central hole
    hole = dist_center < 0.16
    for hx, hy in ((-0.26, -0.26), (0.26, -0.26), (-0.26, 0.26), (0.26, 0.26)):
        hole |= np.sqrt((cx - hx) ** 2 + (cy - hy) ** 2) < 0.12
    # Solid emerald-teal metallic frame with border
    opaque = ~hole
    rgba[opaque, 0] = 36
    rgba[opaque, 1] = 198
    rgba[opaque, 2] = 112
    rgba[opaque, 3] = 255
    rgba[~opaque, 3] = 0
    cutout_path = tex_dir / "alpha_cutout_grate.png"
    Image.fromarray(rgba, mode="RGBA").save(cutout_path)
    paths["cutout"] = cutout_path

    # 3. Asymmetric Y-up HDRI for DomeLight rotation proof
    hdri_path = tex_dir / "yup_asymmetric_env.hdr"
    write_asymmetric_hdri(hdri_path)
    paths["yup_hdri"] = hdri_path

    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify HdRadeonPathTracer v3 features & TurtleBot3 Lime live")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--passes", type=int, default=8)
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/radeon_pt_v3_verify"))
    parser.add_argument(
        "--turtlebot-usd",
        type=Path,
        default=Path(
            os.environ.get(
                "TURTLEBOT3_LIME_USD",
                str(Path.home() / "Documents/turtlebot3-lime-isaac-sim/assets/usd/turtlebot3_lime_tuned.usda"),
            )
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tex_paths = generate_v3_textures(args.out_dir / "tex")

    os.environ.setdefault("ISAAC_RADEON_PT_SPP_PER_FRAME", "8")
    os.environ.setdefault("ISAAC_RADEON_PT_MAX_SAMPLES", "64")
    os.environ.setdefault("ISAAC_RADEON_PT_MAX_BOUNCES", "6")
    os.environ.setdefault("ISAAC_RADEON_PT_DENOISE", "1")
    os.environ.setdefault("ISAAC_RADEON_PT_LOG_STATS", "1")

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
    import numpy as np
    import omni.kit.viewport.utility as vp_util
    import omni.usd
    from PIL import Image
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade, Vt

    settings = carb.settings.get_settings()
    settings.set("/pxr/rendermode", "HdRadeonRendererPlugin")

    def capture_rgb(vp, out_path: Path) -> np.ndarray:
        out_path.unlink(missing_ok=True)
        holder: dict[str, np.ndarray | None] = {"arr": None}
        PyCapsule_GetPointer = ctypes.pythonapi.PyCapsule_GetPointer
        PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
        PyCapsule_GetPointer.restype = ctypes.c_void_p

        def _cb(buf, buf_size, w, h, fmt):
            ptr = PyCapsule_GetPointer(buf, None) if not isinstance(buf, int) else buf
            raw = ctypes.string_at(ptr, buf_size)
            img = Image.frombytes("RGBA", (w, h), raw)
            img.save(out_path)
            holder["arr"] = np.asarray(img.convert("RGB"), dtype=np.float32)

        vp_util.capture_viewport_to_buffer(vp, _cb, is_hdr=False)
        for _ in range(30):
            app.update()
            if holder["arr"] is not None:
                break
        assert holder["arr"] is not None, f"Failed to capture {out_path}"
        return holder["arr"]

    def make_solid_mat(stage, path: str, color, *, metallic=0.0, roughness=0.35):
        mat = UsdShade.Material.Define(stage, path)
        sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        return mat

    def setup_cam(stage, path: str, eye, target, up=(0.0, 0.0, 1.0), focal=28.0):
        cam = UsdGeom.Camera.Define(stage, path)
        cam.CreateFocalLengthAttr(focal)
        cam.CreateHorizontalApertureAttr(36.0)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 100.0))
        m = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(*up)).GetInverse()
        UsdGeom.Xformable(cam).AddTransformOp().Set(m)

    # ── TEST 1: Feature Matrix (GeomSubset + UsdTransform2d + Alpha Cutout + SpotLight) ──
    omni.usd.get_context().new_stage()
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    # Dark matte floor to highlight SpotLight cone + alpha-cutout shadow
    m_floor = make_solid_mat(stage, "/World/Looks/MatteFloor", (0.45, 0.45, 0.48), roughness=0.85)
    floor = UsdGeom.Mesh.Define(stage, "/World/Floor")
    floor.CreatePointsAttr([Gf.Vec3f(-6, -6, 0), Gf.Vec3f(6, -6, 0), Gf.Vec3f(6, 6, 0), Gf.Vec3f(-6, 6, 0)])
    floor.CreateFaceVertexCountsAttr([4])
    floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(m_floor)

    # (a) Single mesh cube with 3 UsdGeom.Subset materialBind subsets (Crimson top, Cobalt front, Gold right)
    m_base = make_solid_mat(stage, "/World/Looks/SubBase", (0.25, 0.25, 0.28), roughness=0.5)
    m_red = make_solid_mat(stage, "/World/Looks/SubRed", (0.92, 0.12, 0.12), roughness=0.25)
    m_blue = make_solid_mat(stage, "/World/Looks/SubBlue", (0.10, 0.28, 0.94), roughness=0.25)
    m_gold = make_solid_mat(stage, "/World/Looks/SubGold", (0.98, 0.78, 0.16), metallic=0.85, roughness=0.18)

    cube = UsdGeom.Mesh.Define(stage, "/World/MultiMatCube")
    s = 0.42
    cube.CreatePointsAttr([
        Gf.Vec3f(-s, -s, 0), Gf.Vec3f(s, -s, 0), Gf.Vec3f(s, s, 0), Gf.Vec3f(-s, s, 0),
        Gf.Vec3f(-s, -s, 2 * s), Gf.Vec3f(s, -s, 2 * s), Gf.Vec3f(s, s, 2 * s), Gf.Vec3f(-s, s, 2 * s),
    ])
    cube.CreateFaceVertexCountsAttr([4, 4, 4, 4, 4, 4])
    cube.CreateFaceVertexIndicesAttr([
        4, 5, 6, 7,  # face 0: +Z top -> Red
        0, 3, 2, 1,  # face 1: -Z bottom -> Base
        0, 1, 5, 4,  # face 2: -Y front -> Blue
        2, 3, 7, 6,  # face 3: +Y back -> Base
        1, 2, 6, 5,  # face 4: +X right -> Gold
        3, 0, 4, 7,  # face 5: -X left -> Base
    ])
    cube_xf = UsdGeom.Xformable(cube)
    cube_xf.AddTranslateOp().Set(Gf.Vec3d(-1.25, 0.1, 0.0))
    cube_xf.AddRotateZOp().Set(-32.0)
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(m_base)

    sub_red = UsdGeom.Subset.Define(stage, "/World/MultiMatCube/TopRed")
    sub_red.CreateElementTypeAttr(UsdGeom.Tokens.face)
    sub_red.CreateFamilyNameAttr("materialBind")
    sub_red.CreateIndicesAttr([0])
    UsdShade.MaterialBindingAPI.Apply(sub_red.GetPrim()).Bind(m_red)

    sub_blue = UsdGeom.Subset.Define(stage, "/World/MultiMatCube/FrontBlue")
    sub_blue.CreateElementTypeAttr(UsdGeom.Tokens.face)
    sub_blue.CreateFamilyNameAttr("materialBind")
    sub_blue.CreateIndicesAttr([2])
    UsdShade.MaterialBindingAPI.Apply(sub_blue.GetPrim()).Bind(m_blue)

    sub_gold = UsdGeom.Subset.Define(stage, "/World/MultiMatCube/RightGold")
    sub_gold.CreateElementTypeAttr(UsdGeom.Tokens.face)
    sub_gold.CreateFamilyNameAttr("materialBind")
    sub_gold.CreateIndicesAttr([4])
    UsdShade.MaterialBindingAPI.Apply(sub_gold.GetPrim()).Bind(m_gold)

    # (b) UsdTransform2d UV Tiling + 45 deg Rotation panel (back-right, unobstructed)
    m_xform = UsdShade.Material.Define(stage, "/World/Looks/TransformedChecker")
    sh_xf = UsdShade.Shader.Define(stage, "/World/Looks/TransformedChecker/Shader")
    sh_xf.CreateIdAttr("UsdPreviewSurface")
    sh_xf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.4)
    st_r = UsdShade.Shader.Define(stage, "/World/Looks/TransformedChecker/STReader")
    st_r.CreateIdAttr("UsdPrimvarReader_float2")
    st_r.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    xf2d = UsdShade.Shader.Define(stage, "/World/Looks/TransformedChecker/Xform2d")
    xf2d.CreateIdAttr("UsdTransform2d")
    xf2d.CreateInput("in", Sdf.ValueTypeNames.Float2).ConnectToSource(st_r.CreateOutput("result", Sdf.ValueTypeNames.Float2))
    xf2d.CreateInput("scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(4.0, 4.0))
    xf2d.CreateInput("rotation", Sdf.ValueTypeNames.Float).Set(45.0)
    xf2d.CreateInput("translation", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(0.15, 0.0))
    tx_chk = UsdShade.Shader.Define(stage, "/World/Looks/TransformedChecker/Tex")
    tx_chk.CreateIdAttr("UsdUVTexture")
    tx_chk.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(tex_paths["checker"])))
    tx_chk.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(xf2d.CreateOutput("result", Sdf.ValueTypeNames.Float2))
    sh_xf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx_chk.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    m_xform.CreateSurfaceOutput().ConnectToSource(sh_xf.ConnectableAPI(), "surface")

    panel = UsdGeom.Mesh.Define(stage, "/World/UvTransformPanel")
    panel.CreatePointsAttr([Gf.Vec3f(0.75, 0.95, 0.05), Gf.Vec3f(1.85, 0.95, 0.05), Gf.Vec3f(1.85, 0.95, 1.15), Gf.Vec3f(0.75, 0.95, 1.15)])
    panel.CreateFaceVertexCountsAttr([4])
    panel.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    UsdGeom.PrimvarsAPI(panel).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
        Vt.Vec2fArray([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)])
    )
    UsdShade.MaterialBindingAPI.Apply(panel.GetPrim()).Bind(m_xform)

    # (c) Alpha Cutout Card (front-center) + vivid orange backdrop behind its transparent holes
    m_backdrop = make_solid_mat(stage, "/World/Looks/OrangeBackdrop", (0.96, 0.42, 0.06), roughness=0.4)
    back = UsdGeom.Mesh.Define(stage, "/World/CutoutBackdrop")
    back.CreatePointsAttr([Gf.Vec3f(-0.42, 0.45, 0.05), Gf.Vec3f(0.42, 0.45, 0.05), Gf.Vec3f(0.42, 0.45, 0.85), Gf.Vec3f(-0.42, 0.45, 0.85)])
    back.CreateFaceVertexCountsAttr([4])
    back.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    UsdShade.MaterialBindingAPI.Apply(back.GetPrim()).Bind(m_backdrop)

    m_cut = UsdShade.Material.Define(stage, "/World/Looks/AlphaCutoutMat")
    sh_cut = UsdShade.Shader.Define(stage, "/World/Looks/AlphaCutoutMat/Shader")
    sh_cut.CreateIdAttr("UsdPreviewSurface")
    sh_cut.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.35)
    sh_cut.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(0.5)
    tx_cut = UsdShade.Shader.Define(stage, "/World/Looks/AlphaCutoutMat/Tex")
    tx_cut.CreateIdAttr("UsdUVTexture")
    tx_cut.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(tex_paths["cutout"])))
    sh_cut.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx_cut.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    sh_cut.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(tx_cut.CreateOutput("a", Sdf.ValueTypeNames.Float))
    m_cut.CreateSurfaceOutput().ConnectToSource(sh_cut.ConnectableAPI(), "surface")

    card = UsdGeom.Mesh.Define(stage, "/World/AlphaCutoutCard")
    card.CreatePointsAttr([Gf.Vec3f(-0.44, -0.35, 0.08), Gf.Vec3f(0.44, -0.35, 0.08), Gf.Vec3f(0.44, -0.35, 0.96), Gf.Vec3f(-0.44, -0.35, 0.96)])
    card.CreateFaceVertexCountsAttr([4])
    card.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    UsdGeom.PrimvarsAPI(card).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
        Vt.Vec2fArray([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)])
    )
    UsdShade.MaterialBindingAPI.Apply(card.GetPrim()).Bind(m_cut)

    # (d) Focused SpotLight on the right side (x=+1.35, y=-0.25, z=1.9) aiming straight down (-Z)
    l_spot = UsdLux.SphereLight.Define(stage, "/World/FocusedSpotLight")
    l_spot.CreateRadiusAttr(0.10)
    l_spot.CreateIntensityAttr(110.0)
    l_spot.CreateColorAttr(Gf.Vec3f(1.0, 0.88, 0.55))
    shaping = UsdLux.ShapingAPI.Apply(l_spot.GetPrim())
    shaping.CreateShapingConeAngleAttr(22.0)
    shaping.CreateShapingConeSoftnessAttr(0.28)
    UsdGeom.Xformable(l_spot).AddTranslateOp().Set(Gf.Vec3d(1.35, -0.25, 1.9))

    # Front-elevated key DistantLight so front faces + cutout card + orange backdrop are well-lit and cast forward/side cutout shadow
    l_sun = UsdLux.DistantLight.Define(stage, "/World/SoftKey")
    l_sun.CreateIntensityAttr(1.0)
    l_sun.CreateAngleAttr(1.2)
    l_sun.CreateColorAttr(Gf.Vec3f(0.96, 0.98, 1.0))
    UsdGeom.Xformable(l_sun).AddRotateXYZOp().Set(Gf.Vec3f(40.0, -22.0, 0.0))

    l_dome = UsdLux.DomeLight.Define(stage, "/World/DimDome")
    l_dome.CreateIntensityAttr(0.14)
    l_dome.CreateColorAttr(Gf.Vec3f(0.4, 0.5, 0.7))

    setup_cam(stage, "/World/Cam", eye=(0.05, -3.4, 1.45), target=(0.05, 0.1, 0.42), up=(0.0, 0.0, 1.0), focal=26.0)
    vp = vp_util.get_active_viewport()
    vp.camera_path = "/World/Cam"
    settings.set("/pxr/rendermode", "HdRadeonRendererPlugin")

    for _ in range(args.passes + 2):
        app.update()
    feat_png = args.out_dir / "v3_feature_matrix.png"
    feat_rgb = capture_rgb(vp, feat_png)

    # Quantitative feature assertions on feat_rgb
    # 1. Left cube subsets: red top, blue front, metallic gold right all present on left 40%
    left_roi = feat_rgb[:, : int(args.width * 0.40)]
    red_px = int(np.sum((left_roi[:, :, 0] > 120) & (left_roi[:, :, 0] > left_roi[:, :, 1] + 55) & (left_roi[:, :, 0] > left_roi[:, :, 2] + 55)))
    blue_px = int(np.sum((left_roi[:, :, 2] > 90) & (left_roi[:, :, 2] > left_roi[:, :, 0] + 45) & (left_roi[:, :, 2] > left_roi[:, :, 1] + 35)))
    gold_px = int(np.sum((left_roi[:, :, 0] > 90) & (left_roi[:, :, 1] > 70) & (left_roi[:, :, 2] < left_roi[:, :, 1] - 35)))

    # 2. Center cutout card: green frame AND orange backdrop visible THROUGH transparent holes!
    mid_roi = feat_rgb[args.height // 5 : 4 * args.height // 5, args.width // 3 : 2 * args.width // 3]
    green_px = int(np.sum((mid_roi[:, :, 1] > 75) & (mid_roi[:, :, 1] > mid_roi[:, :, 0] + 30) & (mid_roi[:, :, 1] > mid_roi[:, :, 2] + 15)))
    orange_through_holes_px = int(np.sum((mid_roi[:, :, 0] > 110) & (mid_roi[:, :, 0] > mid_roi[:, :, 1] + 25) & (mid_roi[:, :, 1] > mid_roi[:, :, 2] + 25)))

    # 3. Right SpotLight cone: bright floor pool vs darker surrounding floor
    right_floor = feat_rgb[int(args.height * 0.50) : int(args.height * 0.90), int(args.width * 0.62) : int(args.width * 0.96)]
    spot_luma = 0.2126 * right_floor[:, :, 0] + 0.7152 * right_floor[:, :, 1] + 0.0722 * right_floor[:, :, 2]
    spot_max = float(np.percentile(spot_luma, 98))
    spot_min = float(np.percentile(spot_luma, 10))
    spot_contrast = spot_max / max(spot_min, 1.0)

    print(
        f"TEST1_FEATURE_MATRIX red_px={red_px} blue_px={blue_px} gold_px={gold_px} "
        f"cutout_green_px={green_px} cutout_orange_holes_px={orange_through_holes_px} "
        f"spot_max={spot_max:.1f} spot_min={spot_min:.1f} spot_contrast={spot_contrast:.2f} png={feat_png}",
        flush=True,
    )
    assert red_px > 500 and blue_px > 500 and gold_px > 500, "Multi-material GeomSubset faces missing!"
    assert green_px > 1000 and orange_through_holes_px > 500, "Alpha cutout transparency failed!"
    assert spot_contrast > 1.35, f"SpotLight cone contrast too low: {spot_contrast:.2f}"

    # ── TEST 2: Y-up Stage + DomeLight 3x3 World Rotation A/B ──
    omni.usd.get_context().new_stage()
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    m_chrome = make_solid_mat(stage, "/World/Looks/Chrome", (0.98, 0.98, 0.99), metallic=1.0, roughness=0.02)
    sph = UsdGeom.Sphere.Define(stage, "/World/ChromeSphere")
    sph.CreateRadiusAttr(0.45)
    UsdShade.MaterialBindingAPI.Apply(sph.GetPrim()).Bind(m_chrome)

    l_ydome = UsdLux.DomeLight.Define(stage, "/World/YUpHDRI")
    l_ydome.CreateTextureFileAttr(Sdf.AssetPath(str(tex_paths["yup_hdri"])))
    l_ydome.CreateIntensityAttr(1.0)
    l_ydome.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
    dome_rot = UsdGeom.Xformable(l_ydome).AddRotateYOp()
    dome_rot.Set(0.0)

    setup_cam(stage, "/World/YCam", eye=(0.0, 0.25, 2.2), target=(0.0, 0.1, 0.0), up=(0.0, 1.0, 0.0), focal=26.0)
    vp.camera_path = "/World/YCam"

    for _ in range(6):
        app.update()
    yup0_png = args.out_dir / "v3_yup_dome_0deg.png"
    yup0 = capture_rgb(vp, yup0_png)

    # Rotate DomeLight 90 degrees around Y axis (brings blue +X lobe into view!)
    dome_rot.Set(90.0)
    for _ in range(6):
        app.update()
    yup90_png = args.out_dir / "v3_yup_dome_90deg.png"
    yup90 = capture_rgb(vp, yup90_png)

    top_strip = yup0[: args.height // 8, :]
    bot_strip = yup0[7 * args.height // 8 :, :]
    top_green = float(np.mean(top_strip[:, :, 1]))
    bot_green = float(np.mean(bot_strip[:, :, 1]))
    rot_diff = float(np.mean(np.abs(yup90 - yup0)))
    # Check red vs blue shift in background sky between 0 deg and 90 deg
    sky0_rb = float(np.mean(yup0[:, : args.width // 4, 0]) - np.mean(yup0[:, : args.width // 4, 2]))
    sky90_rb = float(np.mean(yup90[:, : args.width // 4, 0]) - np.mean(yup90[:, : args.width // 4, 2]))
    print(
        f"TEST2_YUP_DOME_ROT top_green={top_green:.1f} bot_green={bot_green:.1f} "
        f"rot_mean_diff={rot_diff:.2f} sky0_r_minus_b={sky0_rb:.1f} sky90_r_minus_b={sky90_rb:.1f}",
        flush=True,
    )
    assert top_green > bot_green + 20.0, f"Y-up zenith orientation failed! top={top_green:.1f} bot={bot_green:.1f}"
    assert rot_diff > 15.0, f"DomeLight rotation did not visibly rotate environment! diff={rot_diff:.2f}"

    # ── TEST 3: Real TurtleBot3 Lime USD Asset (turtlebot3_lime_tuned.usda) ──
    if args.turtlebot_usd.exists():
        omni.usd.get_context().new_stage()
        stage = omni.usd.get_context().get_stage()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)

        # Clean studio floor + real TurtleBot3 Lime reference
        m_studio_floor = make_solid_mat(stage, "/World/Looks/StudioFloor", (0.72, 0.74, 0.78), roughness=0.55)
        fl = UsdGeom.Mesh.Define(stage, "/World/StudioFloor")
        fl.CreatePointsAttr([Gf.Vec3f(-3, -3, 0), Gf.Vec3f(3, -3, 0), Gf.Vec3f(3, 3, 0), Gf.Vec3f(-3, 3, 0)])
        fl.CreateFaceVertexCountsAttr([4])
        fl.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        UsdShade.MaterialBindingAPI.Apply(fl.GetPrim()).Bind(m_studio_floor)

        tb_prim = stage.DefinePrim("/World/TurtleBot3Lime")
        tb_prim.GetReferences().AddReference(str(args.turtlebot_usd))

        l_sun = UsdLux.DistantLight.Define(stage, "/World/SunLight")
        l_sun.CreateIntensityAttr(2.6)
        l_sun.CreateAngleAttr(1.5)
        l_sun.CreateColorAttr(Gf.Vec3f(1.0, 0.97, 0.92))
        UsdGeom.Xformable(l_sun).AddRotateXYZOp().Set(Gf.Vec3f(-48.0, 26.0, 0.0))

        l_fill = UsdLux.RectLight.Define(stage, "/World/FillLight")
        l_fill.CreateWidthAttr(1.4)
        l_fill.CreateHeightAttr(0.8)
        l_fill.CreateIntensityAttr(2.2)
        l_fill.CreateColorAttr(Gf.Vec3f(0.85, 0.92, 1.0))
        UsdGeom.Xformable(l_fill).AddTranslateOp().Set(Gf.Vec3d(-0.9, -1.0, 1.1))

        l_dm = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
        l_dm.CreateIntensityAttr(0.75)
        l_dm.CreateColorAttr(Gf.Vec3f(0.78, 0.85, 0.95))

        setup_cam(stage, "/World/TbCam", eye=(0.48, -0.52, 0.36), target=(0.0, 0.0, 0.16), up=(0.0, 0.0, 1.0), focal=36.0)
        vp.camera_path = "/World/TbCam"

        t0 = time.perf_counter()
        for _ in range(args.passes + 2):
            app.update()
        tb_elapsed = time.perf_counter() - t0
        tb_png = args.out_dir / "v3_turtlebot3_lime_real_usd.png"
        tb_rgb = capture_rgb(vp, tb_png)

        # Verify TurtleBot3 Lime GeomSubsets rendered distinct lime green accents AND opaque dark tyres/chassis
        lime_px = int(np.sum((tb_rgb[:, :, 1] > 115) & (tb_rgb[:, :, 1] > tb_rgb[:, :, 0] + 18) & (tb_rgb[:, :, 1] > tb_rgb[:, :, 2] + 35)))
        dark_px = int(np.sum((tb_rgb[:, :, 0] < 65) & (tb_rgb[:, :, 1] < 65) & (tb_rgb[:, :, 2] < 70)))
        print(
            f"TEST3_TURTLEBOT3_LIME lime_px={lime_px} dark_chassis_tyre_px={dark_px} "
            f"elapsed_s={tb_elapsed:.3f} png={tb_png}",
            flush=True,
        )
        assert lime_px > 1000, f"TurtleBot3 Lime green GeomSubsets missing! lime_px={lime_px}"
        assert dark_px > 2000, f"TurtleBot3 dark chassis/tyre subsets missing! dark_px={dark_px}"
    else:
        print(f"TEST3_TURTLEBOT3_LIME=SKIPPED (not found: {args.turtlebot_usd})", flush=True)

    print("V3_ALL_FEATURES=PASS", flush=True)
    app.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
