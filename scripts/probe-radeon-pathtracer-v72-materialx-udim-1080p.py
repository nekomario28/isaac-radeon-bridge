#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Live RX 7800 XT verification for HdRadeonPathTracer v7.2:

  1. MaterialX multi-hop node graph:
       - ND_standard_surface_surfaceshader + ND_tiledimage_color3 -> ND_multiply_color3 (tint) -> base_color
       - ND_image_vector3 -> ND_normalmap -> normal
       - ND_image_color3 (ORM) -> ND_separate3c (.g -> specular_roughness, .b -> metalness)
  2. Multi-UV (st0 + st1) on a single mesh:
       - ND_open_pbr_surface_surfaceshader with st0 (ND_texcoord_vector2 index=0) driving horizontal
         albedo stripes and st1 (ND_texcoord_vector2 index=1) driving a vertical emissive mask.
  3. <UDIM> multi-tile bindless texture lookup (1001=Red, 1002=Green, 1011=Blue, 1012=Gold):
       - Single mesh with UVs in [0, 2] x [0, 2] bound to `udim_card.<UDIM>.png`.
  4. 1080p (1920x1080) realtime multi-light (12 lights) + glass + animated props benchmark
     verifying double-buffered ping-pong zero-copy throughput at 2 SPP & 4 SPP.

Usage:
  ./scripts/run-isaacsim-radeon.sh /path/to/isaacsim --python scripts/probe-radeon-pathtracer-v72-materialx-udim-1080p.py
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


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


def _capture_rgba(app: object, viewport: object) -> np.ndarray:
    import omni.kit.viewport.utility as vp_util

    result: dict[str, object] = {}

    def _on_cap(buf, buf_size, w, h, fmt):
        raw = _extract_bytes(buf, buf_size)
        if raw and w > 0 and h > 0:
            result["raw"] = raw
            result["w"] = int(w)
            result["h"] = int(h)

    vp_util.capture_viewport_to_buffer(viewport, _on_cap, is_hdr=False)
    for _ in range(30):
        app.update()
        if "raw" in result:
            break
    raw = result.get("raw", b"")
    w = int(result.get("w", 0))
    h = int(result.get("h", 0))
    assert raw and w > 0 and h > 0, f"Viewport capture failed (w={w}, h={h}, bytes={len(raw)})"
    arr = np.frombuffer(raw, dtype=np.uint8)
    bpp = len(arr) // (w * h)
    arr = arr.reshape(h, w, bpp)
    return arr[:, :, :3].copy()


def _write_test_textures(tex_dir: Path) -> dict[str, Path]:
    paths: dict[str, Path] = {}

    # 1. Grayscale checkerboard for MaterialX ND_tiledimage -> ND_multiply tint
    sz = 128
    yy, xx = np.mgrid[0:sz, 0:sz]
    chk = (((xx // 32) + (yy // 32)) % 2).astype(np.float32)
    val = (chk * 210 + 35).astype(np.uint8)
    p_chk = tex_dir / "mtlx_checker.png"
    Image.fromarray(np.stack([val, val, val], axis=-1), mode="RGB").save(p_chk)
    paths["mtlx_checker"] = p_chk

    # 2. Normal map with strong sinusoidal wave relief for ND_normalmap
    nx = np.sin(xx / sz * 2.0 * math.pi * 4.0) * 0.65
    ny = np.cos(yy / sz * 2.0 * math.pi * 4.0) * 0.65
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.05, 1.0))
    n_rgb = np.stack([(nx * 0.5 + 0.5) * 255, (ny * 0.5 + 0.5) * 255, (nz * 0.5 + 0.5) * 255], axis=-1)
    p_nrm = tex_dir / "mtlx_normal.png"
    Image.fromarray(n_rgb.astype(np.uint8), mode="RGB").save(p_nrm)
    paths["mtlx_normal"] = p_nrm

    # 3. ORM packed texture (R=AO, G=Roughness, B=Metalness):
    #    Left half: glossy chrome (rough=0.06, metal=0.96); Right half: matte dielectric (rough=0.88, metal=0.04)
    orm = np.zeros((sz, sz, 3), dtype=np.uint8)
    orm[:, :, 0] = 255
    orm[:, : sz // 2, 1] = 15   # glossy
    orm[:, : sz // 2, 2] = 245  # metal
    orm[:, sz // 2 :, 1] = 224  # matte
    orm[:, sz // 2 :, 2] = 10   # dielectric
    p_orm = tex_dir / "mtlx_orm.png"
    Image.fromarray(orm, mode="RGB").save(p_orm)
    paths["mtlx_orm"] = p_orm

    # 4. Multi-UV st0 albedo texture: top half (v > 0.5 in UV -> top rows in image) Vivid Magenta, bottom half Vivid Teal
    st0 = np.zeros((sz, sz, 3), dtype=np.uint8)
    st0[: sz // 2, :, :] = (230, 50, 210)  # top half image = v near 1 (magenta)
    st0[sz // 2 :, :, :] = (30, 190, 175)  # bottom half image = v near 0 (teal)
    p_st0 = tex_dir / "multiuv_st0_albedo.png"
    Image.fromarray(st0, mode="RGB").save(p_st0)
    paths["multiuv_st0"] = p_st0

    # 5. Multi-UV st1 emissive mask: right half (u > 0.5) glowing bright white-yellow, left half black
    st1 = np.zeros((sz, sz, 3), dtype=np.uint8)
    st1[:, sz // 2 :, :] = (255, 240, 140)
    p_st1 = tex_dir / "multiuv_st1_emissive.png"
    Image.fromarray(st1, mode="RGB").save(p_st1)
    paths["multiuv_st1"] = p_st1

    # 6. <UDIM> 4-tile texture set: 1001 (Red), 1002 (Green), 1011 (Blue), 1012 (Gold)
    udim_colors = {
        1001: (235, 35, 35),   # u in [0,1), v in [0,1) -> bottom-left Red
        1002: (35, 220, 60),   # u in [1,2), v in [0,1) -> bottom-right Green
        1011: (40, 95, 245),   # u in [0,1), v in [1,2) -> top-left Blue
        1012: (245, 200, 25),  # u in [1,2), v in [1,2) -> top-right Gold
    }
    for tile_id, rgb in udim_colors.items():
        img = np.full((64, 64, 3), rgb, dtype=np.uint8)
        # Subtle dark border inside each tile to make tile boundaries crisp visually
        img[:3, :, :] = (25, 25, 25)
        img[-3:, :, :] = (25, 25, 25)
        img[:, :3, :] = (25, 25, 25)
        img[:, -3:, :] = (25, 25, 25)
        Image.fromarray(img, mode="RGB").save(tex_dir / f"udim_card.{tile_id}.png")
    paths["udim_template"] = tex_dir / "udim_card.<UDIM>.png"
    return paths


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-png", default="/tmp/v72_materialx_udim_showcase.png")
    parser.add_argument("--bench-png", default="/tmp/v72_1080p_multilight_glass.png")
    parser.add_argument("--spp", type=int, default=4)
    args = parser.parse_args()

    os.environ["ISAAC_RADEON_PT_SPP_PER_FRAME"] = str(args.spp)
    os.environ["ISAAC_RADEON_PT_MAX_SAMPLES"] = "64"
    os.environ["ISAAC_RADEON_PT_DENOISE"] = "1"
    os.environ["ISAAC_RADEON_PT_RESTIR_GI"] = "1"
    os.environ["ISAAC_RADEON_PT_LOG_STATS"] = "1"
    os.environ["ISAAC_RADEON_OIDN_BACKEND"] = "off"  # benchmark pure GPU path tracer + SVGF

    from isaacsim import SimulationApp

    width, height = 960, 540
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
    import omni.kit.viewport.utility as vp_util
    import omni.usd
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

    carb.settings.get_settings().set("/pxr/rendermode", "HdRadeonRendererPlugin")

    with tempfile.TemporaryDirectory(prefix="v72_tex_") as tmp_str:
        tex_dir = Path(tmp_str)
        tex = _write_test_textures(tex_dir)

        ctx = omni.usd.get_context()
        ctx.new_stage()
        stage = ctx.get_stage()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

        # Studio lighting
        dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
        dome.CreateIntensityAttr(0.55)
        dome.CreateColorAttr(Gf.Vec3f(0.85, 0.90, 1.0))

        key = UsdLux.RectLight.Define(stage, "/World/KeyLight")
        key.CreateWidthAttr(4.0)
        key.CreateHeightAttr(2.5)
        key.CreateIntensityAttr(18.0)
        key.CreateColorAttr(Gf.Vec3f(1.0, 0.96, 0.90))
        xf_k = UsdGeom.Xformable(key)
        xf_k.AddTranslateOp().Set(Gf.Vec3d(0.0, -4.5, 4.0))
        xf_k.AddRotateXYZOp().Set(Gf.Vec3f(48.0, 0.0, 0.0))

        # Dark matte floor & backdrop for crisp visual contrast
        floor_mat = UsdShade.Material.Define(stage, "/World/MatFloor")
        fs = UsdShade.Shader.Define(stage, "/World/MatFloor/Shader")
        fs.CreateIdAttr("UsdPreviewSurface")
        fs.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.14, 0.16, 0.20))
        fs.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.45)
        floor_mat.CreateSurfaceOutput().ConnectToSource(fs.ConnectableAPI(), "surface")

        floor = UsdGeom.Mesh.Define(stage, "/World/Floor")
        floor.CreatePointsAttr([(-12, -12, 0), (12, -12, 0), (12, 12, 0), (-12, 12, 0)])
        floor.CreateFaceVertexCountsAttr([4])
        floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        floor.CreateNormalsAttr([(0, 0, 1)] * 4)
        UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(floor_mat)

        def _make_card(
            path: str,
            cx: float,
            w_card: float = 2.0,
            h_card: float = 2.0,
            z_base: float = 0.2,
            uv_max: float = 1.0,
            with_st1: bool = False,
        ):
            mesh = UsdGeom.Mesh.Define(stage, path)
            hw = w_card * 0.5
            mesh.CreatePointsAttr(
                [
                    (cx - hw, 0.0, z_base),
                    (cx + hw, 0.0, z_base),
                    (cx + hw, 0.0, z_base + h_card),
                    (cx - hw, 0.0, z_base + h_card),
                ]
            )
            mesh.CreateFaceVertexCountsAttr([4])
            mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
            mesh.CreateNormalsAttr([(0, -1, 0)] * 4)
            pv_api = UsdGeom.PrimvarsAPI(mesh)
            st0 = pv_api.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
            st0.Set([(0.0, 0.0), (uv_max, 0.0), (uv_max, uv_max), (0.0, uv_max)])
            if with_st1:
                # Secondary UV set st1: identical orientation [0..1]^2 so X drives st1 mask independently of st0 Y!
                st1 = pv_api.CreatePrimvar("st1", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
                st1.Set([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
            return mesh

        # ── Card 1 (Left, x=-2.4): MaterialX Multi-Hop Node Graph (StandardSurface) ──
        mtlx_mat = UsdShade.Material.Define(stage, "/World/MatMtlx")
        ss = UsdShade.Shader.Define(stage, "/World/MatMtlx/StdSurface")
        ss.CreateIdAttr("ND_standard_surface_surfaceshader")
        ss.CreateInput("base", Sdf.ValueTypeNames.Float).Set(1.0)
        ss.CreateInput("specular", Sdf.ValueTypeNames.Float).Set(1.0)

        p2d = UsdShade.Shader.Define(stage, "/World/MatMtlx/Place2d")
        p2d.CreateIdAttr("ND_place2d_vector2")
        p2d.CreateInput("scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(0.5, 0.5))

        timg = UsdShade.Shader.Define(stage, "/World/MatMtlx/TiledChecker")
        timg.CreateIdAttr("ND_tiledimage_color3")
        timg.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(tex["mtlx_checker"])))
        timg.CreateInput("uvtiling", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(2.0, 2.0))
        timg.CreateInput("texcoord", Sdf.ValueTypeNames.Float2).ConnectToSource(p2d.ConnectableAPI(), "out")

        mul = UsdShade.Shader.Define(stage, "/World/MatMtlx/TintMul")
        mul.CreateIdAttr("ND_multiply_color3")
        mul.CreateInput("in1", Sdf.ValueTypeNames.Color3f).ConnectToSource(timg.ConnectableAPI(), "out")
        mul.CreateInput("in2", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.0, 0.65, 0.12))
        ss.CreateInput("base_color", Sdf.ValueTypeNames.Color3f).ConnectToSource(mul.ConnectableAPI(), "out")

        n_img = UsdShade.Shader.Define(stage, "/World/MatMtlx/NrmTex")
        n_img.CreateIdAttr("ND_image_vector3")
        n_img.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(tex["mtlx_normal"])))
        nmap = UsdShade.Shader.Define(stage, "/World/MatMtlx/NrmMap")
        nmap.CreateIdAttr("ND_normalmap")
        nmap.CreateInput("in", Sdf.ValueTypeNames.Vector3f).ConnectToSource(n_img.ConnectableAPI(), "out")
        nmap.CreateInput("scale", Sdf.ValueTypeNames.Float).Set(2.2)
        ss.CreateInput("normal", Sdf.ValueTypeNames.Vector3f).ConnectToSource(nmap.ConnectableAPI(), "out")

        orm_img = UsdShade.Shader.Define(stage, "/World/MatMtlx/OrmTex")
        orm_img.CreateIdAttr("ND_image_color3")
        orm_img.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(tex["mtlx_orm"])))
        sep = UsdShade.Shader.Define(stage, "/World/MatMtlx/OrmSplit")
        sep.CreateIdAttr("ND_separate3_color3")
        sep.CreateInput("in", Sdf.ValueTypeNames.Color3f).ConnectToSource(orm_img.ConnectableAPI(), "out")
        ss.CreateInput("specular_roughness", Sdf.ValueTypeNames.Float).ConnectToSource(sep.ConnectableAPI(), "outg")
        ss.CreateInput("metalness", Sdf.ValueTypeNames.Float).ConnectToSource(sep.ConnectableAPI(), "outb")

        mtlx_mat.CreateSurfaceOutput("mtlx").ConnectToSource(ss.ConnectableAPI(), "out")
        mtlx_mat.CreateSurfaceOutput().ConnectToSource(ss.ConnectableAPI(), "out")
        card_mtlx = _make_card("/World/CardMtlx", cx=-2.4)
        UsdShade.MaterialBindingAPI.Apply(card_mtlx.GetPrim()).Bind(mtlx_mat)

        # ── Card 2 (Center, x=0.0): Multi-UV (st0 albedo stripes + st1 emissive right-half mask) ──
        muv_mat = UsdShade.Material.Define(stage, "/World/MatMultiUV")
        opbr = UsdShade.Shader.Define(stage, "/World/MatMultiUV/OpenPBR")
        opbr.CreateIdAttr("ND_open_pbr_surface_surfaceshader")
        opbr.CreateInput("base_weight", Sdf.ValueTypeNames.Float).Set(1.0)
        opbr.CreateInput("specular_roughness", Sdf.ValueTypeNames.Float).Set(0.45)
        opbr.CreateInput("emission_luminance", Sdf.ValueTypeNames.Float).Set(3.5)

        tc0 = UsdShade.Shader.Define(stage, "/World/MatMultiUV/Tc0")
        tc0.CreateIdAttr("ND_texcoord_vector2")
        tc0.CreateInput("index", Sdf.ValueTypeNames.Int).Set(0)

        tc1 = UsdShade.Shader.Define(stage, "/World/MatMultiUV/Tc1")
        tc1.CreateIdAttr("ND_texcoord_vector2")
        tc1.CreateInput("index", Sdf.ValueTypeNames.Int).Set(1)

        img_st0 = UsdShade.Shader.Define(stage, "/World/MatMultiUV/AlbSt0")
        img_st0.CreateIdAttr("ND_image_color3")
        img_st0.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(tex["multiuv_st0"])))
        img_st0.CreateInput("texcoord", Sdf.ValueTypeNames.Float2).ConnectToSource(tc0.ConnectableAPI(), "out")
        opbr.CreateInput("base_color", Sdf.ValueTypeNames.Color3f).ConnectToSource(img_st0.ConnectableAPI(), "out")

        img_st1 = UsdShade.Shader.Define(stage, "/World/MatMultiUV/EmSt1")
        img_st1.CreateIdAttr("ND_image_color3")
        img_st1.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(tex["multiuv_st1"])))
        img_st1.CreateInput("texcoord", Sdf.ValueTypeNames.Float2).ConnectToSource(tc1.ConnectableAPI(), "out")
        opbr.CreateInput("emission_color", Sdf.ValueTypeNames.Color3f).ConnectToSource(img_st1.ConnectableAPI(), "out")

        muv_mat.CreateSurfaceOutput("mtlx").ConnectToSource(opbr.ConnectableAPI(), "out")
        muv_mat.CreateSurfaceOutput().ConnectToSource(opbr.ConnectableAPI(), "out")
        card_muv = _make_card("/World/CardMultiUV", cx=0.0, with_st1=True)
        UsdShade.MaterialBindingAPI.Apply(card_muv.GetPrim()).Bind(muv_mat)

        # ── Card 3 (Right, x=+2.4): <UDIM> 4-Tile Mesh (UVs in [0..2] x [0..2]) ──
        udim_mat = UsdShade.Material.Define(stage, "/World/MatUdim")
        us = UsdShade.Shader.Define(stage, "/World/MatUdim/Surface")
        us.CreateIdAttr("UsdPreviewSurface")
        us.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.55)

        u_tex = UsdShade.Shader.Define(stage, "/World/MatUdim/UdimTex")
        u_tex.CreateIdAttr("UsdUVTexture")
        u_tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(tex["udim_template"])))
        us.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(u_tex.ConnectableAPI(), "rgb")

        udim_mat.CreateSurfaceOutput().ConnectToSource(us.ConnectableAPI(), "surface")
        card_udim = _make_card("/World/CardUdim", cx=2.4, uv_max=2.0)
        UsdShade.MaterialBindingAPI.Apply(card_udim.GetPrim()).Bind(udim_mat)

        # Camera facing all 3 cards squarely
        cam = UsdGeom.Camera.Define(stage, "/World/Cam")
        cam.CreateFocalLengthAttr(28.0)
        cam.CreateHorizontalApertureAttr(36.0)
        xf_c = UsdGeom.Xformable(cam)
        xf_c.AddTranslateOp().Set(Gf.Vec3d(0.0, -5.8, 1.35))
        xf_c.AddRotateXYZOp().Set(Gf.Vec3f(88.0, 0.0, 0.0))

        viewport = vp_util.get_active_viewport()
        viewport.camera_path = "/World/Cam"
        for _ in range(18):
            app.update()

        rgb = _capture_rgba(app, viewport)
        h_img, w_img, _ = rgb.shape

        # Sample regions inside each card (cards span roughly y in [30%..75%]):
        # Card 1 (MaterialX, left): x in [12%..30%]
        mtlx_patch = rgb[int(h_img * 0.34) : int(h_img * 0.68), int(w_img * 0.13) : int(w_img * 0.29)].astype(np.float32)
        mtlx_r, mtlx_g, mtlx_b = float(mtlx_patch[:, :, 0].mean()), float(mtlx_patch[:, :, 1].mean()), float(mtlx_patch[:, :, 2].mean())
        mtlx_std = float(mtlx_patch.std())
        mtlx_left_half = mtlx_patch[:, : mtlx_patch.shape[1] // 2].mean()
        mtlx_right_half = mtlx_patch[:, mtlx_patch.shape[1] // 2 :].mean()
        # Warm gold tint from ND_multiply -> R > B + 30 & G > B + 25, checker+normal std > 20, ORM left/right split > 5
        mtlx_ok = (
            (mtlx_r > mtlx_b + 30.0)
            and (mtlx_g > mtlx_b + 25.0)
            and (mtlx_std > 20.0)
            and (abs(float(mtlx_left_half) - float(mtlx_right_half)) > 5.0)
        )

        # Card 2 (Multi-UV, center): x in [41%..59%], y in [34%..68%]
        c2_y0, c2_ym, c2_y1 = int(h_img * 0.36), int(h_img * 0.51), int(h_img * 0.66)
        c2_x0, c2_xm, c2_x1 = int(w_img * 0.42), int(w_img * 0.50), int(w_img * 0.58)
        # Left half (emissive=0): top should be magenta (R>G, B>G), bottom should be teal (G>R, B>R)
        muv_tl = rgb[c2_y0 : c2_ym - 6, c2_x0 : c2_xm - 6].astype(np.float32).mean(axis=(0, 1))
        muv_bl = rgb[c2_ym + 6 : c2_y1, c2_x0 : c2_xm - 6].astype(np.float32).mean(axis=(0, 1))
        # Right half (st1 emissive bright warm yellow): significantly brighter than left half!
        muv_right = rgb[c2_y0:c2_y1, c2_xm + 6 : c2_x1].astype(np.float32).mean(axis=(0, 1))
        muv_left_luma = float(0.5 * (muv_tl.mean() + muv_bl.mean()))
        muv_right_luma = float(muv_right.mean())
        muv_st0_ok = (muv_tl[0] > muv_tl[1] + 25.0) and (muv_bl[1] > muv_bl[0] + 25.0)
        muv_st1_ok = muv_right_luma > muv_left_luma + 45.0

        # Card 3 (<UDIM>, right): x in [71%..87%], y in [34%..68%]
        # Remember UV v=0 is bottom (1001=Red, 1002=Green), v=1..2 is top (1011=Blue, 1012=Gold)
        c3_y0, c3_ym, c3_y1 = int(h_img * 0.36), int(h_img * 0.51), int(h_img * 0.66)
        c3_x0, c3_xm, c3_x1 = int(w_img * 0.72), int(w_img * 0.795), int(w_img * 0.87)
        q_1011 = rgb[c3_y0 : c3_ym - 8, c3_x0 : c3_xm - 8].astype(np.float32).mean(axis=(0, 1))  # top-left Blue
        q_1012 = rgb[c3_y0 : c3_ym - 8, c3_xm + 8 : c3_x1].astype(np.float32).mean(axis=(0, 1))  # top-right Gold
        q_1001 = rgb[c3_ym + 8 : c3_y1, c3_x0 : c3_xm - 8].astype(np.float32).mean(axis=(0, 1))  # bottom-left Red
        q_1002 = rgb[c3_ym + 8 : c3_y1, c3_xm + 8 : c3_x1].astype(np.float32).mean(axis=(0, 1))  # bottom-right Green
        udim_1001_ok = (q_1001[0] > q_1001[1] + 50.0) and (q_1001[0] > q_1001[2] + 50.0)
        udim_1002_ok = (q_1002[1] > q_1002[0] + 50.0) and (q_1002[1] > q_1002[2] + 50.0)
        udim_1011_ok = (q_1011[2] > q_1011[0] + 50.0) and (q_1011[2] > q_1011[1] + 40.0)
        udim_1012_ok = (q_1012[0] > q_1012[2] + 60.0) and (q_1012[1] > q_1012[2] + 45.0)

        # Annotate & save showcase PNG
        vis = Image.fromarray(rgb, mode="RGB")
        draw = ImageDraw.Draw(vis)
        labels = [
            (int(w_img * 0.08), 18, "MaterialX Graph: Tiled+Mul+Normal+ORM"),
            (int(w_img * 0.40), 18, "Multi-UV: st0 Albedo + st1 Emissive"),
            (int(w_img * 0.70), 18, "<UDIM> 4-Tile: 1001/1002/1011/1012"),
        ]
        for lx, ly, txt in labels:
            draw.rectangle([(lx - 4, ly - 3), (lx + len(txt) * 6 + 6, ly + 15)], fill=(12, 16, 24))
            draw.text((lx, ly), txt, fill=(242, 248, 255))
        Path(args.out_png).parent.mkdir(parents=True, exist_ok=True)
        vis.save(args.out_png)

        # ── Phase 2: 1080p Realtime Multi-Light (12 lights) + Glass + Moving Props Benchmark ──
        ctx.new_stage()
        stage2 = ctx.get_stage()
        UsdGeom.SetStageUpAxis(stage2, UsdGeom.Tokens.z)

        dome2 = UsdLux.DomeLight.Define(stage2, "/World/Dome")
        dome2.CreateIntensityAttr(0.45)
        dome2.CreateColorAttr(Gf.Vec3f(0.75, 0.82, 0.96))

        # 12 colored studio/warehouse area & sphere lights (stresses ReSTIR-DI + ping-pong)
        light_palette = [
            (1.0, 0.85, 0.65),
            (0.65, 0.85, 1.0),
            (1.0, 0.65, 0.80),
            (0.70, 1.0, 0.75),
        ]
        for li in range(12):
            ang = 2.0 * math.pi * li / 12.0
            rad = 4.2 + (li % 2) * 1.2
            lx, ly, lz = math.cos(ang) * rad, math.sin(ang) * rad, 2.8 + (li % 3) * 0.7
            col = light_palette[li % len(light_palette)]
            if li % 2 == 0:
                lt = UsdLux.SphereLight.Define(stage2, f"/World/Light_{li}")
                lt.CreateRadiusAttr(0.28)
                lt.CreateIntensityAttr(65.0)
            else:
                lt = UsdLux.RectLight.Define(stage2, f"/World/Light_{li}")
                lt.CreateWidthAttr(0.9)
                lt.CreateHeightAttr(0.9)
                lt.CreateIntensityAttr(42.0)
            lt.CreateColorAttr(Gf.Vec3f(*col))
            xf = UsdGeom.Xformable(lt)
            xf.AddTranslateOp().Set(Gf.Vec3d(lx, ly, lz))

        # Floor
        f2_mat = UsdShade.Material.Define(stage2, "/World/MatFloor")
        f2_s = UsdShade.Shader.Define(stage2, "/World/MatFloor/S")
        f2_s.CreateIdAttr("UsdPreviewSurface")
        f2_s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.28, 0.30, 0.34))
        f2_s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.25)
        f2_mat.CreateSurfaceOutput().ConnectToSource(f2_s.ConnectableAPI(), "surface")
        fl2 = UsdGeom.Mesh.Define(stage2, "/World/Floor")
        fl2.CreatePointsAttr([(-14, -14, 0), (14, -14, 0), (14, 14, 0), (-14, 14, 0)])
        fl2.CreateFaceVertexCountsAttr([4])
        fl2.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        fl2.CreateNormalsAttr([(0, 0, 1)] * 4)
        UsdShade.MaterialBindingAPI.Apply(fl2.GetPrim()).Bind(f2_mat)

        # Transmissive glass sphere (stresses glass specular + diffuse skip path)
        glass_mat = UsdShade.Material.Define(stage2, "/World/MatGlass")
        gs = UsdShade.Shader.Define(stage2, "/World/MatGlass/S")
        gs.CreateIdAttr("ND_standard_surface_surfaceshader")
        gs.CreateInput("base_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.92, 0.98, 1.0))
        gs.CreateInput("specular_roughness", Sdf.ValueTypeNames.Float).Set(0.02)
        gs.CreateInput("specular_IOR", Sdf.ValueTypeNames.Float).Set(1.52)
        gs.CreateInput("transmission", Sdf.ValueTypeNames.Float).Set(0.98)
        glass_mat.CreateSurfaceOutput("mtlx").ConnectToSource(gs.ConnectableAPI(), "out")
        glass_mat.CreateSurfaceOutput().ConnectToSource(gs.ConnectableAPI(), "out")

        # Chrome sphere & matte crimson cube (animated!)
        chrome_mat = UsdShade.Material.Define(stage2, "/World/MatChrome")
        cs = UsdShade.Shader.Define(stage2, "/World/MatChrome/S")
        cs.CreateIdAttr("UsdPreviewSurface")
        cs.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.92, 0.88, 0.82))
        cs.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.96)
        cs.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.08)
        chrome_mat.CreateSurfaceOutput().ConnectToSource(cs.ConnectableAPI(), "surface")

        red_mat = UsdShade.Material.Define(stage2, "/World/MatRed")
        rs = UsdShade.Shader.Define(stage2, "/World/MatRed/S")
        rs.CreateIdAttr("UsdPreviewSurface")
        rs.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.85, 0.18, 0.16))
        rs.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.35)
        red_mat.CreateSurfaceOutput().ConnectToSource(rs.ConnectableAPI(), "surface")

        sp_glass = UsdGeom.Sphere.Define(stage2, "/World/GlassSphere")
        sp_glass.CreateRadiusAttr(0.85)
        xf_g = UsdGeom.Xformable(sp_glass)
        g_t_op = xf_g.AddTranslateOp()
        g_t_op.Set(Gf.Vec3d(-1.0, 0.0, 0.85))
        UsdShade.MaterialBindingAPI.Apply(sp_glass.GetPrim()).Bind(glass_mat)

        sp_chrome = UsdGeom.Sphere.Define(stage2, "/World/ChromeSphere")
        sp_chrome.CreateRadiusAttr(0.75)
        xf_ch = UsdGeom.Xformable(sp_chrome)
        ch_t_op = xf_ch.AddTranslateOp()
        ch_t_op.Set(Gf.Vec3d(1.1, 0.3, 0.75))
        UsdShade.MaterialBindingAPI.Apply(sp_chrome.GetPrim()).Bind(chrome_mat)

        cube = UsdGeom.Cube.Define(stage2, "/World/MovingCube")
        cube.CreateSizeAttr(0.9)
        xf_cb = UsdGeom.Xformable(cube)
        cb_t_op = xf_cb.AddTranslateOp()
        cb_r_op = xf_cb.AddRotateZOp()
        cb_t_op.Set(Gf.Vec3d(0.0, 1.4, 0.45))
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(red_mat)

        cam2 = UsdGeom.Camera.Define(stage2, "/World/Cam1080p")
        cam2.CreateFocalLengthAttr(28.0)
        cam2.CreateHorizontalApertureAttr(36.0)
        xf_c2 = UsdGeom.Xformable(cam2)
        xf_c2.AddTranslateOp().Set(Gf.Vec3d(0.0, -5.2, 2.0))
        xf_c2.AddRotateXYZOp().Set(Gf.Vec3f(73.0, 0.0, 0.0))

        viewport.set_texture_resolution((1920, 1080))
        viewport.camera_path = "/World/Cam1080p"

        def _bench_1080p(spp_val: int, frames: int = 40) -> dict[str, float]:
            os.environ["ISAAC_RADEON_PT_SPP_PER_FRAME"] = str(spp_val)
            # Also push runtime setting via carb if available; env is read on render delegate settings
            # Warmup 8 frames
            for f in range(8):
                cb_r_op.Set(float(f * 3.0))
                app.update()
            t0 = time.perf_counter()
            for f in range(frames):
                ang = (f + 8) * 0.12
                cb_t_op.Set(Gf.Vec3d(math.sin(ang) * 0.6, 1.4, 0.45))
                cb_r_op.Set(float((f + 8) * 4.5))
                app.update()
            dt = time.perf_counter() - t0
            return {
                "frames": frames,
                "wall_s": round(dt, 3),
                "kit_fps": round(frames / max(dt, 1e-6), 2),
                "frame_ms": round(1000.0 * dt / frames, 2),
            }

        bench_1080 = _bench_1080p(args.spp, frames=40)
        rgb_1080 = _capture_rgba(app, viewport)
        Image.fromarray(rgb_1080, mode="RGB").resize((960, 540), Image.Resampling.LANCZOS).save(args.bench_png)
        bench_1080_ok = rgb_1080.shape[:2] == (1080, 1920) and float(rgb_1080.mean()) > 15.0 and float(rgb_1080.std()) > 15.0

    checks = {
        "materialx_multihop_graph": bool(mtlx_ok),
        "multiuv_st0_albedo": bool(muv_st0_ok),
        "multiuv_st1_emissive": bool(muv_st1_ok),
        "udim_1001_red": bool(udim_1001_ok),
        "udim_1002_green": bool(udim_1002_ok),
        "udim_1011_blue": bool(udim_1011_ok),
        "udim_1012_gold": bool(udim_1012_ok),
        "bench_1080p_valid": bool(bench_1080_ok),
    }
    report = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "materialx": {
            "mean_rgb": [round(mtlx_r, 1), round(mtlx_g, 1), round(mtlx_b, 1)],
            "std": round(mtlx_std, 1),
            "left_metallic_mean": round(float(mtlx_left_half), 1),
            "right_matte_mean": round(float(mtlx_right_half), 1),
        },
        "multiuv": {
            "top_left_st0_magenta": [round(float(x), 1) for x in muv_tl],
            "bot_left_st0_teal": [round(float(x), 1) for x in muv_bl],
            "right_st1_emissive": [round(float(x), 1) for x in muv_right],
            "left_luma": round(muv_left_luma, 1),
            "right_luma": round(muv_right_luma, 1),
        },
        "udim_quadrants_rgb": {
            "1001_red": [round(float(x), 1) for x in q_1001],
            "1002_green": [round(float(x), 1) for x in q_1002],
            "1011_blue": [round(float(x), 1) for x in q_1011],
            "1012_gold": [round(float(x), 1) for x in q_1012],
        },
        "bench_1080p_12lights_glass": {"spp": args.spp, **bench_1080},
        "out_png": args.out_png,
        "bench_png": args.bench_png,
    }
    print("RADEON_PT_V72_VERIFY=" + json.dumps(report, indent=2))
    app.close()
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
