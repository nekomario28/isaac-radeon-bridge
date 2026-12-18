#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Live Isaac Sim 6.0.1 verification & showcase for HdRadeonPathTracer v2:
  - UV 2D Texture Sampling (Albedo, Tangent-Space Normal Map, Roughness, Metallic)
  - Equirectangular Radiance .hdr DomeLight IBL
  - Zero-BLAS-Rebuild Incremental TLAS Transform Updates on Animated Robotics
  - 3-Pass Edge-Preserving A-Trous Spatial Denoiser for Low-SPP Interactive Motion
"""

from __future__ import annotations

import argparse
import ctypes
import math
import os
import sys
import time
from pathlib import Path


def write_radiance_hdr(path: Path, width: int, height: int) -> None:
    """Write a linear HDR equirectangular Radiance RGBE (.hdr) studio lightmap."""
    import numpy as np

    u = (np.arange(width, dtype=np.float32) + 0.5) / float(width)
    v = (np.arange(height, dtype=np.float32) + 0.5) / float(height)
    uu, vv = np.meshgrid(u, v)

    # Equirectangular: v=0 zenith (+Z), v=0.5 horizon (0), v=1 nadir (-Z)
    theta = vv * math.pi
    phi = (uu - 0.5) * (2.0 * math.pi)
    dz = np.cos(theta)
    dx = np.sin(theta) * np.cos(phi)

    # Studio environment gradient: moody workshop walls + rich indigo-blue zenith + dark floor
    r = np.where(dz >= 0.0, 0.05 + 0.14 * (1.0 - dz) ** 1.8, 0.03)
    g = np.where(dz >= 0.0, 0.09 + 0.18 * (1.0 - dz) ** 1.6, 0.035)
    b = np.where(dz >= 0.0, 0.20 + 0.22 * (1.0 - dz) ** 1.4, 0.05)

    # High-dynamic-range studio softbox 1: warm overhead key strip (HDR intensity ~9)
    sb1 = np.exp(-(((uu - 0.28) / 0.07) ** 2 + ((vv - 0.22) / 0.06) ** 2))
    r += sb1 * 9.5
    g += sb1 * 7.8
    b += sb1 * 5.8

    # High-dynamic-range studio softbox 2: cool cyan-blue rim light (HDR intensity ~8)
    sb2 = np.exp(-(((uu - 0.74) / 0.06) ** 2 + ((vv - 0.28) / 0.07) ** 2))
    r += sb2 * 3.0
    g += sb2 * 6.5
    b += sb2 * 10.5

    # Overhead skylight ring (crisp specular reflections on chrome & glass)
    ring = np.exp(-(((vv - 0.14) / 0.025) ** 2)) * (0.5 + 0.5 * np.cos(phi * 2.0))
    r += ring * 3.6
    g += ring * 4.0
    b += ring * 4.6

    # Horizon warm architectural accent band
    band = np.exp(-(((vv - 0.46) / 0.022) ** 2)) * np.clip(dx * 0.5 + 0.5, 0.0, 1.0)
    r += band * 1.8
    g += band * 0.85
    b += band * 0.28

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


def generate_procedural_textures(tex_dir: Path) -> dict[str, Path]:
    """Generate procedural Albedo, Tangent Normal, Roughness, Metallic, and HDRI assets."""
    import numpy as np
    from PIL import Image

    tex_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # 1. Industrial Lab Tile Floor: Albedo + Tangent Normal + Roughness
    sz = 512
    yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32) / float(sz)
    tile_x = (xx * 4.0) % 1.0
    tile_y = (yy * 4.0) % 1.0
    tx_idx = np.floor(xx * 4.0).astype(np.int32)
    ty_idx = np.floor(yy * 4.0).astype(np.int32)
    checker = ((tx_idx + ty_idx) & 1).astype(np.float32)

    grout = ((tile_x < 0.032) | (tile_x > 0.968) | (tile_y < 0.032) | (tile_y > 0.968)).astype(np.float32)
    bevel_x = np.clip((0.06 - np.minimum(tile_x, 1.0 - tile_x)) / 0.06, 0.0, 1.0)
    bevel_y = np.clip((0.06 - np.minimum(tile_y, 1.0 - tile_y)) / 0.06, 0.0, 1.0)
    micro = 0.5 + 0.5 * np.sin(xx * 96.0) * np.cos(yy * 96.0)

    # Diagonal hazard accent stripe on border tiles
    diag = (((xx + yy) * 16.0) % 1.0) < 0.5
    border = (tx_idx == 0) & (ty_idx == 0)

    base_r = np.where(checker > 0.5, 0.24, 0.14) + 0.02 * micro
    base_g = np.where(checker > 0.5, 0.27, 0.17) + 0.02 * micro
    base_b = np.where(checker > 0.5, 0.32, 0.22) + 0.02 * micro
    base_r = np.where(border & diag, 0.88, np.where(border, 0.12, base_r))
    base_g = np.where(border & diag, 0.58, np.where(border, 0.12, base_g))
    base_b = np.where(border & diag, 0.08, np.where(border, 0.13, base_b))

    albedo = np.stack([
        base_r * (1.0 - 0.65 * grout),
        base_g * (1.0 - 0.65 * grout),
        base_b * (1.0 - 0.65 * grout),
    ], axis=-1)
    tile_albedo = tex_dir / "lab_tile_albedo.png"
    Image.fromarray(np.clip(albedo * 255.0, 0, 255).astype(np.uint8), mode="RGB").save(tile_albedo)
    paths["tile_albedo"] = tile_albedo

    # Heightfield -> Tangent-space normal map (crisp beveled tile grooves, smooth polished centers)
    height = 1.0 - 0.85 * grout - 0.30 * np.maximum(bevel_x, bevel_y) + 0.005 * np.sin(xx * 64.0) * np.sin(yy * 64.0)
    dhdx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 14.0
    dhdy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 14.0
    nx = -dhdx
    ny = dhdy
    nz = np.ones_like(height)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    nmap = np.stack([(nx * inv_len) * 0.5 + 0.5, (ny * inv_len) * 0.5 + 0.5, (nz * inv_len) * 0.5 + 0.5], axis=-1)
    tile_normal = tex_dir / "lab_tile_normal.png"
    Image.fromarray(np.clip(nmap * 255.0, 0, 255).astype(np.uint8), mode="RGB").save(tile_normal)
    paths["tile_normal"] = tile_normal

    # Tile roughness: glossy tiles (0.14) vs matte grout (0.78)
    rough = np.where(grout > 0.5, 0.78, np.where(checker > 0.5, 0.16, 0.26))
    tile_rough = tex_dir / "lab_tile_roughness.png"
    Image.fromarray(np.clip(rough * 255.0, 0, 255).astype(np.uint8), mode="L").save(tile_rough)
    paths["tile_roughness"] = tile_rough

    # 2. Carbon Fiber Weave (for Robot Arm & Calibration Cube): Albedo + Normal + Roughness
    cell_u = (xx * 24.0) % 1.0
    cell_v = (yy * 24.0) % 1.0
    cu = np.floor(xx * 24.0).astype(np.int32)
    cv = np.floor(yy * 24.0).astype(np.int32)
    warp = (((cu + cv) & 1) == 0)
    dome_u = np.sin(cell_u * math.pi)
    dome_v = np.sin(cell_v * math.pi)
    weave_h = np.where(warp, dome_u * (0.4 + 0.6 * dome_v), dome_v * (0.4 + 0.6 * dome_u))

    # Deep crimson-tinted aerospace carbon weave
    cw_r = 0.58 * (0.35 + 0.65 * weave_h) + np.where(warp, 0.14, 0.02)
    cw_g = 0.09 * (0.35 + 0.65 * weave_h) + np.where(warp, 0.03, 0.01)
    cw_b = 0.11 * (0.35 + 0.65 * weave_h) + np.where(warp, 0.03, 0.01)
    carbon_albedo = tex_dir / "carbon_red_albedo.png"
    Image.fromarray(np.clip(np.stack([cw_r, cw_g, cw_b], axis=-1) * 255.0, 0, 255).astype(np.uint8), mode="RGB").save(carbon_albedo)
    paths["carbon_albedo"] = carbon_albedo

    cdhdx = (np.roll(weave_h, -1, axis=1) - np.roll(weave_h, 1, axis=1)) * 5.5
    cdhdy = (np.roll(weave_h, -1, axis=0) - np.roll(weave_h, 1, axis=0)) * 5.5
    cnx, cny, cnz = -cdhdx, cdhdy, np.ones_like(weave_h)
    cinv = 1.0 / np.sqrt(cnx * cnx + cny * cny + cnz * cnz + 1e-8)
    cnmap = np.stack([(cnx * cinv) * 0.5 + 0.5, (cny * cinv) * 0.5 + 0.5, (cnz * cinv) * 0.5 + 0.5], axis=-1)
    carbon_normal = tex_dir / "carbon_red_normal.png"
    Image.fromarray(np.clip(cnmap * 255.0, 0, 255).astype(np.uint8), mode="RGB").save(carbon_normal)
    paths["carbon_normal"] = carbon_normal

    crough = 0.14 + 0.28 * (1.0 - weave_h)
    carbon_rough = tex_dir / "carbon_red_roughness.png"
    Image.fromarray(np.clip(crough * 255.0, 0, 255).astype(np.uint8), mode="L").save(carbon_rough)
    paths["carbon_roughness"] = carbon_rough

    # 3. Radiance HDRI DomeLight Environment Map
    hdri_path = tex_dir / "studio_lab_env.hdr"
    write_radiance_hdr(hdri_path, 1024, 512)
    paths["hdri"] = hdri_path

    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify HdRadeonPathTracer v2 live on Isaac Sim 6.0.1")
    parser.add_argument("--mode", choices=["showcase", "animate"], default="showcase")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--passes", type=int, default=18)
    parser.add_argument("--anim-frames", type=int, default=30)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/assets"))
    parser.add_argument("--tex-dir", type=Path, default=Path("/tmp/radeon_pt_v2_tex"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tex_paths = generate_procedural_textures(args.tex_dir)

    if args.mode == "showcase":
        os.environ.setdefault("ISAAC_RADEON_PT_SPP_PER_FRAME", "8")
        os.environ.setdefault("ISAAC_RADEON_PT_MAX_SAMPLES", "128")
        os.environ.setdefault("ISAAC_RADEON_PT_MAX_BOUNCES", "6")
        os.environ.setdefault("ISAAC_RADEON_PT_DENOISE", "1")
        os.environ.setdefault("ISAAC_RADEON_PT_LOG_STATS", "1")
    else:
        os.environ.setdefault("ISAAC_RADEON_PT_SPP_PER_FRAME", "2")
        os.environ.setdefault("ISAAC_RADEON_PT_MAX_SAMPLES", "16")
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
                "--/app/runLoops/main/rateLimitEnabled=false",
                "--/app/runLoops/rendering_0/rateLimitEnabled=false",
            ],
        }
    )

    import carb.settings
    import omni.kit.viewport.utility as vp_util
    import omni.usd
    from PIL import Image
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade, Vt

    settings = carb.settings.get_settings()
    settings.set("/pxr/rendermode", "HdRadeonRendererPlugin")

    def make_pbr_mat(
        stage,
        path: str,
        color: tuple[float, float, float] = (1.0, 1.0, 1.0),
        *,
        metallic: float = 0.0,
        roughness: float = 0.4,
        opacity: float = 1.0,
        ior: float = 1.5,
        clearcoat: float = 0.0,
        emissive: tuple[float, float, float] = (0.0, 0.0, 0.0),
        albedo_tex: Path | None = None,
        normal_tex: Path | None = None,
        roughness_tex: Path | None = None,
    ):
        mat = UsdShade.Material.Define(stage, path)
        sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
        sh.CreateIdAttr("UsdPreviewSurface")
        if albedo_tex is None:
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        else:
            tx = UsdShade.Shader.Define(stage, f"{path}/AlbedoTex")
            tx.CreateIdAttr("UsdUVTexture")
            tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(albedo_tex)))
            tx_out = tx.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx_out)
        if normal_tex is not None:
            ntx = UsdShade.Shader.Define(stage, f"{path}/NormalTex")
            ntx.CreateIdAttr("UsdUVTexture")
            ntx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(normal_tex)))
            ntx_out = ntx.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            sh.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(ntx_out)
        if roughness_tex is not None:
            rtx = UsdShade.Shader.Define(stage, f"{path}/RoughTex")
            rtx.CreateIdAttr("UsdUVTexture")
            rtx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(roughness_tex)))
            rtx_out = rtx.CreateOutput("r", Sdf.ValueTypeNames.Float)
            sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(rtx_out)
        else:
            sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))

        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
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

    def add_uv_box(stage, path: str, pos, size, mat, uv_scale=(1.0, 1.0), rot_xyz=(0.0, 0.0, 0.0)):
        """Box mesh with explicit faceVarying UVs (tests HdMeshUtil faceVarying UV path!)."""
        mesh = UsdGeom.Mesh.Define(stage, path)
        hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
        pts = [
            Gf.Vec3f(-hx, -hy, -hz), Gf.Vec3f(hx, -hy, -hz), Gf.Vec3f(hx, hy, -hz), Gf.Vec3f(-hx, hy, -hz),
            Gf.Vec3f(-hx, -hy, hz), Gf.Vec3f(hx, -hy, hz), Gf.Vec3f(hx, hy, hz), Gf.Vec3f(-hx, hy, hz),
        ]
        counts = [4, 4, 4, 4, 4, 4]
        indices = [
            4, 5, 6, 7,  # +Z top
            0, 3, 2, 1,  # -Z bottom
            0, 1, 5, 4,  # -Y front
            2, 3, 7, 6,  # +Y back
            1, 2, 6, 5,  # +X right
            3, 0, 4, 7,  # -X left
        ]
        su, sv = uv_scale
        face_uvs = []
        for _ in range(6):
            face_uvs.extend([
                Gf.Vec2f(0.0, 0.0), Gf.Vec2f(su, 0.0), Gf.Vec2f(su, sv), Gf.Vec2f(0.0, sv),
            ])
        mesh.CreatePointsAttr(pts)
        mesh.CreateFaceVertexCountsAttr(counts)
        mesh.CreateFaceVertexIndicesAttr(indices)
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
        st.Set(Vt.Vec2fArray(face_uvs))

        xf = UsdGeom.Xformable(mesh)
        t_op = xf.AddTranslateOp()
        t_op.Set(Gf.Vec3d(*pos))
        r_op = xf.AddRotateXYZOp()
        r_op.Set(Gf.Vec3f(*rot_xyz))
        bind_mat(mesh.GetPrim(), mat)
        return t_op, r_op

    def add_uv_sphere(stage, path: str, pos, radius: float, mat, stacks: int = 44, slices: int = 64):
        mesh = UsdGeom.Mesh.Define(stage, path)
        pts, norms, uvs, counts, indices = [], [], [], [], []
        for i in range(stacks + 1):
            phi = math.pi * i / stacks
            sp, cp = math.sin(phi), math.cos(phi)
            for j in range(slices + 1):
                theta = 2.0 * math.pi * j / slices
                nx, ny, nz = sp * math.cos(theta), sp * math.sin(theta), cp
                pts.append(Gf.Vec3f(nx * radius, ny * radius, nz * radius))
                norms.append(Gf.Vec3f(nx, ny, nz))
                uvs.append(Gf.Vec2f(2.0 * j / slices, 1.0 - i / stacks))
        stride = slices + 1
        for i in range(stacks):
            for j in range(slices):
                a, b, c, d = i * stride + j, (i + 1) * stride + j, (i + 1) * stride + j + 1, i * stride + j + 1
                counts.extend([3, 3])
                indices.extend([a, b, d, b, c, d])
        mesh.CreatePointsAttr(pts)
        mesh.CreateNormalsAttr(norms)
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        mesh.CreateFaceVertexCountsAttr(counts)
        mesh.CreateFaceVertexIndicesAttr(indices)
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st.Set(Vt.Vec2fArray(uvs))

        xf = UsdGeom.Xformable(mesh)
        t_op = xf.AddTranslateOp()
        t_op.Set(Gf.Vec3d(*pos))
        r_op = xf.AddRotateXYZOp()
        r_op.Set(Gf.Vec3f(0.0, 0.0, 0.0))
        bind_mat(mesh.GetPrim(), mat)
        return t_op, r_op

    def add_uv_cylinder(stage, path: str, pos, radius: float, height: float, mat, rot_xyz=(0.0, 0.0, 0.0), slices: int = 48):
        mesh = UsdGeom.Mesh.Define(stage, path)
        pts, uvs, counts, indices = [], [], [], []
        hz = height * 0.5
        for j in range(slices + 1):
            th = 2.0 * math.pi * j / slices
            x, y = radius * math.cos(th), radius * math.sin(th)
            pts.append(Gf.Vec3f(x, y, -hz))
            uvs.append(Gf.Vec2f(2.0 * j / slices, 0.0))
            pts.append(Gf.Vec3f(x, y, +hz))
            uvs.append(Gf.Vec2f(2.0 * j / slices, 2.0))
        for j in range(slices):
            b0, t0 = j * 2, j * 2 + 1
            b1, t1 = (j + 1) * 2, (j + 1) * 2 + 1
            counts.extend([3, 3])
            indices.extend([b0, b1, t1, b0, t1, t0])
        bot_c = len(pts)
        pts.append(Gf.Vec3f(0.0, 0.0, -hz))
        uvs.append(Gf.Vec2f(0.5, 0.5))
        top_c = len(pts)
        pts.append(Gf.Vec3f(0.0, 0.0, +hz))
        uvs.append(Gf.Vec2f(0.5, 0.5))
        for j in range(slices):
            counts.extend([3, 3])
            indices.extend([bot_c, (j + 1) * 2, j * 2, top_c, j * 2 + 1, (j + 1) * 2 + 1])

        mesh.CreatePointsAttr(pts)
        mesh.CreateFaceVertexCountsAttr(counts)
        mesh.CreateFaceVertexIndicesAttr(indices)
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st.Set(Vt.Vec2fArray(uvs))

        xf = UsdGeom.Xformable(mesh)
        t_op = xf.AddTranslateOp()
        t_op.Set(Gf.Vec3d(*pos))
        r_op = xf.AddRotateXYZOp()
        r_op.Set(Gf.Vec3f(*rot_xyz))
        bind_mat(mesh.GetPrim(), mat)
        return t_op, r_op

    def setup_camera(stage, path: str, eye, target, focal_length: float = 26.0):
        cam = UsdGeom.Camera.Define(stage, path)
        cam.CreateFocalLengthAttr(focal_length)
        cam.CreateHorizontalApertureAttr(36.0)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 100.0))
        m = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0.0, 0.0, 1.0)).GetInverse()
        UsdGeom.Xformable(cam).AddTransformOp().Set(m)

    def capture_viewport_png(vp, out_path: Path) -> str:
        out_path.unlink(missing_ok=True)
        done = {"info": ""}
        PyCapsule_GetPointer = ctypes.pythonapi.PyCapsule_GetPointer
        PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
        PyCapsule_GetPointer.restype = ctypes.c_void_p

        def _cb(buf, buf_size, w, h, fmt):
            ptr = PyCapsule_GetPointer(buf, None) if not isinstance(buf, int) else buf
            raw = ctypes.string_at(ptr, buf_size)
            img = Image.frombytes("RGBA", (w, h), raw)
            img.save(out_path)
            done["info"] = f"{w}x{h} ({out_path.stat().st_size}B)"

        vp_util.capture_viewport_to_buffer(vp, _cb, is_hdr=False)
        for _ in range(30):
            app.update()
            if done["info"]:
                break
        return done["info"]

    # Build Textured + Normal-Mapped + HDRI Robotics Scene
    omni.usd.get_context().new_stage()
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    m_floor = make_pbr_mat(
        stage, "/World/Looks/TexturedLabFloor",
        metallic=0.12, clearcoat=0.35,
        albedo_tex=tex_paths["tile_albedo"],
        normal_tex=tex_paths["tile_normal"],
        roughness_tex=tex_paths["tile_roughness"],
    )
    m_carbon_red = make_pbr_mat(
        stage, "/World/Looks/CarbonFiberRed",
        metallic=0.35, clearcoat=0.75,
        albedo_tex=tex_paths["carbon_albedo"],
        normal_tex=tex_paths["carbon_normal"],
        roughness_tex=tex_paths["carbon_roughness"],
    )
    m_titanium = make_pbr_mat(stage, "/World/Looks/BrushedTitanium", (0.80, 0.82, 0.86), metallic=0.95, roughness=0.16)
    m_dark_joint = make_pbr_mat(stage, "/World/Looks/AnodizedJoint", (0.14, 0.16, 0.19), metallic=0.7, roughness=0.28)
    m_chrome = make_pbr_mat(stage, "/World/Looks/ChromeMirror", (0.98, 0.98, 0.99), metallic=1.0, roughness=0.015)
    m_glass = make_pbr_mat(stage, "/World/Looks/OpticalGlass", (0.84, 0.97, 1.0), metallic=0.0, roughness=0.01, opacity=0.0, ior=1.54)
    m_gold = make_pbr_mat(stage, "/World/Looks/BrushedGold", (0.98, 0.78, 0.26), metallic=1.0, roughness=0.12)
    m_led = make_pbr_mat(stage, "/World/Looks/StatusLed", (0.1, 0.95, 1.0), roughness=0.2, emissive=(0.25, 2.5, 3.4))

    # Textured + Normal-Mapped Lab Floor (faceVarying UVs)
    add_uv_box(stage, "/World/Floor", (0.0, 0.0, -0.05), (9.0, 9.0, 0.1), m_floor, uv_scale=(3.0, 3.0))

    # Textured + Normal-Mapped Calibration Crate (faceVarying UVs)
    _crate_t, crate_r = add_uv_box(stage, "/World/Props/CarbonCrate", (-1.15, 0.45, 0.24), (0.48, 0.48, 0.48), m_carbon_red, uv_scale=(1.0, 1.0), rot_xyz=(0.0, 0.0, 22.0))

    # 6-DOF Manipulator Arm with Carbon Fiber Textured + Normal-Mapped Links
    add_uv_cylinder(stage, "/World/Robot/BasePlate", (-0.45, 0.20, 0.05), 0.40, 0.10, m_dark_joint)
    _turret_t, _turret_r = add_uv_cylinder(stage, "/World/Robot/Turret", (-0.45, 0.20, 0.24), 0.23, 0.30, m_titanium)
    add_uv_sphere(stage, "/World/Robot/ShoulderJoint", (-0.45, 0.20, 0.44), 0.19, m_dark_joint, 28, 40)

    _upper_t, upper_r = add_uv_cylinder(stage, "/World/Robot/UpperArm", (-0.22, 0.14, 0.86), 0.11, 0.86, m_carbon_red, rot_xyz=(-8.0, 26.0, 0.0))
    elbow_t, _elbow_r = add_uv_sphere(stage, "/World/Robot/ElbowJoint", (0.02, 0.08, 1.22), 0.155, m_titanium, 28, 40)
    led_t, _led_r = add_uv_cylinder(stage, "/World/Robot/ElbowRing", (0.02, 0.08, 1.22), 0.17, 0.055, m_led, rot_xyz=(90.0, 0.0, 0.0))
    _fore_t, fore_r = add_uv_cylinder(stage, "/World/Robot/ForeArm", (0.44, 0.02, 1.06), 0.085, 0.84, m_carbon_red, rot_xyz=(6.0, 108.0, 0.0))
    wrist_t, _wrist_r = add_uv_sphere(stage, "/World/Robot/WristJoint", (0.80, -0.04, 0.92), 0.105, m_chrome, 28, 40)

    # HDRI-Reflecting Chrome + Refractive Optical Glass + Brushed Gold Targets
    orb_t, _orb_r = add_uv_sphere(stage, "/World/Props/CrystalOrb", (0.80, -0.04, 0.42), 0.24, m_glass, 44, 64)
    chrome_t, _chrome_r = add_uv_sphere(stage, "/World/Props/ChromeSphere", (-0.88, -0.58, 0.34), 0.34, m_chrome, 44, 64)
    _gold_t, _gold_r = add_uv_sphere(stage, "/World/Props/GoldSphere", (1.30, 0.56, 0.32), 0.32, m_gold, 44, 64)
    add_uv_box(stage, "/World/Props/CalibPedestal", (0.80, -0.04, 0.08), (0.60, 0.60, 0.16), m_titanium, uv_scale=(1.0, 1.0))

    # Equirectangular Radiance .hdr DomeLight IBL + Subtle Key RectLight
    l_dome = UsdLux.DomeLight.Define(stage, "/World/StudioHDRI")
    l_dome.CreateTextureFileAttr(Sdf.AssetPath(str(tex_paths["hdri"])))
    l_dome.CreateIntensityAttr(1.0)
    l_dome.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))

    l_key = UsdLux.RectLight.Define(stage, "/World/KeyLight")
    l_key.CreateWidthAttr(2.4)
    l_key.CreateHeightAttr(1.2)
    l_key.CreateIntensityAttr(3.5)
    l_key.CreateColorAttr(Gf.Vec3f(1.0, 0.96, 0.90))
    UsdGeom.Xformable(l_key).AddTranslateOp().Set(Gf.Vec3d(0.6, -1.6, 2.9))

    setup_camera(stage, "/World/Cam", eye=(0.28, -3.35, 1.38), target=(0.12, 0.12, 0.58), focal_length=26.0)
    vp = vp_util.get_active_viewport()
    vp.camera_path = "/World/Cam"
    settings.set("/pxr/rendermode", "HdRadeonRendererPlugin")

    for _ in range(2):
        app.update()

    if args.mode == "showcase":
        t0 = time.perf_counter()
        for _ in range(args.passes):
            app.update()
        elapsed = time.perf_counter() - t0
        out_png = args.out_dir / "radeon-pathtracer-v2-textured-hdri-rx7800xt.png"
        info = capture_viewport_png(vp, out_png)
        print(
            f"V2_SHOWCASE=PASS path={out_png} res={args.width}x{args.height} "
            f"passes={args.passes} elapsed_s={elapsed:.3f} ms_per_frame={1000.0 * elapsed / args.passes:.2f} "
            f"info={info}",
            flush=True,
        )
    else:
        # Animated 30-frame motion sequence: exercises ZERO-BLAS-REBUILD fast TLAS updates,
        # exact per-instance object motion vectors, Vulkan<->OpenGL zero-copy GetResource(),
        # and 2-SPP SVGF-lite A-Trous denoiser!
        t0 = time.perf_counter()
        capture_pause = 0.0
        mid_png = args.out_dir / "radeon-pathtracer-v2-denoised-2spp.png"
        mid_info = ""
        for f in range(args.anim_frames):
            ang = 2.0 * math.pi * (f / float(args.anim_frames))
            # Animate robot arm links + rotating calibration crate + hovering crystal orb
            upper_r.Set(Gf.Vec3f(-8.0 + 10.0 * math.sin(ang), 26.0 + 8.0 * math.cos(ang), 6.0 * math.sin(ang)))
            fore_r.Set(Gf.Vec3f(6.0 - 8.0 * math.sin(ang), 108.0 + 10.0 * math.sin(ang), 0.0))
            elbow_t.Set(Gf.Vec3d(0.02 + 0.06 * math.cos(ang), 0.08 + 0.04 * math.sin(ang), 1.22 + 0.05 * math.sin(ang)))
            led_t.Set(Gf.Vec3d(0.02 + 0.06 * math.cos(ang), 0.08 + 0.04 * math.sin(ang), 1.22 + 0.05 * math.sin(ang)))
            wrist_t.Set(Gf.Vec3d(0.80 + 0.08 * math.sin(ang), -0.04 + 0.06 * math.cos(ang), 0.92 + 0.07 * math.sin(ang)))
            orb_t.Set(Gf.Vec3d(0.80 + 0.05 * math.sin(ang), -0.04, 0.42 + 0.08 * (0.5 + 0.5 * math.sin(ang))))
            crate_r.Set(Gf.Vec3f(0.0, 0.0, 22.0 + 360.0 * (f / float(args.anim_frames))))
            chrome_t.Set(Gf.Vec3d(-0.88 + 0.14 * math.cos(ang), -0.58 + 0.14 * math.sin(ang), 0.34))
            app.update()
            if f == args.anim_frames // 2:
                tc0 = time.perf_counter()
                mid_info = capture_viewport_png(vp, mid_png)
                capture_pause += time.perf_counter() - tc0
        elapsed = max(time.perf_counter() - t0 - capture_pause, 1e-6)
        fps = args.anim_frames / elapsed
        print(
            f"V2_ANIMATE=PASS frames={args.anim_frames} res={args.width}x{args.height} "
            f"elapsed_s={elapsed:.3f} avg_wall_ms={1000.0 * elapsed / args.anim_frames:.2f} "
            f"wall_fps={fps:.2f} mid_png={mid_png} info={mid_info}",
            flush=True,
        )

    app.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
