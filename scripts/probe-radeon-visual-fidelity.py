#!/usr/bin/env python3
"""Comprehensive RX 7800 XT Hydra Storm Visual Fidelity Gate (PBR, Textures, Normal Maps, Dynamic Shadows).

Renders a rich multi-material 3D scene on AMD Radeon via Isaac Sim 6.0.1's HdStormRendererPlugin
+ compat/pxr-storm-shadow-shim.cpp, verifying four distinct visual fidelity properties in one session:
  1. pbr_color_separation   — vivid distinct RGB hues (crimson cube, gold metallic sphere, cobalt cylinder,
                              emerald cone) + file-backed UV checkerboard floor texture
  2. native_dynamic_shadows — in-session UsdLux.ShadowAPI toggle (inputs:shadow:enable False -> True)
                              produces localized, predominantly darkening cast shadows across the floor
  3. dynamic_shadow_motion  — rotating the DistantLight azimuth moves the cast shadow centroid across the floor
                              (proving real renderer-generated shadow maps, not static baked geometry)
  4. tangent_normal_map     — switching the back wall's file-backed normal map from flat (0,0,1) to a
                              geometric tangent-space relief pattern produces a strong localized shading delta
"""

from __future__ import annotations

import asyncio
import binascii
import json
import math
import os
from pathlib import Path
import struct
import sys
import time
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import carb
import omni.kit.app
import omni.usd
from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport, next_viewport_frame_async
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

from experiments.sensory_lite.png_lite import _CHANNELS, _unfilter, inspect_png


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    return (
        struct.pack(">I", len(payload))
        + kind
        + payload
        + struct.pack(">I", binascii.crc32(kind + payload) & 0xFFFFFFFF)
    )


def write_rgb_png(path: Path, width: int, height: int, pixel_fn) -> None:
    rows = bytearray()
    for y in range(height):
        rows.append(0)
        for x in range(width):
            rows.extend(pixel_fn(x, y))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    data = b"\x89PNG\r\n\x1a\n"
    data += _png_chunk(b"IHDR", ihdr)
    data += _png_chunk(b"IDAT", zlib.compress(bytes(rows), 9))
    data += _png_chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def encode_normal(x: float, y: float, z: float) -> tuple[int, int, int]:
    length = math.sqrt(x * x + y * y + z * z)
    nx, ny, nz = x / length, y / length, z / length
    return (
        max(0, min(255, int(round((nx * 0.5 + 0.5) * 255.0)))),
        max(0, min(255, int(round((ny * 0.5 + 0.5) * 255.0)))),
        max(0, min(255, int(round((nz * 0.5 + 0.5) * 255.0)))),
    )


def generate_textures(tex_dir: Path) -> dict[str, Path]:
    checker_path = tex_dir / "floor_checker.png"
    flat_nrm_path = tex_dir / "wall_normal_flat.png"
    relief_nrm_path = tex_dir / "wall_normal_relief.png"
    dome_path = tex_dir / "studio_dome.png"

    # Subtle warm/cool architectural tile checkerboard (light tones so shadows pop clearly)
    def checker(x: int, y: int) -> tuple[int, int, int]:
        tx = (x * 8) // 256
        ty = (y * 8) // 256
        if (tx + ty) % 2 == 0:
            return (226, 224, 218)
        return (190, 196, 206)

    write_rgb_png(checker_path, 256, 256, checker)

    # Smooth equirectangular studio sky-to-ground IBL map for realistic DomeLight reflections & soft ambient fill
    def studio_dome(x: int, y: int) -> tuple[int, int, int]:
        v = y / 127.0  # 0 = zenith, 0.5 = horizon, 1.0 = nadir
        u = x / 255.0
        if v < 0.5:
            t = v / 0.5
            r = int(115 + 110 * t)
            g = int(155 + 80 * t)
            b = int(225 + 25 * t)
            # Soft warm studio key softbox highlight in upper hemisphere for rich metallic reflections
            du = min(abs(u - 0.35), 1.0 - abs(u - 0.35))
            dv = abs(v - 0.22)
            glow = math.exp(-(du * du / 0.018 + dv * dv / 0.012))
            r = min(255, int(r + 120 * glow))
            g = min(255, int(g + 105 * glow))
            b = min(255, int(b + 80 * glow))
            return (r, g, b)
        t = (v - 0.5) / 0.5
        return (int(150 - 70 * t), int(146 - 68 * t), int(142 - 64 * t))

    write_rgb_png(dome_path, 256, 128, studio_dome)

    flat_rgb = encode_normal(0.0, 0.0, 1.0)
    write_rgb_png(flat_nrm_path, 128, 128, lambda _x, _y: flat_rgb)

    # Chamfered geometric relief tiles for unmistakable tangent-space normal-map response
    dirs = (
        encode_normal(0.72, 0.10, 0.68),
        encode_normal(-0.72, 0.10, 0.68),
        encode_normal(0.10, 0.72, 0.68),
        encode_normal(0.10, -0.72, 0.68),
    )

    def relief(x: int, y: int) -> tuple[int, int, int]:
        bx = min(7, (x * 8) // 128)
        by = min(7, (y * 8) // 128)
        return dirs[(bx + by) % 4]

    write_rgb_png(relief_nrm_path, 128, 128, relief)
    return {
        "checker": checker_path,
        "dome": dome_path,
        "normal_flat": flat_nrm_path,
        "normal_relief": relief_nrm_path,
    }


def decode_png_rgb(path: Path) -> tuple[int, int, int, bytes]:
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    pos = 8
    ihdr = None
    idat: list[bytes] = []
    while pos + 12 <= len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        kind = data[pos + 4 : pos + 8]
        payload = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if kind == b"IHDR":
            ihdr = payload
        elif kind == b"IDAT":
            idat.append(payload)
        elif kind == b"IEND":
            break
    if ihdr is None or not idat:
        raise ValueError("incomplete PNG")
    width, height, bit_depth, color_type, compression, filtering, interlace = struct.unpack(">IIBBBBB", ihdr)
    channels = _CHANNELS[color_type]
    pixels = _unfilter(zlib.decompress(b"".join(idat)), width, height, channels)
    return width, height, color_type, pixels


def _rgb(pixels: bytes, color_type: int, index: int) -> tuple[int, int, int]:
    ch = _CHANNELS[color_type]
    off = index * ch
    if color_type in (0, 4):
        v = pixels[off]
        return v, v, v
    return pixels[off], pixels[off + 1], pixels[off + 2]


def analyze_shadow_diff(off_path: Path, on_path: Path, threshold: int = 12) -> dict[str, object]:
    w, h, c0, p0 = decode_png_rgb(off_path)
    w1, h1, c1, p1 = decode_png_rgb(on_path)
    if (w, h) != (w1, h1):
        raise ValueError("dimensions differ")
    changed = darkened = brightened = 0
    total_dark = 0
    max_dark = 0
    sum_x = sum_y = 0
    min_x, min_y, max_x, max_y = w, h, -1, -1
    for idx in range(w * h):
        r0, g0, b0 = _rgb(p0, c0, idx)
        r1, g1, b1 = _rgb(p1, c1, idx)
        if max(abs(r0 - r1), abs(g0 - g1), abs(b0 - b1)) >= threshold:
            changed += 1
        l0 = (54 * r0 + 183 * g0 + 19 * b0) // 256
        l1 = (54 * r1 + 183 * g1 + 19 * b1) // 256
        dl = l0 - l1
        if dl >= threshold:
            darkened += 1
            total_dark += dl
            if dl > max_dark:
                max_dark = dl
            x = idx % w
            y = idx // w
            sum_x += x
            sum_y += y
            min_x = min(min_x, x)
            min_y = min(min_y, y)
            max_x = max(max_x, x)
            max_y = max(max_y, y)
        elif dl <= -threshold:
            brightened += 1
    return {
        "changed_pixels": changed,
        "darkened_pixels": darkened,
        "brightened_pixels": brightened,
        "mean_darkening": (total_dark / darkened) if darkened else 0.0,
        "max_darkening": max_dark,
        "darkened_fraction": (darkened / changed) if changed else 0.0,
        "centroid_xy": [sum_x / darkened, sum_y / darkened] if darkened else None,
        "bbox": [min_x, min_y, max_x, max_y] if darkened else None,
    }


def analyze_color_and_normal(path_flat: Path, path_relief: Path) -> dict[str, object]:
    w, h, c0, p0 = decode_png_rgb(path_flat)
    w1, h1, c1, p1 = decode_png_rgb(path_relief)
    if (w, h) != (w1, h1):
        raise ValueError("dimensions differ")
    nrm_changed = 0
    nrm_total = 0
    nrm_max = 0
    red_px = green_px = blue_px = gold_px = 0
    for idx in range(w * h):
        r0, g0, b0 = _rgb(p0, c0, idx)
        r1, g1, b1 = _rgb(p1, c1, idx)
        d = max(abs(r0 - r1), abs(g0 - g1), abs(b0 - b1))
        if d >= 10:
            nrm_changed += 1
            nrm_total += d
            if d > nrm_max:
                nrm_max = d
        # Count distinct saturated PBR color classes in the final showcase frame
        if r1 >= 110 and r1 > g1 + 45 and r1 > b1 + 45:
            red_px += 1
        elif g1 >= 90 and g1 > r1 + 30 and g1 > b1 + 25:
            green_px += 1
        elif b1 >= 100 and b1 > r1 + 45 and b1 > g1 + 20:
            blue_px += 1
        elif r1 >= 130 and g1 >= 100 and b1 <= 95 and (r1 - b1) >= 55:
            gold_px += 1
    return {
        "normal_map_changed_pixels": nrm_changed,
        "normal_map_mean_delta": (nrm_total / nrm_changed) if nrm_changed else 0.0,
        "normal_map_max_delta": nrm_max,
        "pbr_red_pixels": red_px,
        "pbr_gold_pixels": gold_px,
        "pbr_blue_pixels": blue_px,
        "pbr_green_pixels": green_px,
    }


def bind_pbr(
    stage,
    prim,
    mat_path: str,
    color: Gf.Vec3f,
    roughness: float,
    metallic: float = 0.0,
    diffuse_tex: Path | None = None,
    normal_tex: Path | None = None,
):
    mat = UsdShade.Material.Define(stage, mat_path)
    surf = UsdShade.Shader.Define(stage, mat_path + "/PreviewSurface")
    surf.CreateIdAttr("UsdPreviewSurface")
    surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    surf.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    st_reader = None
    if diffuse_tex is not None or normal_tex is not None:
        st_reader = UsdShade.Shader.Define(stage, mat_path + "/STReader")
        st_reader.CreateIdAttr("UsdPrimvarReader_float2")
        st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        st_reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

    if diffuse_tex is not None:
        tex = UsdShade.Shader.Define(stage, mat_path + "/DiffuseTex")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(diffuse_tex))
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_reader.ConnectableAPI(), "result")
        tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    else:
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color)

    normal_file_input = None
    if normal_tex is not None:
        ntex = UsdShade.Shader.Define(stage, mat_path + "/NormalTex")
        ntex.CreateIdAttr("UsdUVTexture")
        normal_file_input = ntex.CreateInput("file", Sdf.ValueTypeNames.Asset)
        normal_file_input.Set(str(normal_tex))
        ntex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
        ntex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        ntex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        ntex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2.0, 2.0, 2.0, 1.0))
        ntex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1.0, -1.0, -1.0, 0.0))
        ntex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_reader.ConnectableAPI(), "result")
        ntex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        surf.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(ntex.ConnectableAPI(), "rgb")

    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)
    return normal_file_input


async def capture(viewport, path: Path, frames: int = 16) -> dict[str, object]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    await asyncio.wait_for(next_viewport_frame_async(viewport, n_frames=frames), timeout=35.0)
    result = capture_viewport_to_file(viewport, file_path=str(path), is_hdr=False)
    await asyncio.wait_for(result.wait_for_result(completion_frames=24), timeout=40.0)
    info = inspect_png(path)
    return {"path": str(path), "bytes": info["bytes"], "width": info["width"], "height": info["height"]}


async def main() -> None:
    app = omni.kit.app.get_app()
    for _ in range(180):
        if app.is_app_ready():
            break
        await app.next_update_async()

    settings = carb.settings.get_settings()
    settings.set("/rtx/useViewLightingMode", False)
    settings.set("/persistent/app/hydra/delegates/common/omniGlobalLightAdjustment", 1.0)

    out_dir = Path(os.environ.get("ISAAC_RADEON_VISUAL_DIR", "/tmp/radeon-visual-fidelity"))
    textures = generate_textures(out_dir / "textures")

    ctx = omni.usd.get_context()
    created, err = await ctx.new_stage_async()
    if not created:
        raise RuntimeError(f"new_stage_async failed: {err}")
    stage = ctx.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.Xform.Define(stage, "/World")

    # 1. UV-textured architectural checkerboard floor
    floor = UsdGeom.Mesh.Define(stage, "/World/Floor")
    floor.CreatePointsAttr([Gf.Vec3f(-7, 0, 7), Gf.Vec3f(7, 0, 7), Gf.Vec3f(7, 0, -7), Gf.Vec3f(-7, 0, -7)])
    floor.CreateFaceVertexCountsAttr([4])
    floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    floor.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    pv_floor = UsdGeom.PrimvarsAPI(floor).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv_floor.Set([Gf.Vec2f(0, 0), Gf.Vec2f(2, 0), Gf.Vec2f(2, 2), Gf.Vec2f(0, 2)])
    bind_pbr(stage, floor.GetPrim(), "/World/Mat/Floor", Gf.Vec3f(0.85, 0.85, 0.85), roughness=0.82, diffuse_tex=textures["checker"])

    # 2. Back wall with swappable tangent-space normal map
    wall = UsdGeom.Mesh.Define(stage, "/World/NormalWall")
    wall.CreatePointsAttr([Gf.Vec3f(-6.5, 0.0, -3.4), Gf.Vec3f(6.5, 0.0, -3.4), Gf.Vec3f(6.5, 4.4, -3.4), Gf.Vec3f(-6.5, 4.4, -3.4)])
    wall.CreateFaceVertexCountsAttr([4])
    wall.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    wall.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    pv_wall = UsdGeom.PrimvarsAPI(wall).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv_wall.Set([Gf.Vec2f(0, 0), Gf.Vec2f(3, 0), Gf.Vec2f(3, 1.5), Gf.Vec2f(0, 1.5)])
    normal_input = bind_pbr(
        stage,
        wall.GetPrim(),
        "/World/Mat/Wall",
        Gf.Vec3f(0.68, 0.72, 0.78),
        roughness=0.45,
        normal_tex=textures["normal_flat"],
    )

    # 3. Distinct PBR heroes casting shadows onto the floor & back wall
    cube = UsdGeom.Cube.Define(stage, "/World/CrimsonCube")
    cube.CreateSizeAttr(1.35)
    cube.AddTranslateOp().Set(Gf.Vec3d(-2.1, 0.675, 0.3))
    cube.AddRotateYOp().Set(22.0)
    bind_pbr(stage, cube.GetPrim(), "/World/Mat/Crimson", Gf.Vec3f(0.86, 0.14, 0.12), roughness=0.55, metallic=0.05)

    sphere = UsdGeom.Sphere.Define(stage, "/World/GoldSphere")
    sphere.CreateRadiusAttr(0.75)
    sphere.AddTranslateOp().Set(Gf.Vec3d(-0.15, 0.75, 0.65))
    bind_pbr(stage, sphere.GetPrim(), "/World/Mat/Gold", Gf.Vec3f(0.96, 0.74, 0.16), roughness=0.26, metallic=0.42)

    cyl = UsdGeom.Cylinder.Define(stage, "/World/CobaltCylinder")
    cyl.CreateRadiusAttr(0.52)
    cyl.CreateHeightAttr(1.85)
    cyl.CreateAxisAttr(UsdGeom.Tokens.y)
    cyl.AddTranslateOp().Set(Gf.Vec3d(1.75, 0.925, 0.15))
    bind_pbr(stage, cyl.GetPrim(), "/World/Mat/Cobalt", Gf.Vec3f(0.12, 0.36, 0.90), roughness=0.28, metallic=0.25)

    cone = UsdGeom.Cone.Define(stage, "/World/EmeraldCone")
    cone.CreateRadiusAttr(0.60)
    cone.CreateHeightAttr(1.45)
    cone.CreateAxisAttr(UsdGeom.Tokens.y)
    cone.AddTranslateOp().Set(Gf.Vec3d(0.85, 0.725, -1.25))
    bind_pbr(stage, cone.GetPrim(), "/World/Mat/Emerald", Gf.Vec3f(0.14, 0.74, 0.32), roughness=0.38, metallic=0.10)

    # 4. Physically balanced lighting: file-backed Studio Sky DomeLight IBL + warm shadow-casting DistantLight
    dome = UsdLux.DomeLight.Define(stage, "/World/SkyDome")
    dome.CreateIntensityAttr(1.1)
    dome.CreateTextureFileAttr(str(textures["dome"]))
    dome.CreateTextureFormatAttr(UsdLux.Tokens.latlong)

    sun = UsdLux.DistantLight.Define(stage, "/World/SunLight")
    sun.CreateIntensityAttr(36.0)
    sun.CreateNormalizeAttr(True)
    sun.CreateColorAttr(Gf.Vec3f(1.0, 0.96, 0.88))
    sun.CreateAngleAttr(1.2)
    sun_rot = sun.AddRotateXYZOp()
    sun_rot.Set(Gf.Vec3f(-42.0, 38.0, 0.0))
    sh_api = UsdLux.ShadowAPI.Apply(sun.GetPrim())
    sh_enable = sh_api.CreateShadowEnableAttr(False)

    # 5. Camera framing all PBR props, textured floor, normal-mapped wall, and cast shadows
    cam = UsdGeom.Camera.Define(stage, "/World/Camera")
    cam.CreateFocalLengthAttr(34.0)
    cam.CreateHorizontalApertureAttr(36.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.1, 1000.0))
    cam_xf = UsdGeom.Xformable(cam)
    cam_xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 3.6, 8.2))
    cam_xf.AddRotateXYZOp().Set(Gf.Vec3f(-21.0, 0.0, 0.0))

    vp = None
    for _ in range(180):
        vp = get_active_viewport()
        if vp is not None:
            break
        await app.next_update_async()
    if vp is None:
        raise RuntimeError("no active viewport")
    vp.camera_path = "/World/Camera"

    # Capture A: shadows OFF, flat normal map
    p_shadow_off = out_dir / "01_shadows_off_flat_normal.png"
    c_off = await capture(vp, p_shadow_off)

    # Capture B: shadows ON (azimuth +38 deg), flat normal map
    sh_enable.Set(True)
    p_shadow_on = out_dir / "02_shadows_on_flat_normal.png"
    c_on = await capture(vp, p_shadow_on)

    # Capture C: shadows ON (azimuth +38 deg), RELIEF tangent-space normal map
    normal_input.Set(str(textures["normal_relief"]))
    p_relief = out_dir / "03_shadows_on_relief_normal_showcase.png"
    c_relief = await capture(vp, p_relief)

    # Capture D: shadows ON with rotated sun (azimuth -38 deg -> shadows sweep across floor!)
    sun_rot.Set(Gf.Vec3f(-42.0, -38.0, 0.0))
    p_rotated = out_dir / "04_shadows_on_sun_rotated.png"
    c_rot = await capture(vp, p_rotated)

    # Capture E: shadows OFF with rotated sun (paired control for rotated shadow centroid)
    sh_enable.Set(False)
    p_rot_off = out_dir / "05_shadows_off_sun_rotated.png"
    await capture(vp, p_rot_off)

    shadow_a = analyze_shadow_diff(p_shadow_off, p_shadow_on)
    shadow_b = analyze_shadow_diff(p_rot_off, p_rotated)
    color_nrm = analyze_color_and_normal(p_shadow_on, p_relief)

    dx_centroid = 0.0
    if shadow_a["centroid_xy"] and shadow_b["centroid_xy"]:
        dx_centroid = abs(shadow_b["centroid_xy"][0] - shadow_a["centroid_xy"][0])

    shadow_ok = (
        shadow_a["darkened_pixels"] >= 2000
        and shadow_a["max_darkening"] >= 35
        and shadow_a["darkened_fraction"] >= 0.85
        and shadow_a["brightened_pixels"] <= 50
    )
    motion_ok = (shadow_b["darkened_pixels"] >= 2000) and (dx_centroid >= 60.0)
    normal_ok = (color_nrm["normal_map_changed_pixels"] >= 5000) and (color_nrm["normal_map_max_delta"] >= 20)
    pbr_ok = (
        color_nrm["pbr_red_pixels"] >= 500
        and color_nrm["pbr_gold_pixels"] >= 500
        and color_nrm["pbr_blue_pixels"] >= 500
        and color_nrm["pbr_green_pixels"] >= 500
    )

    report = {
        "renderer_enabled": settings.get("/renderer/enabled"),
        "pxr_rendermode": settings.get("/pxr/rendermode"),
        "captures": {
            "shadows_off": c_off,
            "shadows_on": c_on,
            "showcase_relief_normal": c_relief,
            "sun_rotated_shadows_on": c_rot,
        },
        "shadow_toggle_metrics": shadow_a,
        "shadow_rotated_metrics": shadow_b,
        "shadow_centroid_shift_px": dx_centroid,
        "color_and_normal_metrics": color_nrm,
        "checks": {
            "native_dynamic_shadows": shadow_ok,
            "dynamic_shadow_motion": motion_ok,
            "tangent_normal_map": normal_ok,
            "pbr_color_separation": pbr_ok,
        },
        "all_pass": bool(shadow_ok and motion_ok and normal_ok and pbr_ok),
    }
    print("RADEON_VISUAL_FIDELITY=" + json.dumps(report, sort_keys=True), flush=True)
    app.post_uncancellable_quit(0 if report["all_pass"] else 3)


if __name__ == "__main__":
    asyncio.ensure_future(main())
