#!/usr/bin/env python3
"""Live RX 7800 XT oracle for upgraded Hydra Storm shadows:
1. Off-center scene BBox auto-fit (entire scene shifted to (18, -12, 0), far outside [-8, 8]).
2. Simultaneous multi-light shadows: directional DistantLight + positional SphereLight.
3. Soft PCF filtering + depth-scaled bias.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import struct
import zlib

import omni.kit.app
import omni.kit.viewport.utility as vp_util
import omni.usd
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade


def read_png_rgb(path: Path) -> tuple[int, int, bytes]:
    raw = path.read_bytes()
    pos = 8
    w = h = color_type = 0
    idat = bytearray()
    while pos < len(raw):
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        ctype = raw[pos + 4 : pos + 8]
        chunk = raw[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            w, h, _bd, color_type = struct.unpack(">IIBB", chunk[:10])
        elif ctype == b"IDAT":
            idat.extend(chunk)
        elif ctype == b"IEND":
            break
    bpp = 4 if color_type == 6 else 3
    decomp = zlib.decompress(bytes(idat))
    stride = w * bpp
    out = bytearray(w * h * 3)
    prev = bytearray(stride)
    for y in range(h):
        ftype = decomp[y * (stride + 1)]
        row = bytearray(decomp[y * (stride + 1) + 1 : (y + 1) * (stride + 1)])
        for i in range(stride):
            a = row[i - bpp] if i >= bpp else 0
            b = prev[i]
            c = prev[i - bpp] if i >= bpp else 0
            if ftype == 1:
                row[i] = (row[i] + a) & 0xFF
            elif ftype == 2:
                row[i] = (row[i] + b) & 0xFF
            elif ftype == 3:
                row[i] = (row[i] + ((a + b) >> 1)) & 0xFF
            elif ftype == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                row[i] = (row[i] + pr) & 0xFF
        prev = row
        for x in range(w):
            out[(y * w + x) * 3 : (y * w + x) * 3 + 3] = row[x * bpp : x * bpp + 3]
    return w, h, bytes(out)


def diff_shadow(off_path: Path, on_path: Path, threshold: int = 12) -> dict[str, object]:
    w, h, a = read_png_rgb(off_path)
    w2, h2, b = read_png_rgb(on_path)
    assert (w, h) == (w2, h2)
    darkened = 0
    brightened = 0
    max_dark = 0
    sum_x = 0.0
    sum_y = 0.0
    for y in range(h):
        base = y * w * 3
        for x in range(w):
            i = base + x * 3
            la = (a[i] * 77 + a[i + 1] * 150 + a[i + 2] * 29) >> 8
            lb = (b[i] * 77 + b[i + 1] * 150 + b[i + 2] * 29) >> 8
            d = la - lb
            if d >= threshold:
                darkened += 1
                sum_x += x
                sum_y += y
                if d > max_dark:
                    max_dark = d
            elif d <= -threshold:
                brightened += 1
    centroid = [sum_x / darkened, sum_y / darkened] if darkened > 0 else [0.0, 0.0]
    return {
        "darkened_pixels": darkened,
        "brightened_pixels": brightened,
        "max_darkening": max_dark,
        "centroid_xy": centroid,
    }


def make_mat(stage, path: str, color: tuple[float, float, float], roughness: float = 0.55):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


async def render_and_capture(vp, out_path: Path, settle: int = 8) -> None:
    app = omni.kit.app.get_app()
    for _ in range(settle):
        await app.next_update_async()
        await vp_util.next_viewport_frame_async(vp)
    cap = vp_util.capture_viewport_to_file(vp, str(out_path))
    await cap.wait_for_result(completion_frames=30)
    for _ in range(3):
        await app.next_update_async()


async def main() -> None:
    out_dir = Path(os.environ.get("ISAAC_RADEON_MULTILIGHT_OUT", "/tmp/storm_multilight"))
    out_dir.mkdir(parents=True, exist_ok=True)
    app = omni.kit.app.get_app()
    usd_ctx = omni.usd.get_context()
    await usd_ctx.new_stage_async()
    stage = usd_ctx.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    if stage.GetPrimAtPath("/Environment").IsValid():
        stage.RemovePrim("/Environment")

    # Shift the entire scene to (18, -12, 0) — far outside the legacy [-8, 8] shadow frustum!
    ox, oy, oz = 18.0, -12.0, 0.0

    # Large 50x50m ground plane centered at (ox, oy, 0) to verify caster-only BBox auto-fit.
    floor_mat = make_mat(stage, "/World/Looks/Floor", (0.78, 0.78, 0.76), 0.75)
    floor = UsdGeom.Mesh.Define(stage, "/World/Floor")
    floor.CreatePointsAttr([
        Gf.Vec3f(ox - 25.0, oy - 25.0, oz),
        Gf.Vec3f(ox + 25.0, oy - 25.0, oz),
        Gf.Vec3f(ox + 25.0, oy + 25.0, oz),
        Gf.Vec3f(ox - 25.0, oy + 25.0, oz),
    ])
    floor.CreateFaceVertexCountsAttr([4])
    floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    floor.CreateNormalsAttr([Gf.Vec3f(0, 0, 1)] * 4)
    floor.CreateExtentAttr([Gf.Vec3f(ox - 25.0, oy - 25.0, oz), Gf.Vec3f(ox + 25.0, oy + 25.0, oz)])
    UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(floor_mat)

    pillar_mat = make_mat(stage, "/World/Looks/Pillar", (0.85, 0.28, 0.22), 0.35)
    pillar = UsdGeom.Cube.Define(stage, "/World/Pillar")
    pillar.CreateSizeAttr(1.0)
    pxf = UsdGeom.Xformable(pillar)
    pxf.AddTranslateOp().Set(Gf.Vec3d(ox, oy, oz + 1.1))
    pxf.AddScaleOp().Set(Gf.Vec3f(0.8, 0.8, 2.2))
    UsdShade.MaterialBindingAPI.Apply(pillar.GetPrim()).Bind(pillar_mat)

    sphere_mat = make_mat(stage, "/World/Looks/Sphere", (0.22, 0.52, 0.88), 0.25)
    sphere = UsdGeom.Sphere.Define(stage, "/World/Sphere")
    sphere.CreateRadiusAttr(0.65)
    UsdGeom.Xformable(sphere).AddTranslateOp().Set(Gf.Vec3d(ox + 1.6, oy - 0.6, oz + 0.65))
    UsdShade.MaterialBindingAPI.Apply(sphere.GetPrim()).Bind(sphere_mat)

    # Ambient dome so shadows are clearly visible against lit floor.
    dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
    dome.CreateIntensityAttr(0.9)
    dome.CreateColorAttr(Gf.Vec3f(0.65, 0.75, 0.92))

    # Light 1: Directional DistantLight from +X, -Y, +Z.
    sun = UsdLux.DistantLight.Define(stage, "/World/SunLight")
    sun.CreateIntensityAttr(32.0)
    sun.CreateNormalizeAttr(True)
    sun.CreateColorAttr(Gf.Vec3f(1.0, 0.94, 0.82))
    sun_xf = UsdGeom.Xformable(sun)
    sun_xf.AddRotateXYZOp().Set(Gf.Vec3f(-42.0, 34.0, 0.0))
    sun_shadow = UsdLux.ShadowAPI.Apply(sun.GetPrim())
    sun_shadow.CreateShadowEnableAttr(False)

    # Light 2: Positional SphereLight from opposite side (+X, +Y, +Z -> casts shadow toward -X, -Y).
    lamp = UsdLux.SphereLight.Define(stage, "/World/LampLight")
    lamp.CreateIntensityAttr(420.0)
    lamp.CreateNormalizeAttr(True)
    lamp.CreateRadiusAttr(0.35)
    lamp.CreateColorAttr(Gf.Vec3f(0.85, 0.92, 1.0))
    UsdGeom.Xformable(lamp).AddTranslateOp().Set(Gf.Vec3d(ox + 3.8, oy + 2.6, oz + 4.4))
    lamp_shadow = UsdLux.ShadowAPI.Apply(lamp.GetPrim())
    lamp_shadow.CreateShadowEnableAttr(False)

    cam = UsdGeom.Camera.Define(stage, "/World/Camera")
    cam.CreateFocalLengthAttr(28.0)
    cam_pos = Gf.Vec3d(ox + 0.5, oy - 7.8, oz + 4.8)
    cam_target = Gf.Vec3d(ox + 0.4, oy + 0.2, oz + 0.8)
    view_mat = Gf.Matrix4d().SetLookAt(cam_pos, cam_target, Gf.Vec3d(0.0, 0.0, 1.0))
    UsdGeom.Xformable(cam).AddTransformOp().Set(view_mat.GetInverse())

    vp = vp_util.get_active_viewport()
    vp.camera_path = "/World/Camera"
    vp.resolution = (1280, 720)

    p_none = out_dir / "01_both_shadows_off.png"
    p_sun = out_dir / "02_sun_shadow_on_autofit.png"
    p_both = out_dir / "03_sun_and_sphere_shadows_on.png"

    await render_and_capture(vp, p_none, settle=10)

    sun_shadow.GetShadowEnableAttr().Set(True)
    await render_and_capture(vp, p_sun, settle=10)

    lamp_shadow.GetShadowEnableAttr().Set(True)
    await render_and_capture(vp, p_both, settle=10)

    m_sun = diff_shadow(p_none, p_sun)
    m_lamp = diff_shadow(p_sun, p_both)
    centroid_dist = (
        (m_sun["centroid_xy"][0] - m_lamp["centroid_xy"][0]) ** 2
        + (m_sun["centroid_xy"][1] - m_lamp["centroid_xy"][1]) ** 2
    ) ** 0.5

    report = {
        "scene_offset_xyz": [ox, oy, oz],
        "sun_autofit_shadow": m_sun,
        "sphere_light_additional_shadow": m_lamp,
        "distinct_shadow_centroid_distance_px": centroid_dist,
        "autofit_offcenter_pass": m_sun["darkened_pixels"] >= 5000 and m_sun["brightened_pixels"] <= 50,
        "multilight_sphere_shadow_pass": m_lamp["darkened_pixels"] >= 2000 and centroid_dist >= 40.0,
    }
    report["all_pass"] = bool(report["autofit_offcenter_pass"] and report["multilight_sphere_shadow_pass"])
    print("RADEON_STORM_MULTILIGHT=" + json.dumps(report, sort_keys=True))
    app.post_uncancellable_quit(0 if report["all_pass"] else 7)


asyncio.ensure_future(main())
