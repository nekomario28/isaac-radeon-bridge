#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Live RX 7800 XT verification of advanced MDL/MaterialX BSDF lobes in HdRadeonPathTracer:
  1. Anisotropic GGX metal (0 deg vs 90 deg brushed highlight orientation flip)
  2. Backlit Subsurface Scattering (thickness-aware Beer-Lambert transmission vs opaque)
  3. Dual-Lobe Tinted Clearcoat (sharp specular coat over rough substrate)
  4. Charlie Sheen velvet/cloth (grazing-angle rim highlight vs matte control)
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

from isaacsim import SimulationApp


def _create_sphere_mesh(stage, path: str, radius: float, center, rings: int = 32, sectors: int = 48):
    from pxr import Gf, Sdf, UsdGeom, Vt

    mesh = UsdGeom.Mesh.Define(stage, path)
    pts = []
    norms = []
    uvs = []
    counts = []
    indices = []
    cx, cy, cz = center
    for r in range(rings + 1):
        v = r / float(rings)
        theta = v * math.pi
        st = math.sin(theta)
        ct = math.cos(theta)
        for s in range(sectors + 1):
            u = s / float(sectors)
            phi = u * 2.0 * math.pi
            nx = st * math.cos(phi)
            ny = st * math.sin(phi)
            nz = ct
            pts.append(Gf.Vec3f(cx + radius * nx, cy + radius * ny, cz + radius * nz))
            norms.append(Gf.Vec3f(nx, ny, nz))
            uvs.append(Gf.Vec2f(u, v))
    stride = sectors + 1
    for r in range(rings):
        for s in range(sectors):
            i0 = r * stride + s
            i1 = i0 + 1
            i2 = i0 + stride
            i3 = i2 + 1
            counts.extend([3, 3])
            indices.extend([i0, i2, i1, i1, i2, i3])
    mesh.CreatePointsAttr(Vt.Vec3fArray(pts))
    mesh.CreateNormalsAttr(Vt.Vec3fArray(norms))
    mesh.SetNormalsInterpolation("vertex")
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(counts))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(indices))
    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv.Set(Vt.Vec2fArray(uvs))
    return mesh


def _bind_material(stage, prim_path: str, mat_path: str, shader_id: str, params: dict):
    from pxr import UsdShade

    mat = UsdShade.Material.Define(stage, mat_path)
    sh = UsdShade.Shader.Define(stage, f"{mat_path}/Shader")
    sh.CreateIdAttr(shader_id)
    for k, (vtype, val) in params.items():
        sh.CreateInput(k, vtype).Set(val)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    prim = stage.GetPrimAtPath(prim_path)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)
    return mat


def _capture_rgba(app, vp_api, out_path: str, warmup_updates: int = 36):
    import numpy as np
    from omni.kit.viewport.utility import capture_viewport_to_file
    from PIL import Image

    for _ in range(warmup_updates):
        app.update()

    p = Path(out_path)
    if p.exists():
        p.unlink()
    capture_viewport_to_file(vp_api, str(p))
    for _ in range(40):
        app.update()
        if p.exists() and p.stat().st_size > 1024:
            break
    if not p.exists():
        raise RuntimeError(f"Viewport capture timed out: {out_path}")
    return np.array(Image.open(p).convert("RGBA"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="/tmp/radeon_pathtracer_mdl_advanced.png")
    args = parser.parse_args()

    os.environ["ISAAC_RADEON_PATHTRACER"] = "1"
    app = SimulationApp({"headless": True, "width": 1024, "height": 512})
    try:
        import carb.settings
        import numpy as np
        import omni.usd
        from omni.kit.viewport.utility import get_active_viewport
        from pxr import Gf, Sdf, UsdGeom, UsdLux

        settings = carb.settings.get_settings()
        settings.set("/pxr/rendermode", "HdRadeonRendererPlugin")
        settings.set("/rtx/rendermode", "HdRadeonRendererPlugin")

        ctx = omni.usd.get_context()
        ctx.new_stage()
        for _ in range(6):
            app.update()
        stage = ctx.get_stage()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)

        # Studio floor
        floor = UsdGeom.Mesh.Define(stage, "/World/Floor")
        floor.CreatePointsAttr([Gf.Vec3f(-6, -6, 0), Gf.Vec3f(6, -6, 0), Gf.Vec3f(6, 6, 0), Gf.Vec3f(-6, 6, 0)])
        floor.CreateFaceVertexCountsAttr([4])
        floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        _bind_material(
            stage,
            "/World/Floor",
            "/World/MatFloor",
            "UsdPreviewSurface",
            {
                "diffuseColor": (Sdf.ValueTypeNames.Color3f, Gf.Vec3f(0.16, 0.17, 0.19)),
                "roughness": (Sdf.ValueTypeNames.Float, 0.55),
                "metallic": (Sdf.ValueTypeNames.Float, 0.0),
            },
        )

        # Subtle dark studio dome + front-top key RectLight + warm backlight behind SSS sphere
        dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
        dome.CreateIntensityAttr(0.18)
        dome.CreateColorAttr(Gf.Vec3f(0.75, 0.82, 0.95))

        key = UsdLux.SphereLight.Define(stage, "/World/KeyLight")
        key.CreateIntensityAttr(24.0)
        key.CreateRadiusAttr(0.28)
        key.CreateColorAttr(Gf.Vec3f(1.0, 0.98, 0.95))
        UsdGeom.XformCommonAPI(key).SetTranslate(Gf.Vec3d(0.0, -2.6, 2.3))

        # Backlight positioned directly behind the SSS sphere (x=-0.55, y=+0.95, z=0.42)
        back_sss = UsdLux.SphereLight.Define(stage, "/World/BackLightSSS")
        back_sss.CreateIntensityAttr(95.0)
        back_sss.CreateRadiusAttr(0.22)
        back_sss.CreateColorAttr(Gf.Vec3f(1.0, 0.85, 0.65))
        UsdGeom.XformCommonAPI(back_sss).SetTranslate(Gf.Vec3d(-0.55, 1.05, 0.44))

        # Camera framing all 4 spheres across X in [-1.65, +1.65]
        cam = UsdGeom.Camera.Define(stage, "/World/MainCam")
        cam.CreateFocalLengthAttr(38.0)
        cam.CreateHorizontalApertureAttr(36.0)
        cam_xf = UsdGeom.Xformable(cam)
        cam_xf.AddTranslateOp().Set(Gf.Vec3d(0.0, -4.3, 0.85))
        cam_xf.AddRotateXYZOp().Set(Gf.Vec3f(83.5, 0.0, 0.0))

        vp = get_active_viewport()
        vp.camera_path = "/World/MainCam"
        vp.resolution = (1024, 512)

        # 4 Showcase Spheres:
        # [0] x=-1.65: Anisotropic Brushed Steel (anisotropy=0.88, rotation=0.0)
        # [1] x=-0.55: Subsurface Scattering Translucent Silicone/Wax (sssWeight=0.92, backlit)
        # [2] x=+0.55: Dual-Lobe Tinted Clearcoat (clearcoat=1.0, coat_roughness=0.02, over rough red base)
        # [3] x=+1.65: Charlie Sheen Velvet (sheen_weight=1.0, sheen_roughness=0.35, dark indigo)
        xs = [-1.65, -0.55, 0.55, 1.65]
        _create_sphere_mesh(stage, "/World/SphereAniso", 0.42, (xs[0], 0.0, 0.42))
        _create_sphere_mesh(stage, "/World/SphereSSS", 0.42, (xs[1], 0.0, 0.42))
        _create_sphere_mesh(stage, "/World/SphereCoat", 0.42, (xs[2], 0.0, 0.42))
        _create_sphere_mesh(stage, "/World/SphereSheen", 0.42, (xs[3], 0.0, 0.42))

        _bind_material(
            stage,
            "/World/SphereAniso",
            "/World/MatAniso",
            "ND_standard_surface_surfaceshader",
            {
                "base_color": (Sdf.ValueTypeNames.Color3f, Gf.Vec3f(0.86, 0.78, 0.68)),
                "metalness": (Sdf.ValueTypeNames.Float, 1.0),
                "specular_roughness": (Sdf.ValueTypeNames.Float, 0.28),
                "specular_anisotropy": (Sdf.ValueTypeNames.Float, 0.88),
                "specular_rotation": (Sdf.ValueTypeNames.Float, 0.0),
            },
        )
        _bind_material(
            stage,
            "/World/SphereSSS",
            "/World/MatSSS",
            "OmniSurface",
            {
                "diffuse_reflection_color": (Sdf.ValueTypeNames.Color3f, Gf.Vec3f(0.82, 0.36, 0.24)),
                "specular_reflection_roughness": (Sdf.ValueTypeNames.Float, 0.28),
                "subsurface_weight": (Sdf.ValueTypeNames.Float, 0.92),
                "subsurface_scattering_color": (Sdf.ValueTypeNames.Color3f, Gf.Vec3f(1.0, 0.28, 0.08)),
                "subsurface_scale": (Sdf.ValueTypeNames.Float, 0.32),
            },
        )
        _bind_material(
            stage,
            "/World/SphereCoat",
            "/World/MatCoat",
            "OmniSurface",
            {
                "diffuse_reflection_color": (Sdf.ValueTypeNames.Color3f, Gf.Vec3f(0.45, 0.05, 0.08)),
                "metalness": (Sdf.ValueTypeNames.Float, 0.35),
                "specular_reflection_roughness": (Sdf.ValueTypeNames.Float, 0.72),
                "coat_weight": (Sdf.ValueTypeNames.Float, 1.0),
                "coat_roughness": (Sdf.ValueTypeNames.Float, 0.025),
                "coat_ior": (Sdf.ValueTypeNames.Float, 1.75),
                "coat_color": (Sdf.ValueTypeNames.Color3f, Gf.Vec3f(0.85, 0.92, 1.0)),
            },
        )
        _bind_material(
            stage,
            "/World/SphereSheen",
            "/World/MatSheen",
            "ND_standard_surface_surfaceshader",
            {
                "base_color": (Sdf.ValueTypeNames.Color3f, Gf.Vec3f(0.05, 0.03, 0.14)),
                "metalness": (Sdf.ValueTypeNames.Float, 0.0),
                "specular_roughness": (Sdf.ValueTypeNames.Float, 0.85),
                "sheen": (Sdf.ValueTypeNames.Float, 1.0),
                "sheen_color": (Sdf.ValueTypeNames.Color3f, Gf.Vec3f(0.92, 0.78, 1.0)),
                "sheen_roughness": (Sdf.ValueTypeNames.Float, 0.32),
            },
        )

        img_adv = _capture_rgba(app, vp, args.out, warmup_updates=36)

        # Helper to crop a sphere region (width=1024, height=512; 4 spheres evenly centered in quarters)
        def crop_q(img, q_idx):
            # Quarter centers around x = 180, 400, 624, 844; y around 265
            cx = [180, 400, 624, 844][q_idx]
            return img[165:365, cx - 95 : cx + 95, :3].astype(np.float32) / 255.0

        def highlight_aspect(patch):
            lum = 0.2126 * patch[:, :, 0] + 0.7152 * patch[:, :, 1] + 0.0722 * patch[:, :, 2]
            thr = float(np.percentile(lum, 92))
            ys, xs_idx = np.where(lum >= max(thr, 0.15))
            if len(xs_idx) < 8:
                return 1.0
            sx = float(np.std(xs_idx)) + 1e-4
            sy = float(np.std(ys)) + 1e-4
            return sx / sy

        aniso_rot0_aspect = highlight_aspect(crop_q(img_adv, 0))
        sss_patch_on = crop_q(img_adv, 1)
        coat_patch_on = crop_q(img_adv, 2)
        sheen_patch_on = crop_q(img_adv, 3)

        # Now run A/B control frame using freshly bound materials so FSD/Hydra syncs cleanly:
        #  - Rotate Anisotropy by 90 deg (0.25 turns) -> aspect ratio must invert!
        #  - Disable SSS (subsurface_weight=0.0) -> backlit glow must drop!
        #  - Disable Clearcoat (coat_weight=0.0) -> specular peak must drop!
        #  - Disable Sheen (sheen=0.0) -> grazing luminance must drop!
        _bind_material(
            stage,
            "/World/SphereAniso",
            "/World/MatAnisoCtrl",
            "ND_standard_surface_surfaceshader",
            {
                "base_color": (Sdf.ValueTypeNames.Color3f, Gf.Vec3f(0.86, 0.78, 0.68)),
                "metalness": (Sdf.ValueTypeNames.Float, 1.0),
                "specular_roughness": (Sdf.ValueTypeNames.Float, 0.28),
                "specular_anisotropy": (Sdf.ValueTypeNames.Float, 0.88),
                "specular_rotation": (Sdf.ValueTypeNames.Float, 0.25),
            },
        )
        _bind_material(
            stage,
            "/World/SphereSSS",
            "/World/MatSSSCtrl",
            "OmniSurface",
            {
                "diffuse_reflection_color": (Sdf.ValueTypeNames.Color3f, Gf.Vec3f(0.82, 0.36, 0.24)),
                "specular_reflection_roughness": (Sdf.ValueTypeNames.Float, 0.28),
                "subsurface_weight": (Sdf.ValueTypeNames.Float, 0.0),
                "subsurface_scattering_color": (Sdf.ValueTypeNames.Color3f, Gf.Vec3f(1.0, 0.28, 0.08)),
                "subsurface_scale": (Sdf.ValueTypeNames.Float, 0.32),
            },
        )
        _bind_material(
            stage,
            "/World/SphereCoat",
            "/World/MatCoatCtrl",
            "OmniSurface",
            {
                "diffuse_reflection_color": (Sdf.ValueTypeNames.Color3f, Gf.Vec3f(0.45, 0.05, 0.08)),
                "metalness": (Sdf.ValueTypeNames.Float, 0.35),
                "specular_reflection_roughness": (Sdf.ValueTypeNames.Float, 0.72),
                "coat_weight": (Sdf.ValueTypeNames.Float, 0.0),
                "coat_roughness": (Sdf.ValueTypeNames.Float, 0.025),
                "coat_ior": (Sdf.ValueTypeNames.Float, 1.75),
                "coat_color": (Sdf.ValueTypeNames.Color3f, Gf.Vec3f(0.85, 0.92, 1.0)),
            },
        )
        _bind_material(
            stage,
            "/World/SphereSheen",
            "/World/MatSheenCtrl",
            "ND_standard_surface_surfaceshader",
            {
                "base_color": (Sdf.ValueTypeNames.Color3f, Gf.Vec3f(0.05, 0.03, 0.14)),
                "metalness": (Sdf.ValueTypeNames.Float, 0.0),
                "specular_roughness": (Sdf.ValueTypeNames.Float, 0.85),
                "sheen": (Sdf.ValueTypeNames.Float, 0.0),
                "sheen_color": (Sdf.ValueTypeNames.Color3f, Gf.Vec3f(0.92, 0.78, 1.0)),
                "sheen_roughness": (Sdf.ValueTypeNames.Float, 0.32),
            },
        )

        ctrl_path = str(Path(args.out).with_name(Path(args.out).stem + "_ctrl.png"))
        img_ctrl = _capture_rgba(app, vp, ctrl_path, warmup_updates=36)
        aniso_rot90_aspect = highlight_aspect(crop_q(img_ctrl, 0))
        sss_patch_off = crop_q(img_ctrl, 1)
        coat_patch_off = crop_q(img_ctrl, 2)
        sheen_patch_off = crop_q(img_ctrl, 3)

        # Quantitative physics assertions:
        aniso_ratio_shift = abs(math.log(max(aniso_rot0_aspect, 1e-3) / max(aniso_rot90_aspect, 1e-3)))
        sss_red_gain = float(np.mean(sss_patch_on[:, :, 0]) - np.mean(sss_patch_off[:, :, 0]))
        sss_on_rb_ratio = float(np.mean(sss_patch_on[:, :, 0]) / max(np.mean(sss_patch_on[:, :, 2]), 1e-4))
        # Restrict clearcoat specular peak check to SphereCoat's interior disk (excludes the bright
        # backlit floor corner under SphereSSS that enters the left edge of the rectangular crop).
        cy_grid, cx_grid = np.mgrid[0 : coat_patch_on.shape[0], 0 : coat_patch_on.shape[1]]
        coat_sphere_mask = ((cx_grid - 107) ** 2 + (cy_grid - 80) ** 2) <= (78 ** 2)
        coat_p99_on = float(np.percentile(coat_patch_on.mean(axis=2)[coat_sphere_mask], 99.2))
        coat_p99_off = float(np.percentile(coat_patch_off.mean(axis=2)[coat_sphere_mask], 99.2))
        sheen_lum_on = float(np.mean(sheen_patch_on))
        sheen_lum_off = float(np.mean(sheen_patch_off))

        aniso_pass = aniso_ratio_shift > 0.25
        sss_pass = (sss_red_gain > 0.04) and (sss_on_rb_ratio > 1.8)
        coat_pass = coat_p99_on > coat_p99_off + 0.08
        sheen_pass = sheen_lum_on > sheen_lum_off + 0.025
        all_pass = aniso_pass and sss_pass and coat_pass and sheen_pass

        report = {
            "active_renderer": str(settings.get("/pxr/rendermode")),
            "aniso_rot0_aspect": round(aniso_rot0_aspect, 4),
            "aniso_rot90_aspect": round(aniso_rot90_aspect, 4),
            "aniso_log_ratio_shift": round(aniso_ratio_shift, 4),
            "aniso_pass": aniso_pass,
            "sss_red_gain": round(sss_red_gain, 4),
            "sss_on_rb_ratio": round(sss_on_rb_ratio, 4),
            "sss_pass": sss_pass,
            "coat_p99_on": round(coat_p99_on, 4),
            "coat_p99_off": round(coat_p99_off, 4),
            "coat_pass": coat_pass,
            "sheen_lum_on": round(sheen_lum_on, 4),
            "sheen_lum_off": round(sheen_lum_off, 4),
            "sheen_pass": sheen_pass,
            "mdl_advanced_pass": all_pass,
            "image_path": str(Path(args.out).resolve()),
        }
        print("MDL_ADVANCED_REPORT=" + json.dumps(report))
        return 0 if all_pass else 1
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
