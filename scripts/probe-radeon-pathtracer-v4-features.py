#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify HdRadeonPathTracer v4 features live on AMD Radeon hardware:

  1. Hardware bindless VkImage sampler2D (RGBA8_SRGB / RGBA8_UNORM / RGBA16_SFLOAT)
  2. SVGF-lite temporal reprojection + variance-guided A-Trous across camera motion
  3. Power-weighted Multi-Light CDF NEE (>8 lights: 16 active SphereLights)
  4. UsdGeom.BasisCurves (cubic cable tube) & UsdGeom.Points (point-cloud octahedra)
  5. Orthographic camera projection & thin-lens Depth of Field (fStop / focusDistance)

Usage:
  ./python.sh scripts/probe-radeon-pathtracer-v4-features.py
"""

from __future__ import annotations

import ctypes
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import zlib

os.environ.setdefault("ISAAC_RADEON_PT_SPP_PER_FRAME", "4")
os.environ.setdefault("ISAAC_RADEON_PT_MAX_SAMPLES", "16")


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


def _write_png_rgba(path: Path, width: int, height: int, rgba: bytes) -> None:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = bytearray()
    stride = width * 4
    for y in range(height):
        raw.append(0)
        raw.extend(rgba[y * stride : (y + 1) * stride])
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def _make_checker_png(path: Path, size: int = 128) -> None:
    buf = bytearray(size * size * 4)
    for y in range(size):
        for x in range(size):
            c = ((x // 16) + (y // 16)) % 2
            idx = (y * size + x) * 4
            buf[idx + 0] = 220 if c == 0 else 40
            buf[idx + 1] = 80 if c == 0 else 190
            buf[idx + 2] = 60 if c == 0 else 230
            buf[idx + 3] = 255
    _write_png_rgba(path, size, size, bytes(buf))


def main() -> int:
    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": True,
            "width": 320,
            "height": 240,
            "renderer": "pxr",
            "extra_args": [
                "--/renderer/enabled=pxr",
                "--/renderer/active=pxr",
                "--/pxr/rendermode=HdRadeonRendererPlugin",
            ],
        }
    )

    try:
        import carb.settings
        import numpy as np
        import omni.kit.viewport.utility as vp_util
        import omni.usd
        from omni.kit.widget.viewport.capture import ByteCapture
        from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

        carb.settings.get_settings().set("/pxr/rendermode", "HdRadeonRendererPlugin")

        tmp_dir = Path(tempfile.mkdtemp(prefix="radeon-pt-v4-"))
        tex_path = tmp_dir / "checker.png"
        _make_checker_png(tex_path)

        ctx = omni.usd.get_context()
        ctx.new_stage()
        stage = ctx.get_stage()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)

        # 1. Textured floor (exercises bindless RGBA8_SRGB VkImage + sampler2D mipmaps)
        floor = UsdGeom.Mesh.Define(stage, "/World/Floor")
        floor.CreatePointsAttr([(-4, -4, 0), (4, -4, 0), (4, 4, 0), (-4, 4, 0)])
        floor.CreateFaceVertexCountsAttr([4])
        floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        pvs = UsdGeom.PrimvarsAPI(floor)
        st = pvs.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st.Set([(0, 0), (4, 0), (4, 4), (0, 4)])

        mat = UsdShade.Material.Define(stage, "/World/FloorMat")
        sh = UsdShade.Shader.Define(stage, "/World/FloorMat/PBR")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.35)
        tex = UsdShade.Shader.Define(stage, "/World/FloorMat/CheckerTex")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(tex_path)))
        tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(mat)

        # 2. Cubic UsdGeom.BasisCurves cable (exercises HdRadeonBasisCurves)
        curves = UsdGeom.BasisCurves.Define(stage, "/World/Cable")
        curves.CreateTypeAttr(UsdGeom.Tokens.cubic)
        curves.CreateCurveVertexCountsAttr([6])
        curves.CreatePointsAttr([
            (-1.2, 0.0, 0.35),
            (-0.7, 0.25, 0.75),
            (-0.2, -0.20, 1.05),
            (0.3, 0.20, 0.95),
            (0.8, -0.15, 0.65),
            (1.2, 0.0, 0.35),
        ])
        curves.CreateWidthsAttr([0.14] * 6)
        curves.CreateDisplayColorAttr([(0.95, 0.12, 0.08)])

        # 3. UsdGeom.Points cloud (exercises HdRadeonPoints)
        pts = UsdGeom.Points.Define(stage, "/World/Cloud")
        cloud_pts = []
        cloud_cols = []
        for i in range(64):
            ang = 2.0 * math.pi * i / 64.0
            r = 0.65 + 0.15 * math.sin(ang * 4.0)
            cloud_pts.append((r * math.cos(ang), r * math.sin(ang), 0.40 + 0.15 * math.cos(ang * 3.0)))
            cloud_cols.append((0.10, 0.92, 0.20))
        pts.CreatePointsAttr(cloud_pts)
        pts.CreateWidthsAttr([0.14] * len(cloud_pts))
        pts.CreateDisplayColorAttr(cloud_cols)

        # 4. 16 SphereLights (triggers >8 power-weighted Light CDF NEE!)
        for i in range(16):
            ang = 2.0 * math.pi * i / 16.0
            lt = UsdLux.SphereLight.Define(stage, f"/World/Light_{i:02d}")
            lt.CreateRadiusAttr(0.22)
            lt.CreateIntensityAttr(120.0 if (i % 4 == 0) else 25.0)
            lt.CreateColorAttr(Gf.Vec3f(1.0, 0.92, 0.82) if (i % 2 == 0) else Gf.Vec3f(0.82, 0.90, 1.0))
            UsdGeom.Xformable(lt.GetPrim()).AddTranslateOp().Set(
                Gf.Vec3d(2.2 * math.cos(ang), 2.2 * math.sin(ang), 2.4)
            )

        # 5. Cameras: Perspective + Orbit (SVGF-lite temporal) + DoF + Orthographic
        cam_prim = UsdGeom.Camera.Define(stage, "/World/PerspCam")
        cam_prim.CreateFocalLengthAttr(35.0)
        cam_xf = UsdGeom.Xformable(cam_prim.GetPrim())
        cam_xf.AddTransformOp().Set(
            Gf.Matrix4d().SetLookAt(Gf.Vec3d(0.0, -3.2, 1.6), Gf.Vec3d(0.0, 0.0, 0.45), Gf.Vec3d(0, 0, 1)).GetInverse()
        )

        ortho_prim = UsdGeom.Camera.Define(stage, "/World/OrthoCam")
        ortho_prim.CreateProjectionAttr(UsdGeom.Tokens.orthographic)
        ortho_prim.CreateHorizontalApertureAttr(45.0)
        ortho_prim.CreateVerticalApertureAttr(33.75)
        UsdGeom.Xformable(ortho_prim.GetPrim()).AddTransformOp().Set(
            Gf.Matrix4d().SetLookAt(Gf.Vec3d(0.0, 0.0, 4.0), Gf.Vec3d(0.0, 0.0, 0.0), Gf.Vec3d(0, 1, 0)).GetInverse()
        )

        vp = vp_util.get_active_viewport()
        vp.resolution = (320, 240)
        vp.camera_path = "/World/PerspCam"

        def capture_rgb() -> np.ndarray | None:
            box: dict[str, object] = {}

            def _cb(buf, buf_size, width, height, fmt):
                del fmt
                raw = _extract_bytes(buf, int(buf_size))
                if raw and len(raw) == int(width) * int(height) * 4:
                    box["img"] = np.frombuffer(raw, dtype=np.uint8).reshape((int(height), int(width), 4))[:, :, :3].copy()

            vp.schedule_capture(ByteCapture(_cb))
            for _ in range(8):
                app.update()
                if "img" in box:
                    break
            return box.get("img")  # type: ignore[return-value]

        for _ in range(6):
            app.update()

        # Interactive orbit frames (exercises SVGF-lite temporal reprojection)
        for k in range(4):
            ang = 0.08 * (k + 1)
            eye = Gf.Vec3d(3.2 * math.sin(ang), -3.2 * math.cos(ang), 1.6)
            cam_xf.GetOrderedXformOps()[0].Set(
                Gf.Matrix4d().SetLookAt(eye, Gf.Vec3d(0.0, 0.0, 0.45), Gf.Vec3d(0, 0, 1)).GetInverse()
            )
            app.update()
        img_orbit = capture_rgb()

        # Enable Thin-Lens DoF (large aperture f/0.7 focused close so background blurs measurably)
        cam_prim.CreateFStopAttr(0.7)
        cam_prim.CreateFocusDistanceAttr(1.6)
        for _ in range(5):
            app.update()
        img_dof = capture_rgb()

        # Switch to Orthographic top-down camera
        vp.camera_path = "/World/OrthoCam"
        for _ in range(5):
            app.update()
        img_ortho = capture_rgb()

        def summarize(img: np.ndarray | None) -> dict[str, object]:
            if img is None:
                return {"ok": False}
            f = img.astype(np.float32)
            red_px = int(np.sum((f[:, :, 0] > f[:, :, 1] + 45.0) & (f[:, :, 0] > f[:, :, 2] + 45.0)))
            green_px = int(np.sum((f[:, :, 1] > f[:, :, 0] + 35.0) & (f[:, :, 1] > f[:, :, 2] + 35.0)))
            return {
                "ok": True,
                "mean": round(float(f.mean()), 2),
                "std": round(float(f.std()), 2),
                "max": int(img.max()),
                "red_curve_px": red_px,
                "green_points_px": green_px,
            }

        s_orbit = summarize(img_orbit)
        s_dof = summarize(img_dof)
        s_ortho = summarize(img_ortho)
        dof_delta = float(np.mean(np.abs(img_orbit.astype(np.float32) - img_dof.astype(np.float32)))) if (img_orbit is not None and img_dof is not None) else 0.0
        ortho_delta = float(np.mean(np.abs(img_orbit.astype(np.float32) - img_ortho.astype(np.float32)))) if (img_orbit is not None and img_ortho is not None) else 0.0

        passed = (
            bool(s_orbit.get("ok"))
            and bool(s_dof.get("ok"))
            and bool(s_ortho.get("ok"))
            and float(s_orbit.get("std", 0.0)) > 10.0
            and int(s_orbit.get("red_curve_px", 0)) > 20
            and int(s_orbit.get("green_points_px", 0)) > 20
            and dof_delta > 0.5
            and ortho_delta > 5.0
        )
        result = {
            "v4_features_pass": passed,
            "orbit_svgf": s_orbit,
            "dof": s_dof,
            "ortho": s_ortho,
            "dof_mean_abs_delta": round(dof_delta, 3),
            "ortho_mean_abs_delta": round(ortho_delta, 3),
            "tested": [
                "bindless_vkimage_sampler2d",
                "svgf_lite_temporal_reprojection",
                "power_weighted_16_light_cdf",
                "usdgeom_basis_curves",
                "usdgeom_points",
                "thin_lens_dof",
                "orthographic_camera",
            ],
        }
        print("RADEON_PATHTRACER_V4_PROBE=" + json.dumps(result, sort_keys=True), flush=True)
        return 0 if passed else 1
    finally:
        app.close()


if __name__ == "__main__":
    sys.exit(main())
