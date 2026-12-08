#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Live RX 7800 XT Robotics AOV verification for HdRadeonPathTracer v3.

Run via: ./python.sh scripts/probe-radeon-pathtracer-aovs.py
Verifies:
  1. Kit Viewport LdrColor, HdrColor, and Depth AOV readback via HdRadeonRendererPlugin
     (verifying non-trivial RGB + linear HDR + NDC depth values on RX 7800 XT)
  2. OpenUSD UsdImagingGL.Engine GetRendererAovs() exposes {color, primId, depth, normal, Neye}
  3. OpenUSD UsdImagingGL.Engine SetRendererAov() accepts all 8 Robotics AOVs:
     color, depth, cameraDepth, normal, Neye, albedo, primId, instanceId
"""

from __future__ import annotations

import ctypes
import json
import sys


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
    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": True,
            "width": 320,
            "height": 180,
            "renderer": "pxr",
            "extra_args": [
                "--/renderer/enabled=pxr",
                "--/renderer/active=pxr",
                "--/pxr/rendermode=HdRadeonRendererPlugin",
            ],
        }
    )
    report: dict[str, object] = {
        "renderer": "HdRadeonRendererPlugin",
        "kit_aovs": {},
        "aovs_pass": False,
    }

    try:
        import carb.settings
        import numpy as np
        import omni.kit.viewport.utility as vp_util
        import omni.usd
        from omni.kit.widget.viewport.capture import ByteCapture
        from pxr import Gf, Sdf, UsdGeom, UsdImagingGL, UsdLux, UsdShade

        settings = carb.settings.get_settings()
        settings.set("/pxr/rendermode", "HdRadeonRendererPlugin")

        usd_ctx = omni.usd.get_context()
        usd_ctx.new_stage()
        stage = usd_ctx.get_stage()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)

        def make_mat(path: str, rgb: tuple[float, float, float]) -> UsdShade.Material:
            mat = UsdShade.Material.Define(stage, path)
            sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
            sh.CreateIdAttr("UsdPreviewSurface")
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
            sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.45)
            mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
            return mat

        floor = UsdGeom.Mesh.Define(stage, "/World/Floor")
        floor.CreatePointsAttr([Gf.Vec3f(-6, -6, 0), Gf.Vec3f(6, -6, 0), Gf.Vec3f(6, 6, 0), Gf.Vec3f(-6, 6, 0)])
        floor.CreateFaceVertexCountsAttr([4])
        floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(make_mat("/World/Looks/Floor", (0.5, 0.5, 0.5)))

        cube = UsdGeom.Cube.Define(stage, "/World/NearCube")
        cube.CreateSizeAttr(0.8)
        cube.AddTranslateOp().Set(Gf.Vec3d(-0.65, 0.0, 0.45))
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(make_mat("/World/Looks/Red", (0.85, 0.12, 0.12)))

        sphere = UsdGeom.Sphere.Define(stage, "/World/FarSphere")
        sphere.CreateRadiusAttr(0.5)
        sphere.AddTranslateOp().Set(Gf.Vec3d(0.75, 1.2, 0.55))
        UsdShade.MaterialBindingAPI.Apply(sphere.GetPrim()).Bind(make_mat("/World/Looks/Blue", (0.12, 0.25, 0.90)))

        sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
        sun.CreateIntensityAttr(2.5)
        UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(45.0, -30.0, 0.0))

        dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
        dome.CreateIntensityAttr(0.4)

        cam = UsdGeom.Camera.Define(stage, "/World/Cam")
        cam.CreateFocalLengthAttr(24.0)
        view_m = Gf.Matrix4d().SetLookAt(Gf.Vec3d(0.0, -3.0, 1.1), Gf.Vec3d(0.0, 0.3, 0.45), Gf.Vec3d(0.0, 0.0, 1.0))
        cam.AddTransformOp().Set(view_m.GetInverse())

        vp = vp_util.get_active_viewport()
        vp.resolution = (320, 180)
        vp.camera_path = "/World/Cam"
        vp_util.add_aov_to_viewport(vp, ["HdrColor", "Depth"])

        for _ in range(8):
            app.update()

        # 1. Verify Kit omni.hydra.pxr AOVs: LdrColor, HdrColor, Depth
        kit_aovs: dict[str, dict[str, object]] = {}
        for aov_name in ["LdrColor", "HdrColor", "Depth"]:
            box: dict[str, object] = {"called": False}

            def _cb(buf, buf_size, width, height, fmt, _box=box, _name=aov_name):
                _box["called"] = True
                _box["width"] = int(width)
                _box["height"] = int(height)
                _box["bytes"] = int(buf_size)
                _box["format"] = str(fmt)
                raw = _extract_bytes(buf, int(buf_size))
                if not raw:
                    return
                if _name == "Depth" and len(raw) == width * height * 4:
                    arr = np.frombuffer(raw, dtype=np.float32)
                    finite = arr[np.isfinite(arr)]
                    _box["min"] = float(np.min(finite)) if finite.size else None
                    _box["max"] = float(np.max(finite)) if finite.size else None
                    _box["std"] = float(np.std(finite)) if finite.size else None
                elif _name == "HdrColor" and len(raw) == width * height * 8:
                    arr = np.frombuffer(raw, dtype=np.float16).reshape(-1, 4).astype(np.float32)
                    _box["min"] = float(np.min(arr[:, :3]))
                    _box["max"] = float(np.max(arr[:, :3]))
                    _box["std"] = float(np.std(arr[:, :3]))
                elif _name == "HdrColor" and len(raw) == width * height * 16:
                    arr = np.frombuffer(raw, dtype=np.float32).reshape(-1, 4)
                    _box["min"] = float(np.min(arr[:, :3]))
                    _box["max"] = float(np.max(arr[:, :3]))
                    _box["std"] = float(np.std(arr[:, :3]))
                elif len(raw) == width * height * 4:
                    arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 4)
                    _box["min"] = int(np.min(arr[:, :3]))
                    _box["max"] = int(np.max(arr[:, :3]))
                    _box["std"] = float(np.std(arr[:, :3]))

            vp.schedule_capture(ByteCapture(_cb, aov_name=aov_name))
            for _ in range(6):
                app.update()
                if box["called"]:
                    break
            kit_aovs[aov_name] = box
        report["kit_aovs"] = kit_aovs

        # 2. Verify OpenUSD UsdImagingGL.Engine AOV discovery & descriptor acceptance
        engine = UsdImagingGL.Engine()
        plugins = [str(p) for p in engine.GetRendererPlugins()]
        report["usd_imaging_gl_plugins"] = plugins
        assert "HdRadeonRendererPlugin" in plugins, f"HdRadeonRendererPlugin missing from {plugins}"
        engine.SetRendererPlugin("HdRadeonRendererPlugin")

        renderer_aovs = [str(a) for a in engine.GetRendererAovs()]
        report["renderer_aovs"] = renderer_aovs

        aov_set_results: dict[str, bool] = {}
        for aov_name in ["color", "depth", "cameraDepth", "normal", "Neye", "albedo", "primId", "instanceId"]:
            aov_set_results[aov_name] = bool(engine.SetRendererAov(aov_name))
        report["set_renderer_aov"] = aov_set_results

        required_aovs = {"color", "primId", "depth", "normal", "Neye"}
        discovered_ok = required_aovs.issubset(set(renderer_aovs))
        all_set_ok = all(aov_set_results.values())
        ldr_ok = bool(kit_aovs["LdrColor"].get("called")) and float(kit_aovs["LdrColor"].get("std", 0.0) or 0.0) > 10.0
        hdr_ok = bool(kit_aovs["HdrColor"].get("called")) and float(kit_aovs["HdrColor"].get("std", 0.0) or 0.0) > 0.05
        depth_ok = bool(kit_aovs["Depth"].get("called")) and float(kit_aovs["Depth"].get("std", 0.0) or 0.0) > 0.01
        report["discovered_ok"] = discovered_ok
        report["all_set_ok"] = all_set_ok
        report["ldr_ok"] = ldr_ok
        report["hdr_ok"] = hdr_ok
        report["depth_ok"] = depth_ok
        report["aovs_pass"] = bool(discovered_ok and all_set_ok and ldr_ok and hdr_ok and depth_ok)
    except Exception as exc:
        report["error"] = repr(exc)
    finally:
        print("RADEON_PATHTRACER_AOV_PROBE=" + json.dumps(report, sort_keys=True), flush=True)
        app.close()

    return 0 if report.get("aovs_pass") else 1


if __name__ == "__main__":
    sys.exit(main())
