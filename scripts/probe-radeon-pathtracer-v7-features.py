#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify HdRadeonPathTracer v7 features live on AMD Radeon hardware:

  1. Emissive texture map (UsdUVTexture -> UsdPreviewSurface emissiveColor)
  2. Ambient Occlusion texture map (UsdUVTexture -> UsdPreviewSurface occlusion)
  3. Emissive Mesh Light NEE (triangle area lights auto-extracted from emissive meshes)
  4. UsdLux.CylinderLight (analytical intersection + visible-half-cylinder NEE/MIS)
  5. UsdLux.PortalLight (window portal importance sampling of DomeLight sky)
  6. ReSTIR-GI (1-bounce indirect diffuse spatiotemporal reservoir reuse)
  7. Vulkan -> HIP zero-copy AOV external memory import (color, depth, normal, albedo, ids)

Usage:
  ./python.sh -B scripts/probe-radeon-pathtracer-v7-features.py
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
import tempfile
from pathlib import Path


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


class _HipExtMemWin32(ctypes.Structure):
    _fields_ = [("handle", ctypes.c_void_p), ("name", ctypes.c_void_p)]


class _HipExtMemHandleUnion(ctypes.Union):
    _fields_ = [("fd", ctypes.c_int), ("win32", _HipExtMemWin32), ("nvSciBufObject", ctypes.c_void_p)]


class _HipExtMemHandleDesc(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),       # hipExternalMemoryHandleTypeOpaqueFd = 1
        ("handle", _HipExtMemHandleUnion),
        ("size", ctypes.c_ulonglong),
        ("flags", ctypes.c_uint),
        ("reserved", ctypes.c_uint * 16),
    ]


class _HipExtMemBufferDesc(ctypes.Structure):
    _fields_ = [
        ("offset", ctypes.c_ulonglong),
        ("size", ctypes.c_ulonglong),
        ("flags", ctypes.c_uint),
        ("reserved", ctypes.c_uint * 16),
    ]


def _verify_vulkan_hip_zero_copy_aovs(plugin_so_path: Path) -> dict[str, object]:
    """Import all 5 Vulkan AOV buffers into ROCm HIP via OPAQUE_FD zero-copy."""
    import numpy as np

    pt_lib = ctypes.CDLL(str(plugin_so_path))
    export_fn = pt_lib.hdRadeonPathTracerExportAovFd
    export_fn.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    export_fn.restype = ctypes.c_int

    hip_path = None
    try:
        with open("/proc/self/maps", "r", encoding="utf-8") as mf:
            for line in mf:
                parts = line.strip().split()
                if parts and "libamdhip64.so" in parts[-1] and os.path.exists(parts[-1]):
                    hip_path = parts[-1]
                    break
    except OSError:
        pass
    if hip_path is None:
        try:
            import _rocm_sdk_core  # type: ignore

            cand = Path(_rocm_sdk_core.__file__).resolve().parent / "lib" / "libamdhip64.so.7"
            if cand.exists():
                hip_path = str(cand)
        except Exception:
            pass
    if hip_path is None:
        hip_path = "/opt/rocm/lib/libamdhip64.so" if os.path.exists("/opt/rocm/lib/libamdhip64.so") else "libamdhip64.so"
    hip = ctypes.CDLL(hip_path)
    hip.hipInit.argtypes = [ctypes.c_uint]
    hip.hipInit.restype = ctypes.c_int
    hip.hipSetDevice.argtypes = [ctypes.c_int]
    hip.hipSetDevice.restype = ctypes.c_int
    hip.hipImportExternalMemory.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(_HipExtMemHandleDesc)]
    hip.hipImportExternalMemory.restype = ctypes.c_int
    hip.hipExternalMemoryGetMappedBuffer.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.POINTER(_HipExtMemBufferDesc),
    ]
    hip.hipExternalMemoryGetMappedBuffer.restype = ctypes.c_int
    hip.hipDestroyExternalMemory.argtypes = [ctypes.c_void_p]
    hip.hipDestroyExternalMemory.restype = ctypes.c_int
    hip.hipFree.argtypes = [ctypes.c_void_p]
    hip.hipFree.restype = ctypes.c_int
    hip.hipMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    hip.hipMemcpy.restype = ctypes.c_int

    hip.hipInit(0)
    hip.hipSetDevice(0)

    aovs = ["color", "depth", "normal", "albedo", "ids"]
    results: dict[str, object] = {}
    all_ok = True
    for name in aovs:
        fd = ctypes.c_int(-1)
        alloc_sz = ctypes.c_uint64(0)
        data_sz = ctypes.c_uint64(0)
        w = ctypes.c_uint32(0)
        h = ctypes.c_uint32(0)
        ok = export_fn(
            name.encode("utf-8"),
            ctypes.byref(fd),
            ctypes.byref(alloc_sz),
            ctypes.byref(data_sz),
            ctypes.byref(w),
            ctypes.byref(h),
        )
        if ok != 1 or fd.value < 0 or alloc_sz.value == 0 or data_sz.value == 0:
            results[name] = {"pass": False, "error": "export_failed"}
            all_ok = False
            continue

        ext_mem = ctypes.c_void_p(0)
        hdesc = _HipExtMemHandleDesc()
        hdesc.type = 1
        hdesc.handle.fd = fd.value
        hdesc.size = alloc_sz.value
        hdesc.flags = 0
        rc_imp = hip.hipImportExternalMemory(ctypes.byref(ext_mem), ctypes.byref(hdesc))
        if rc_imp != 0 or not ext_mem.value:
            try:
                os.close(fd.value)
            except OSError:
                pass
            results[name] = {"pass": False, "error": f"hipImportExternalMemory={rc_imp}"}
            all_ok = False
            continue

        dev_ptr = ctypes.c_void_p(0)
        bdesc = _HipExtMemBufferDesc()
        bdesc.offset = 0
        bdesc.size = data_sz.value
        bdesc.flags = 0
        rc_map = hip.hipExternalMemoryGetMappedBuffer(ctypes.byref(dev_ptr), ext_mem, ctypes.byref(bdesc))
        if rc_map != 0 or not dev_ptr.value:
            hip.hipDestroyExternalMemory(ext_mem)
            results[name] = {"pass": False, "error": f"hipExternalMemoryGetMappedBuffer={rc_map}"}
            all_ok = False
            continue

        sample_bytes = int(data_sz.value)
        host_buf = (ctypes.c_ubyte * sample_bytes)()
        # hipMemcpyDeviceToHost = 2
        rc_cp = hip.hipMemcpy(ctypes.byref(host_buf), dev_ptr, sample_bytes, 2)
        hip.hipFree(dev_ptr)
        hip.hipDestroyExternalMemory(ext_mem)

        raw = np.frombuffer(host_buf, dtype=np.uint8)
        if name == "ids":
            id_vals = np.frombuffer(host_buf, dtype=np.int32)
            # Valid geometry hits have primId >= 0 (sky pixels are -1)
            nonzero = int(np.count_nonzero(id_vals >= 0))
        else:
            nonzero = int(np.count_nonzero(raw))
        aov_ok = (rc_cp == 0) and (nonzero > 0)
        results[name] = {
            "pass": aov_ok,
            "width": int(w.value),
            "height": int(h.value),
            "data_bytes": int(data_sz.value),
            "nonzero_sample_bytes": nonzero,
        }
        if not aov_ok:
            all_ok = False

    return {"all_pass": all_ok, "aovs": results}


def main() -> int:
    os.environ.setdefault("ISAAC_RADEON_PT_SPP_PER_FRAME", "4")
    os.environ.setdefault("ISAAC_RADEON_PT_MAX_SAMPLES", "16")
    os.environ.setdefault("ISAAC_RADEON_PT_DENOISE", "1")
    os.environ.setdefault("ISAAC_RADEON_PT_RESTIR_GI", "1")

    from isaacsim import SimulationApp

    width, height = 320, 240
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
    import numpy as np
    import omni.kit.viewport.utility as vp_util
    import omni.usd
    from PIL import Image
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

    carb.settings.get_settings().set("/pxr/rendermode", "HdRadeonRendererPlugin")

    tmpdir = Path(tempfile.mkdtemp(prefix="radeon-pt-v7-"))

    # Create split test textures:
    #  - emissive_split.png: left half bright green (0, 255, 0), right half black (0, 0, 0)
    #  - ao_split.png: left half dark AO (25), right half bright AO (255)
    em_arr = np.zeros((64, 64, 3), dtype=np.uint8)
    em_arr[:, :32, 1] = 255
    em_tex_path = tmpdir / "emissive_split.png"
    Image.fromarray(em_arr).save(em_tex_path)

    ao_arr = np.full((64, 64, 3), 255, dtype=np.uint8)
    ao_arr[:, :32, :] = 25
    ao_tex_path = tmpdir / "ao_split.png"
    Image.fromarray(ao_arr).save(ao_tex_path)

    def make_quad(stage, path: str, p0, p1, p2, p3, mat):
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr([Gf.Vec3f(*p0), Gf.Vec3f(*p1), Gf.Vec3f(*p2), Gf.Vec3f(*p3)])
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st.Set([Gf.Vec2f(0.0, 0.0), Gf.Vec2f(1.0, 0.0), Gf.Vec2f(1.0, 1.0), Gf.Vec2f(0.0, 1.0)])
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
        return mesh

    def make_mat(stage, path: str, diffuse=(0.7, 0.7, 0.7), roughness=0.7, emissive=None, em_tex=None, ao_tex=None):
        mat = UsdShade.Material.Define(stage, path)
        sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*diffuse))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
        if emissive is not None:
            sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive))
        if em_tex is not None:
            tex = UsdShade.Shader.Define(stage, f"{path}/EmTex")
            tex.CreateIdAttr("UsdUVTexture")
            tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(em_tex))
            tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
        if ao_tex is not None:
            tex = UsdShade.Shader.Define(stage, f"{path}/AoTex")
            tex.CreateIdAttr("UsdUVTexture")
            tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(ao_tex))
            tex.CreateOutput("r", Sdf.ValueTypeNames.Float)
            sh.CreateInput("occlusion", Sdf.ValueTypeNames.Float).ConnectToSource(tex.ConnectableAPI(), "r")
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        return mat

    def setup_stage(cam_eye, cam_target):
        omni.usd.get_context().new_stage()
        stage = omni.usd.get_context().get_stage()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        cam = UsdGeom.Camera.Define(stage, "/World/Cam")
        cam.CreateFocalLengthAttr(28.0)
        cam.CreateHorizontalApertureAttr(36.0)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 100.0))
        cam_m = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*cam_eye), Gf.Vec3d(*cam_target), Gf.Vec3d(0.0, 0.0, 1.0)).GetInverse()
        UsdGeom.Xformable(cam).AddTransformOp().Set(cam_m)
        vp = vp_util.get_active_viewport()
        vp.camera_path = "/World/Cam"
        return stage, vp

    def render_rgb(vp, frames: int = 8):
        for _ in range(frames):
            app.update()
        cap: dict[str, object] = {}

        def _cb(buf, buf_size, w, h, fmt):
            raw = _extract_bytes(buf, buf_size)
            if raw:
                cap["w"] = w
                cap["h"] = h
                cap["rgba"] = raw

        vp_util.capture_viewport_to_buffer(vp, _cb, is_hdr=False)
        for _ in range(12):
            app.update()
            if "rgba" in cap:
                break
        rgba = cap.get("rgba", b"")
        w, h = int(cap.get("w", 0)), int(cap.get("h", 0))
        return np.frombuffer(rgba, dtype=np.uint8).reshape((h, w, 4))[:, :, :3].astype(np.float32)

    report: dict[str, object] = {}

    # ── 1. Emissive texture map ──────────────────────────────────────────────
    stage, vp = setup_stage((0.0, -3.2, 1.0), (0.0, 0.0, 1.0))
    m_em = make_mat(stage, "/World/EmMat", diffuse=(0.0, 0.0, 0.0), em_tex=em_tex_path)
    make_quad(stage, "/World/EmQuad", (-1.5, 0.0, 0.0), (1.5, 0.0, 0.0), (1.5, 0.0, 2.0), (-1.5, 0.0, 2.0), m_em)
    rgb_em = render_rgb(vp, frames=6)
    left_g = float(rgb_em[60:180, 70:145, 1].mean())
    right_g = float(rgb_em[60:180, 175:250, 1].mean())
    report["emissive_texture"] = {
        "left_green": round(left_g, 2),
        "right_green": round(right_g, 2),
        "pass": left_g > 100.0 and right_g < 25.0,
    }

    # ── 2. AO texture map ────────────────────────────────────────────────────
    stage, vp = setup_stage((0.0, -3.2, 1.0), (0.0, 0.0, 1.0))
    m_ao = make_mat(stage, "/World/AoMat", diffuse=(0.8, 0.8, 0.8), roughness=0.85, ao_tex=ao_tex_path)
    make_quad(stage, "/World/AoQuad", (-1.5, 0.0, 0.0), (1.5, 0.0, 0.0), (1.5, 0.0, 2.0), (-1.5, 0.0, 2.0), m_ao)
    dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
    dome.CreateIntensityAttr(1.2)
    rgb_ao = render_rgb(vp, frames=8)
    left_luma = float(rgb_ao[60:180, 70:145].mean())
    right_luma = float(rgb_ao[60:180, 175:250].mean())
    report["ao_texture"] = {
        "left_dark_ao": round(left_luma, 2),
        "right_bright_ao": round(right_luma, 2),
        "pass": right_luma > left_luma * 1.25 and right_luma > 40.0,
    }

    # ── 3. Emissive Mesh Light NEE (zero USD lights!) ────────────────────────
    stage, vp = setup_stage((0.0, -3.6, 1.6), (0.0, 0.0, 0.0))
    m_floor = make_mat(stage, "/World/FloorMat", diffuse=(0.8, 0.8, 0.8), roughness=0.85)
    m_lamp = make_mat(stage, "/World/LampMat", diffuse=(0.0, 0.0, 0.0), emissive=(12.0, 10.0, 6.0))
    make_quad(stage, "/World/Floor", (-3.0, -3.0, 0.0), (3.0, -3.0, 0.0), (3.0, 3.0, 0.0), (-3.0, 3.0, 0.0), m_floor)
    # Overhead emissive mesh panel (out of direct camera frustum, lighting floor via NEE!)
    make_quad(stage, "/World/EmPanel", (-1.0, -1.0, 2.6), (1.0, -1.0, 2.6), (1.0, 1.0, 2.6), (-1.0, 1.0, 2.6), m_lamp)
    dome_dark = UsdLux.DomeLight.Define(stage, "/World/DarkDome")
    dome_dark.CreateIntensityAttr(0.0)
    rgb_mesh = render_rgb(vp, frames=10)
    center_rgb = rgb_mesh[110:200, 90:230]
    mesh_mean = float(center_rgb.mean())
    report["mesh_light_nee"] = {
        "floor_mean_luma": round(mesh_mean, 2),
        "warm_r_gt_b": bool(center_rgb[:, :, 0].mean() > center_rgb[:, :, 2].mean() + 8.0),
        "pass": mesh_mean > 35.0 and float(center_rgb[:, :, 0].mean()) > float(center_rgb[:, :, 2].mean()) + 8.0,
    }

    # ── 4. CylinderLight ─────────────────────────────────────────────────────
    stage, vp = setup_stage((0.0, -3.6, 1.6), (0.0, 0.0, 0.0))
    m_floor4 = make_mat(stage, "/World/FloorMat", diffuse=(0.8, 0.8, 0.8), roughness=0.8)
    make_quad(stage, "/World/Floor", (-3.0, -3.0, 0.0), (3.0, -3.0, 0.0), (3.0, 3.0, 0.0), (-3.0, 3.0, 0.0), m_floor4)
    dome_dark4 = UsdLux.DomeLight.Define(stage, "/World/DarkDome")
    dome_dark4.CreateIntensityAttr(0.0)
    cyl = UsdLux.CylinderLight.Define(stage, "/World/TubeLight")
    cyl.CreateRadiusAttr(0.08)
    cyl.CreateLengthAttr(2.4)
    cyl.CreateIntensityAttr(18.0)
    cyl.CreateColorAttr(Gf.Vec3f(0.4, 0.8, 1.0))
    UsdGeom.Xformable(cyl).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 1.8))
    rgb_cyl = render_rgb(vp, frames=10)
    cyl_patch = rgb_cyl[110:200, 90:230]
    cyl_mean = float(cyl_patch.mean())
    report["cylinder_light"] = {
        "floor_mean_luma": round(cyl_mean, 2),
        "cyan_b_gt_r": bool(cyl_patch[:, :, 2].mean() > cyl_patch[:, :, 0].mean() + 10.0),
        "pass": cyl_mean > 30.0 and float(cyl_patch[:, :, 2].mean()) > float(cyl_patch[:, :, 0].mean()) + 10.0,
    }

    # ── 5. PortalLight (window portal sampling DomeLight sky) ────────────────
    stage, vp = setup_stage((0.0, -2.4, 1.2), (0.0, 0.8, 0.8))
    m_gray = make_mat(stage, "/World/Gray", diffuse=(0.78, 0.78, 0.78), roughness=0.9)
    make_quad(stage, "/World/Floor", (-2.0, -3.0, 0.0), (2.0, -3.0, 0.0), (2.0, 2.0, 0.0), (-2.0, 2.0, 0.0), m_gray)
    make_quad(stage, "/World/Ceil", (-2.0, -3.0, 2.5), (-2.0, 2.0, 2.5), (2.0, 2.0, 2.5), (2.0, -3.0, 2.5), m_gray)
    make_quad(stage, "/World/Back", (-2.0, 2.0, 0.0), (2.0, 2.0, 0.0), (2.0, 2.0, 2.5), (-2.0, 2.0, 2.5), m_gray)
    make_quad(stage, "/World/LeftWall", (-2.0, -3.0, 0.0), (-2.0, 2.0, 0.0), (-2.0, 2.0, 2.5), (-2.0, -3.0, 2.5), m_gray)
    dome5 = UsdLux.DomeLight.Define(stage, "/World/SkyDome")
    dome5.CreateIntensityAttr(2.5)
    dome5.CreateColorAttr(Gf.Vec3f(1.0, 0.96, 0.90))
    portal = UsdLux.PortalLight.Define(stage, "/World/WindowPortal")
    portal.CreateWidthAttr(2.0)
    portal.CreateHeightAttr(1.4)
    UsdGeom.Xformable(portal).AddTranslateOp().Set(Gf.Vec3d(2.0, 0.0, 1.3))
    UsdGeom.Xformable(portal).AddRotateYOp().Set(-90.0)
    rgb_portal = render_rgb(vp, frames=10)
    portal_luma = float(rgb_portal[150:220, 80:240].mean())
    report["portal_light"] = {
        "interior_floor_luma": round(portal_luma, 2),
        "finite": bool(np.isfinite(rgb_portal).all()),
        "pass": portal_luma > 35.0 and bool(np.isfinite(rgb_portal).all()),
    }

    # ── 6. ReSTIR-GI indirect bounce (neutral floor lit ONLY via red bounce) ─
    stage, vp = setup_stage((0.0, -3.2, 0.9), (0.0, 0.0, 0.2))
    m_gray6 = make_mat(stage, "/World/Gray", diffuse=(0.82, 0.82, 0.82), roughness=0.92)
    m_red6 = make_mat(stage, "/World/RedWall", diffuse=(0.95, 0.04, 0.03), roughness=0.92)
    m_baffle = make_mat(stage, "/World/Baffle", diffuse=(0.0, 0.0, 0.0), roughness=1.0)
    make_quad(stage, "/World/Floor", (-2.5, -3.5, 0.0), (2.5, -3.5, 0.0), (2.5, 2.5, 0.0), (-2.5, 2.5, 0.0), m_gray6)
    make_quad(stage, "/World/BackRed", (-2.5, 1.8, 0.0), (2.5, 1.8, 0.0), (2.5, 1.8, 3.0), (-2.5, 1.8, 3.0), m_red6)
    # Opaque baffle behind the light blocks 100% of direct light to the foreground floor (y < 0.5)
    make_quad(stage, "/World/Baffle", (-2.5, 0.95, 0.0), (2.5, 0.95, 0.0), (2.5, 0.95, 1.35), (-2.5, 0.95, 1.35), m_baffle)
    dome6 = UsdLux.DomeLight.Define(stage, "/World/DarkDome")
    dome6.CreateIntensityAttr(0.0)
    # Light tucked behind baffle (y=1.35, z=0.6) illuminating upper BackRed wall -> indirect red bounce onto foreground floor!
    sph = UsdLux.SphereLight.Define(stage, "/World/HiddenBounceLight")
    sph.CreateRadiusAttr(0.25)
    sph.CreateIntensityAttr(65.0)
    sph.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
    UsdGeom.Xformable(sph).AddTranslateOp().Set(Gf.Vec3d(0.0, 1.35, 0.65))
    rgb_gi = render_rgb(vp, frames=14)
    floor_patch = rgb_gi[175:230, 80:240]
    gi_luma = float(floor_patch.mean())
    red_bleed = float(floor_patch[:, :, 0].mean() - floor_patch[:, :, 2].mean())
    report["restir_gi"] = {
        "indirect_floor_luma": round(gi_luma, 2),
        "indirect_red_bleed": round(red_bleed, 2),
        "finite": bool(np.isfinite(rgb_gi).all()),
        "pass": gi_luma > 12.0 and red_bleed > 12.0 and bool(np.isfinite(rgb_gi).all()),
    }

    # ── 6. Vulkan -> HIP Zero-Copy AOV Export ────────────────────────────────
    repo_root = Path(__file__).resolve().parent.parent
    plugin_so = repo_root / "build" / "hd-radeon-pathtracer" / "plugin" / "libhdRadeonPathTracer.so"
    report["vulkan_hip_zero_copy_aovs"] = _verify_vulkan_hip_zero_copy_aovs(plugin_so)

    all_pass = all(bool(v.get("pass", v.get("all_pass", False))) for v in report.values())
    out = {"all_pass": all_pass, "checks": report}
    print("RADEON_PATHTRACER_V7=" + json.dumps(out, sort_keys=True))
    app.close()
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
