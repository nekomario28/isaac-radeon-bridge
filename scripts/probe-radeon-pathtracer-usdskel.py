#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Live RX 7800 XT UsdSkel skinning verification for HdRadeonPathTracer.

Run via: ./python.sh scripts/probe-radeon-pathtracer-usdskel.py
Builds a 2-bone UsdSkel.Skeleton + UsdSkel.Animation + skinned UsdGeom.Mesh
(vertical bar bent 75 degrees by the elbow joint between frame 0 and frame 10)
and verifies that HdRadeonRendererPlugin evaluates HdExtComputation skinning
and updates the ray-traced BLAS geometry live on AMD Radeon.
"""

from __future__ import annotations

import ctypes
import json
import math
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


def _build_skinned_bar_stage(stage) -> None:
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade, UsdSkel, Vt

    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetStartTimeCode(0.0)
    stage.SetEndTimeCode(10.0)
    stage.SetFramesPerSecond(24.0)
    stage.SetTimeCodesPerSecond(24.0)

    # Neutral dark floor + lighting
    floor = UsdGeom.Mesh.Define(stage, "/World/Floor")
    floor.CreatePointsAttr([Gf.Vec3f(-5, -5, 0), Gf.Vec3f(5, -5, 0), Gf.Vec3f(5, 5, 0), Gf.Vec3f(-5, 5, 0)])
    floor.CreateFaceVertexCountsAttr([4])
    floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    floor_mat = UsdShade.Material.Define(stage, "/World/Looks/Floor")
    fsh = UsdShade.Shader.Define(stage, "/World/Looks/Floor/Shader")
    fsh.CreateIdAttr("UsdPreviewSurface")
    fsh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.18, 0.20, 0.24))
    fsh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.75)
    floor_mat.CreateSurfaceOutput().ConnectToSource(fsh.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(floor_mat)

    sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
    sun.CreateIntensityAttr(3.0)
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(45.0, -25.0, 0.0))
    dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
    dome.CreateIntensityAttr(0.35)

    # SkelRoot -> Skeleton + Animation + Skinned Mesh
    skel_root = UsdSkel.Root.Define(stage, "/World/SkelRoot")
    skel = UsdSkel.Skeleton.Define(stage, "/World/SkelRoot/Skel")
    joints = Vt.TokenArray(["Root", "Root/Elbow"])
    skel.CreateJointsAttr(joints)

    bind_root = Gf.Matrix4d(1.0)
    bind_elbow = Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(0.0, 0.0, 0.6))
    skel.CreateBindTransformsAttr(Vt.Matrix4dArray([bind_root, bind_elbow]))
    skel.CreateRestTransformsAttr(Vt.Matrix4dArray([bind_root, bind_elbow]))

    anim = UsdSkel.Animation.Define(stage, "/World/SkelRoot/Anim")
    anim.CreateJointsAttr(joints)
    translations = Vt.Vec3fArray([Gf.Vec3f(0.0, 0.0, 0.0), Gf.Vec3f(0.0, 0.0, 0.6)])
    scales = Vt.Vec3hArray([Gf.Vec3h(1.0, 1.0, 1.0), Gf.Vec3h(1.0, 1.0, 1.0)])
    rot_ident = Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0))
    # Bend +75 deg around +Y (tilts +Z tip toward +X, clearly right in camera view)
    ang = math.radians(75.0)
    rot_bent = Gf.Quatf(math.cos(ang * 0.5), Gf.Vec3f(0.0, math.sin(ang * 0.5), 0.0))

    t_attr = anim.CreateTranslationsAttr()
    r_attr = anim.CreateRotationsAttr()
    s_attr = anim.CreateScalesAttr()
    t_attr.Set(translations, 0.0)
    t_attr.Set(translations, 10.0)
    r_attr.Set(Vt.QuatfArray([rot_ident, rot_ident]), 0.0)
    r_attr.Set(Vt.QuatfArray([rot_ident, rot_bent]), 10.0)
    s_attr.Set(scales, 0.0)
    s_attr.Set(scales, 10.0)

    skel_bind_root = UsdSkel.BindingAPI.Apply(skel.GetPrim())
    skel_bind_root.CreateAnimationSourceRel().SetTargets([anim.GetPath()])

    # 3-ring rectangular bar mesh (z=0.05, z=0.60, z=1.35), half-width=0.14
    hw = 0.14
    z_rings = [0.05, 0.60, 1.35]
    pts = []
    for z in z_rings:
        pts.extend([
            Gf.Vec3f(-hw, -hw, z),
            Gf.Vec3f(hw, -hw, z),
            Gf.Vec3f(hw, hw, z),
            Gf.Vec3f(-hw, hw, z),
        ])
    counts = []
    indices = []
    # Side quads between ring 0-1 and ring 1-2
    for ring in range(2):
        b0 = ring * 4
        b1 = (ring + 1) * 4
        for s in range(4):
            sn = (s + 1) % 4
            counts.append(4)
            indices.extend([b0 + s, b0 + sn, b1 + sn, b1 + s])
    # Bottom & top caps
    counts.extend([4, 4])
    indices.extend([0, 3, 2, 1, 8, 9, 10, 11])

    mesh = UsdGeom.Mesh.Define(stage, "/World/SkelRoot/SkinnedBar")
    mesh.CreatePointsAttr(Vt.Vec3fArray(pts))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(counts))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(indices))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)

    binding = UsdSkel.BindingAPI.Apply(mesh.GetPrim())
    binding.CreateSkeletonRel().SetTargets([skel.GetPath()])
    binding.CreateGeomBindTransformAttr(Gf.Matrix4d(1.0))

    # Ring 0 -> Root (0), Ring 1 -> 50/50, Ring 2 -> Elbow (1)
    j_indices = Vt.IntArray([
        0, 1, 0, 1, 0, 1, 0, 1,
        0, 1, 0, 1, 0, 1, 0, 1,
        0, 1, 0, 1, 0, 1, 0, 1,
    ])
    j_weights = Vt.FloatArray([
        1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0,
        0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5,
        0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0,
    ])
    binding.CreateJointIndicesPrimvar(False, 2).Set(j_indices)
    binding.CreateJointWeightsPrimvar(False, 2).Set(j_weights)

    red_mat = UsdShade.Material.Define(stage, "/World/Looks/RedBar")
    rsh = UsdShade.Shader.Define(stage, "/World/Looks/RedBar/Shader")
    rsh.CreateIdAttr("UsdPreviewSurface")
    rsh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.92, 0.08, 0.08))
    rsh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.35)
    red_mat.CreateSurfaceOutput().ConnectToSource(rsh.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(red_mat)

    # Camera looking from -Y toward +Y so +X is right and +Z is up
    cam = UsdGeom.Camera.Define(stage, "/World/Cam")
    cam.CreateFocalLengthAttr(24.0)
    view_m = Gf.Matrix4d().SetLookAt(Gf.Vec3d(0.25, -3.2, 0.85), Gf.Vec3d(0.25, 0.0, 0.72), Gf.Vec3d(0.0, 0.0, 1.0))
    cam.AddTransformOp().Set(view_m.GetInverse())
    _ = skel_root


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--no-fsd", action="store_true", help="Disable Fabric Scene Delegate to test native C++ HdExtComputation")
    args, _ = parser.parse_known_args()

    from isaacsim import SimulationApp

    extra_args = [
        "--/renderer/enabled=pxr",
        "--/renderer/active=pxr",
        "--/pxr/rendermode=HdRadeonRendererPlugin",
    ]
    if args.no_fsd:
        extra_args.append("--/app/useFabricSceneDelegate=false")

    app = SimulationApp(
        {
            "headless": True,
            "width": 320,
            "height": 180,
            "renderer": "pxr",
            "extra_args": extra_args,
        }
    )
    report: dict[str, object] = {
        "mode": "usd_imaging_extcomp" if args.no_fsd else "fabric_scene_delegate",
        "usdskel_pass": False,
    }

    try:
        import carb.settings
        import numpy as np
        import omni.kit.viewport.utility as vp_util
        import omni.timeline
        import omni.usd
        from omni.kit.widget.viewport.capture import ByteCapture

        carb.settings.get_settings().set("/pxr/rendermode", "HdRadeonRendererPlugin")

        usd_ctx = omni.usd.get_context()
        usd_ctx.new_stage()
        stage = usd_ctx.get_stage()
        _build_skinned_bar_stage(stage)

        vp = vp_util.get_active_viewport()
        vp.resolution = (320, 180)
        vp.camera_path = "/World/Cam"

        timeline = omni.timeline.get_timeline_interface()
        timeline.set_start_time(0.0)
        timeline.set_end_time(10.0 / 24.0)

        def capture_at_frame(frame_idx: float) -> np.ndarray:
            timeline.set_current_time(frame_idx / 24.0)
            for _ in range(10):
                app.update()
            box: dict[str, object] = {}

            def _cb(buf, buf_size, width, height, fmt):
                del fmt
                raw = _extract_bytes(buf, int(buf_size))
                if len(raw) == int(width) * int(height) * 4:
                    box["rgba"] = np.frombuffer(raw, dtype=np.uint8).reshape(int(height), int(width), 4).copy()

            vp.schedule_capture(ByteCapture(_cb, aov_name="LdrColor"))
            for _ in range(8):
                app.update()
                if "rgba" in box:
                    break
            assert "rgba" in box, f"Capture failed at frame {frame_idx}"
            return box["rgba"]

        img_rest = capture_at_frame(0.0)
        img_bent = capture_at_frame(10.0)

        def red_stats(rgba: np.ndarray) -> dict[str, float]:
            r = rgba[..., 0].astype(np.float32)
            g = rgba[..., 1].astype(np.float32)
            b = rgba[..., 2].astype(np.float32)
            mask = (r > g + 30.0) & (r > b + 20.0)
            ys, xs = np.nonzero(mask)
            if xs.size == 0:
                return {"count": 0, "mean_x": -1.0, "mean_y": -1.0, "right_half_count": 0}
            return {
                "count": int(xs.size),
                "mean_x": float(np.mean(xs)),
                "mean_y": float(np.mean(ys)),
                "right_half_count": int(np.sum(xs > (rgba.shape[1] * 0.52))),
            }

        s_rest = red_stats(img_rest)
        s_bent = red_stats(img_bent)
        mean_abs_diff = float(np.mean(np.abs(img_bent[..., :3].astype(np.float32) - img_rest[..., :3].astype(np.float32))))
        dx = s_bent["mean_x"] - s_rest["mean_x"]

        report["rest"] = s_rest
        report["bent"] = s_bent
        report["centroid_dx_px"] = round(dx, 2)
        report["mean_abs_rgb_diff"] = round(mean_abs_diff, 3)
        report["usdskel_pass"] = bool(
            s_rest["count"] > 400
            and s_bent["count"] > 400
            and dx > 12.0
            and s_bent["right_half_count"] > s_rest["right_half_count"] + 200
        )
    except Exception as exc:
        report["error"] = repr(exc)
    finally:
        print("RADEON_PATHTRACER_USDSKEL_PROBE=" + json.dumps(report, sort_keys=True), flush=True)
        app.close()

    return 0 if report.get("usdskel_pass") else 1


if __name__ == "__main__":
    sys.exit(main())
