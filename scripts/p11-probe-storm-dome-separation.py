#!/usr/bin/env python3
"""Measure Storm DomeLight illumination and camera-background behavior separately.

This is a post-texture/backdrop preparation probe.  It uses a deterministic
2:1 LDR lat-long PNG as a file-backed environment control.  Four framebuffer
captures separate two questions:

1. Does enabling the DomeLight change illumination on matte geometry?
2. With scene geometry hidden, does enabling the DomeLight change camera-visible
   background pixels?

A successful run means the measurement completed.  The two renderer behaviors
are reported independently and neither implies HDR dynamic-range support.
"""
from __future__ import annotations

import asyncio
import binascii
import json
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
from omni.kit.viewport.utility import (
    capture_viewport_to_file,
    get_active_viewport,
    next_viewport_frame_async,
)
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

from experiments.sensory_lite.png_lite import _CHANNELS, _unfilter, inspect_png


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    return (
        struct.pack(">I", len(payload))
        + kind
        + payload
        + struct.pack(">I", binascii.crc32(kind + payload) & 0xFFFFFFFF)
    )


def write_latlong_control(path: Path, width: int = 128, height: int = 64) -> None:
    if width != 2 * height:
        raise ValueError("lat-long control must be 2:1")
    colors = (
        (255, 95, 20),
        (25, 235, 225),
        (245, 245, 245),
        (30, 65, 250),
    )
    rows = bytearray()
    for y in range(height):
        rows.append(0)
        for x in range(width):
            band = min(3, (x * 4) // width)
            r, g, b = colors[band]
            # Keep a latitude cue without making any band dark.
            scale_num = 7 + (3 * (height - 1 - abs(2 * y - (height - 1)))) // max(1, height - 1)
            rows.extend((r * scale_num // 10, g * scale_num // 10, b * scale_num // 10))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    data = b"\x89PNG\r\n\x1a\n"
    data += _png_chunk(b"IHDR", ihdr)
    data += _png_chunk(b"IDAT", zlib.compress(bytes(rows), 9))
    data += _png_chunk(b"IEND", b"")
    path.write_bytes(data)


def decode_png_rgb(path: Path) -> tuple[int, int, int, bytes]:
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    pos = 8
    ihdr = None
    idat: list[bytes] = []
    while pos + 12 <= len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        kind = data[pos + 4:pos + 8]
        payload = data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if kind == b"IHDR":
            ihdr = payload
        elif kind == b"IDAT":
            idat.append(payload)
        elif kind == b"IEND":
            break
    if ihdr is None or not idat:
        raise ValueError("incomplete PNG")
    width, height, bit_depth, color_type, compression, filtering, interlace = struct.unpack(
        ">IIBBBBB", ihdr
    )
    if bit_depth != 8 or color_type not in _CHANNELS or compression or filtering or interlace:
        raise ValueError(f"unsupported PNG format depth={bit_depth} color={color_type}")
    channels = _CHANNELS[color_type]
    pixels = _unfilter(zlib.decompress(b"".join(idat)), width, height, channels)
    return width, height, color_type, pixels


def _rgb_at(pixels: bytes, color_type: int, index: int) -> tuple[int, int, int]:
    channels = _CHANNELS[color_type]
    off = index * channels
    if color_type in (0, 4):
        value = pixels[off]
        return value, value, value
    return tuple(int(x) for x in pixels[off:off + 3])


def mean_luma(path: Path, center_fraction: float = 1.0) -> float:
    width, height, color_type, pixels = decode_png_rgb(path)
    fraction = max(0.05, min(1.0, center_fraction))
    x0 = int(width * (1.0 - fraction) * 0.5)
    x1 = width - x0
    y0 = int(height * (1.0 - fraction) * 0.5)
    y1 = height - y0
    total = 0.0
    count = 0
    for y in range(y0, y1):
        for x in range(x0, x1):
            r, g, b = _rgb_at(pixels, color_type, y * width + x)
            total += 0.2126 * r + 0.7152 * g + 0.0722 * b
            count += 1
    return total / count if count else 0.0


def mean_abs_rgb_delta(a: Path, b: Path) -> float:
    wa, ha, cta, pa = decode_png_rgb(a)
    wb, hb, ctb, pb = decode_png_rgb(b)
    if (wa, ha) != (wb, hb):
        raise ValueError("capture dimensions differ")
    total = 0
    for index in range(wa * ha):
        ra, ga, ba = _rgb_at(pa, cta, index)
        rb, gb, bb = _rgb_at(pb, ctb, index)
        total += abs(ra - rb) + abs(ga - gb) + abs(ba - bb)
    return total / max(1, wa * ha * 3)


async def wait_ready(app, timeout_s: float = 45.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if app.is_app_ready():
            return True
        await app.next_update_async()
    return bool(app.is_app_ready())


async def wait_viewport(app, timeout_s: float = 25.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        viewport = get_active_viewport()
        if viewport is not None:
            return viewport
        await app.next_update_async()
    return get_active_viewport()


def bind_surface(prim, material: UsdShade.Material, surface: UsdShade.Shader) -> None:
    if not material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface"):
        raise RuntimeError(f"failed to connect {material.GetPath()} surface")
    api = UsdShade.MaterialBindingAPI.Apply(prim)
    if not api or not api.Bind(material):
        raise RuntimeError(f"failed to bind {material.GetPath()} to {prim.GetPath()}")


def preview_material(stage, path: str, color: Gf.Vec3f):
    material = UsdShade.Material.Define(stage, path)
    surface = UsdShade.Shader.Define(stage, path + "/PreviewSurface")
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color)
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    return material, surface


def author_scene(stage, environment: Path):
    UsdGeom.Xform.Define(stage, "/World")

    sphere = UsdGeom.Sphere.Define(stage, "/World/ProbeSphere")
    sphere.CreateRadiusAttr(1.5)
    sphere_mat, sphere_surface = preview_material(
        stage, "/World/Materials/Sphere", Gf.Vec3f(0.82, 0.82, 0.82)
    )
    bind_surface(sphere.GetPrim(), sphere_mat, sphere_surface)

    backdrop = UsdGeom.Mesh.Define(stage, "/World/Backdrop")
    backdrop.CreatePointsAttr([
        Gf.Vec3f(-6.0, -4.0, -2.0), Gf.Vec3f(6.0, -4.0, -2.0),
        Gf.Vec3f(6.0, 4.0, -2.0), Gf.Vec3f(-6.0, 4.0, -2.0),
    ])
    backdrop.CreateFaceVertexCountsAttr([4])
    backdrop.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    backdrop.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    back_mat, back_surface = preview_material(
        stage, "/World/Materials/Backdrop", Gf.Vec3f(0.0, 0.0, 0.0)
    )
    bind_surface(backdrop.GetPrim(), back_mat, back_surface)

    dome = UsdLux.DomeLight.Define(stage, "/World/Environment")
    dome.CreateTextureFileAttr(Sdf.AssetPath(str(environment)))
    dome.CreateTextureFormatAttr().Set("latlong")
    dome.CreateIntensityAttr(0.0)
    dome.CreateExposureAttr(0.0)

    camera = UsdGeom.Camera.Define(stage, "/World/Camera")
    camera.CreateProjectionAttr().Set(UsdGeom.Tokens.perspective)
    camera.CreateFocalLengthAttr(48.0)
    camera.CreateHorizontalApertureAttr(36.0)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.1, 1000.0))
    camera.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 8.0))
    return sphere, backdrop, dome, camera


async def capture(viewport, path: Path) -> dict[str, object]:
    path.unlink(missing_ok=True)
    await asyncio.wait_for(next_viewport_frame_async(viewport, n_frames=8), timeout=30.0)
    result = capture_viewport_to_file(viewport, file_path=str(path), is_hdr=False)
    await asyncio.wait_for(result.wait_for_result(completion_frames=30), timeout=40.0)
    info = inspect_png(path)
    return {
        "path": str(path),
        "bytes": info["bytes"],
        "width": info["width"],
        "height": info["height"],
        "non_uniform": info["non_uniform"],
        "sample_unique_rgb": info["sample_unique_rgb"],
    }


async def main() -> None:
    app = omni.kit.app.get_app()
    ready = await wait_ready(app)
    settings = carb.settings.get_settings()
    out: dict[str, object] = {
        "claim_scope": "P11_DOME_SEPARATED_LDR_CONTROL",
        "app_ready": ready,
        "renderer_enabled": settings.get("/renderer/enabled"),
        "pxr_rendermode": settings.get("/pxr/rendermode"),
        "renderer_is_pxr": "pxr" in str(settings.get("/renderer/enabled")).lower(),
        "storm_selected": str(settings.get("/pxr/rendermode")) == "HdStormRendererPlugin",
        "file_backed_dome_control": False,
        "illumination_measurement_complete": False,
        "camera_background_measurement_complete": False,
        "dome_illumination_observed": False,
        "dome_camera_background_observed": False,
        "hdr_dynamic_range_proven": False,
        "real_hdri_asset_proven": False,
    }

    root = Path(os.environ.get(
        "ISAAC_RADEON_P11_DOME_OUT_DIR",
        str(Path.home() / ".cache" / "isaac-radeon-p11-dome"),
    ))
    root.mkdir(parents=True, exist_ok=True)
    environment = root / "latlong-control.png"
    write_latlong_control(environment)

    try:
        ctx = omni.usd.get_context()
        created, err = await ctx.new_stage_async()
        if not created:
            raise RuntimeError(f"new_stage_async failed: {err}")
        stage = ctx.get_stage()
        if stage is None:
            raise RuntimeError("new stage returned no UsdStage")
        sphere, backdrop, dome, _camera = author_scene(stage, environment.resolve())
        out["file_backed_dome_control"] = bool(
            dome.GetTextureFileAttr().Get().path == str(environment.resolve())
            and str(dome.GetTextureFormatAttr().Get()) == "latlong"
        )
    except Exception as exc:
        out["scene_error"] = f"{type(exc).__name__}: {exc}"
        print("P11_DOME_SEPARATION=" + json.dumps(out, default=str, sort_keys=True), flush=True)
        app.post_uncancellable_quit(2)
        return

    viewport = await wait_viewport(app)
    out["viewport_active"] = viewport is not None
    if viewport is None:
        print("P11_DOME_SEPARATION=" + json.dumps(out, default=str, sort_keys=True), flush=True)
        app.post_uncancellable_quit(2)
        return

    try:
        viewport.camera_path = "/World/Camera"
        out["camera_selected"] = str(viewport.camera_path) == "/World/Camera"

        dome.GetIntensityAttr().Set(0.0)
        object_off = root / "object-dome-off.png"
        out["object_dome_off"] = await capture(viewport, object_off)

        dome.GetIntensityAttr().Set(3000.0)
        object_on = root / "object-dome-on.png"
        out["object_dome_on"] = await capture(viewport, object_on)

        off_luma = mean_luma(object_off, center_fraction=0.42)
        on_luma = mean_luma(object_on, center_fraction=0.42)
        out["object_center_luma_off"] = off_luma
        out["object_center_luma_on"] = on_luma
        out["object_center_luma_delta"] = on_luma - off_luma
        out["illumination_measurement_complete"] = True
        out["dome_illumination_observed"] = bool(
            on_luma - off_luma >= 8.0 and on_luma >= off_luma * 1.12 + 2.0
        )

        UsdGeom.Imageable(sphere.GetPrim()).MakeInvisible()
        UsdGeom.Imageable(backdrop.GetPrim()).MakeInvisible()
        dome.GetIntensityAttr().Set(0.0)
        background_off = root / "background-dome-off.png"
        out["background_dome_off"] = await capture(viewport, background_off)

        dome.GetIntensityAttr().Set(3000.0)
        background_on = root / "background-dome-on.png"
        out["background_dome_on"] = await capture(viewport, background_on)

        bg_delta = mean_abs_rgb_delta(background_off, background_on)
        out["background_mean_abs_rgb_delta"] = bg_delta
        out["camera_background_measurement_complete"] = True
        out["dome_camera_background_observed"] = bool(
            bg_delta >= 5.0 and bool(out["background_dome_on"]["non_uniform"])
        )
    except Exception as exc:
        out["capture_error"] = f"{type(exc).__name__}: {exc}"

    evidence_complete = bool(
        out.get("app_ready")
        and out.get("renderer_is_pxr")
        and out.get("storm_selected")
        and out.get("file_backed_dome_control")
        and out.get("camera_selected")
        and out.get("illumination_measurement_complete")
        and out.get("camera_background_measurement_complete")
    )
    out["evidence_complete"] = evidence_complete
    out["classification"] = (
        "PASS_P11_DOME_SEPARATION_EVIDENCE"
        if evidence_complete else "FAIL_P11_DOME_SEPARATION_EVIDENCE"
    )
    print("P11_DOME_SEPARATION=" + json.dumps(out, default=str, sort_keys=True), flush=True)
    print(
        "P11_DOME_ILLUMINATION=" + ("OBSERVED" if out["dome_illumination_observed"] else "NOT_OBSERVED"),
        flush=True,
    )
    print(
        "P11_DOME_CAMERA_BACKGROUND=" + (
            "OBSERVED" if out["dome_camera_background_observed"] else "NOT_OBSERVED"
        ),
        flush=True,
    )
    app.post_uncancellable_quit(0 if evidence_complete else 3)


asyncio.ensure_future(main())
