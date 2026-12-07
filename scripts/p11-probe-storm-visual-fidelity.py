#!/usr/bin/env python3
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


def write_checker_png(path: Path, width: int = 64, height: int = 64) -> None:
    """Write a dependency-free magenta/cyan checker used as real file texture input."""
    rows = bytearray()
    for y in range(height):
        rows.append(0)
        for x in range(width):
            on = ((x // 8) + (y // 8)) & 1
            rows.extend((245, 35, 220) if on else (25, 225, 235))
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
    if bit_depth != 8 or color_type not in _CHANNELS or compression or filtering or interlace:
        raise ValueError(f"unsupported PNG format depth={bit_depth} color={color_type}")
    channels = _CHANNELS[color_type]
    pixels = _unfilter(zlib.decompress(b"".join(idat)), width, height, channels)
    return width, height, color_type, pixels


def color_family_counts(path: Path) -> dict[str, int | float]:
    width, height, color_type, pixels = decode_png_rgb(path)
    channels = _CHANNELS[color_type]
    count = width * height
    step = max(1, count // 16384)
    sampled = magenta = cyan = backdrop = 0
    for i in range(0, count, step):
        off = i * channels
        if color_type in (0, 4):
            r = g = b = pixels[off]
        else:
            r, g, b = pixels[off : off + 3]
        sampled += 1
        if r >= 105 and b >= 105 and g * 4 <= min(r, b) * 3:
            magenta += 1
        if g >= 105 and b >= 105 and r * 4 <= min(g, b) * 3:
            cyan += 1
        if r >= 105 and g >= 85 and b * 4 <= min(r, g) * 3:
            backdrop += 1
    return {
        "sampled_pixels": sampled,
        "magenta_pixels": magenta,
        "cyan_pixels": cyan,
        "backdrop_pixels": backdrop,
        "magenta_ratio": magenta / sampled if sampled else 0.0,
        "cyan_ratio": cyan / sampled if sampled else 0.0,
        "backdrop_ratio": backdrop / sampled if sampled else 0.0,
    }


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
        vp = get_active_viewport()
        if vp is not None:
            return vp
        await app.next_update_async()
    return get_active_viewport()


def make_mesh(stage, path: str, points, z: float, extent_x: float, extent_y: float):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(
        [
            Gf.Vec3f(-extent_x, -extent_y, z),
            Gf.Vec3f(extent_x, -extent_y, z),
            Gf.Vec3f(extent_x, extent_y, z),
            Gf.Vec3f(-extent_x, extent_y, z),
        ]
    )
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    return mesh


def bind_preview_surface(mesh, material: UsdShade.Material, surface: UsdShade.Shader) -> None:
    if not material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface"):
        raise RuntimeError(f"failed to connect surface output for {material.GetPath()}")
    binding_api = UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
    if not binding_api or not binding_api.Bind(material):
        raise RuntimeError(f"failed to bind {material.GetPath()} to {mesh.GetPath()}")


def author_visual_scene(stage, checker_path: Path) -> dict[str, object]:
    UsdGeom.Xform.Define(stage, "/World")

    backdrop = make_mesh(stage, "/World/Backdrop", [], -0.35, 5.2, 3.1)
    backdrop_mat = UsdShade.Material.Define(stage, "/World/Materials/Backdrop")
    backdrop_surface = UsdShade.Shader.Define(stage, "/World/Materials/Backdrop/PreviewSurface")
    backdrop_surface.CreateIdAttr("UsdPreviewSurface")
    backdrop_surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.82, 0.58, 0.08))
    backdrop_surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    bind_preview_surface(backdrop, backdrop_mat, backdrop_surface)

    quad = make_mesh(stage, "/World/TexturedQuad", [], 0.0, 2.7, 1.75)
    st = UsdGeom.PrimvarsAPI(quad).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
    )
    st.Set([Gf.Vec2f(0.0, 0.0), Gf.Vec2f(1.0, 0.0), Gf.Vec2f(1.0, 1.0), Gf.Vec2f(0.0, 1.0)])

    mat = UsdShade.Material.Define(stage, "/World/Materials/Checker")
    surface = UsdShade.Shader.Define(stage, "/World/Materials/Checker/PreviewSurface")
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)

    reader = UsdShade.Shader.Define(stage, "/World/Materials/Checker/PrimvarReader")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

    texture = UsdShade.Shader.Define(stage, "/World/Materials/Checker/Texture")
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(checker_path)))
    texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
    texture.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    texture.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
    texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(texture.ConnectableAPI(), "rgb")
    surface.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(texture.ConnectableAPI(), "rgb")
    bind_preview_surface(quad, mat, surface)

    light = UsdLux.DistantLight.Define(stage, "/World/KeyLight")
    light.CreateIntensityAttr(1800.0)
    light.AddRotateXYZOp().Set(Gf.Vec3f(-20.0, 15.0, 0.0))

    camera = UsdGeom.Camera.Define(stage, "/World/Camera")
    camera.CreateProjectionAttr().Set(UsdGeom.Tokens.perspective)
    camera.CreateFocalLengthAttr(48.0)
    camera.CreateHorizontalApertureAttr(36.0)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.1, 1000.0))
    camera.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 9.0))

    return {
        "checker_texture": str(checker_path),
        "checker_prim": "/World/TexturedQuad",
        "backdrop_prim": "/World/Backdrop",
        "camera_prim": "/World/Camera",
    }


async def main() -> None:
    app = omni.kit.app.get_app()
    ready = await wait_ready(app)
    settings = carb.settings.get_settings()
    out: dict[str, object] = {
        "app_ready": ready,
        "renderer_enabled": settings.get("/renderer/enabled"),
        "pxr_rendermode": settings.get("/pxr/rendermode"),
    }
    out["renderer_is_pxr"] = "pxr" in str(out["renderer_enabled"]).lower()
    out["storm_selected"] = str(out["pxr_rendermode"]) == "HdStormRendererPlugin"

    target = Path(
        os.environ.get(
            "ISAAC_RADEON_CAPTURE_PATH",
            str(Path.home() / ".cache" / "isaac-radeon-p11-visual.png"),
        )
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.unlink(missing_ok=True)
    checker = target.with_name(target.stem + "-checker.png")
    write_checker_png(checker)

    try:
        ctx = omni.usd.get_context()
        created, err = await ctx.new_stage_async()
        if not created:
            raise RuntimeError(f"new_stage_async failed: {err}")
        stage = ctx.get_stage()
        if stage is None:
            raise RuntimeError("new stage returned no UsdStage")
        out.update(author_visual_scene(stage, checker.resolve()))
        out["scene_authored"] = True
    except Exception as exc:
        out["scene_authored"] = False
        out["scene_error"] = f"{type(exc).__name__}: {exc}"

    vp = await wait_viewport(app)
    out["viewport_active"] = vp is not None
    if vp is None:
        print("P11_VISUAL_PROBE=" + json.dumps(out, ensure_ascii=False, default=str), flush=True)
        app.post_uncancellable_quit(2)
        return

    try:
        vp.camera_path = "/World/Camera"
        out["camera_selected"] = str(vp.camera_path) == "/World/Camera"
    except Exception as exc:
        out["camera_selected"] = False
        out["camera_error"] = f"{type(exc).__name__}: {exc}"

    try:
        resolution = tuple(int(x) for x in vp.resolution)
        out["resolution"] = list(resolution)
    except Exception:
        resolution = None

    try:
        await asyncio.wait_for(next_viewport_frame_async(vp, n_frames=8), timeout=30.0)
        cap = capture_viewport_to_file(vp, file_path=str(target), is_hdr=False)
        await asyncio.wait_for(cap.wait_for_result(completion_frames=30), timeout=40.0)
        png = inspect_png(target)
        families = color_family_counts(target)
        out.update(
            {
                "capture_exists": True,
                "capture_png_valid": True,
                "capture_bytes": png["bytes"],
                "capture_width": png["width"],
                "capture_height": png["height"],
                "capture_non_uniform": png["non_uniform"],
                **families,
            }
        )
        if resolution:
            out["capture_matches_viewport_resolution"] = (
                png["width"] == resolution[0] and png["height"] == resolution[1]
            )
    except Exception as exc:
        out.update(
            {
                "capture_exists": target.exists(),
                "capture_png_valid": False,
                "capture_error": f"{type(exc).__name__}: {exc}",
            }
        )

    texture_visible = out.get("magenta_pixels", 0) >= 12 and out.get("cyan_pixels", 0) >= 12
    backdrop_visible = out.get("backdrop_pixels", 0) >= 12
    out["texture_visible"] = texture_visible
    out["backdrop_visible"] = backdrop_visible

    ok = (
        ready
        and bool(out.get("renderer_is_pxr"))
        and bool(out.get("storm_selected"))
        and bool(out.get("scene_authored"))
        and bool(out.get("camera_selected"))
        and bool(out.get("capture_png_valid"))
        and bool(out.get("capture_non_uniform"))
        and texture_visible
        and backdrop_visible
    )
    out["classification"] = "PASS_P11_STORM_TEXTURE_BACKGROUND" if ok else "FAIL_P11_STORM_TEXTURE_BACKGROUND"
    print("P11_VISUAL_PROBE=" + json.dumps(out, ensure_ascii=False, default=str), flush=True)
    print("P11_VISUAL_TEXTURE_BACKGROUND=" + ("PASS" if ok else "FAIL"), flush=True)
    app.post_uncancellable_quit(0 if ok else 3)


asyncio.ensure_future(main())
