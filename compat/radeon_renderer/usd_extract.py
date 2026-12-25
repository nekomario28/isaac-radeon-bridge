# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""USD (OpenUSD) scene extraction for the kitless Radeon path tracer backend.

Reads what a USD stage already authored and turns it into the plain values the C ABI
takes: UsdLux lights into `RptLightDesc`, UsdPreviewSurface / MaterialX / OmniPBR looks
into material property dicts, camera lens distortion into `set_camera_distortion`
arguments, and the shape/joint/pose facts a render-only Newton model needs.

Every `pxr` import is lazy and every read is guarded, so this module imports and is
callable on interpreters without OpenUSD: an unavailable stage or module yields the
documented fallback (no lights, no materials, default studio rig) instead of raising.

`compat.isaaclab_radeon_renderer` re-exports every name below at module level.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
_COMPAT_PYTHON_DIR = _REPO_ROOT / "compat" / "python"
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_COMPAT_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_COMPAT_PYTHON_DIR))

from rpt_primitives import RptLightDesc  # noqa: E402  (single authority for the C ABI struct mirrors)

try:
    from compat.python.radeon_config import trace_event as _trace_event
except Exception:
    def _trace_event(layer: str, action: str, **fields: object) -> None:
        return None


__all__ = [
    "_bound_material_prim",
    "_default_studio_lights",
    "_duplicate_fixed_joint_paths",
    "_extract_usd_lights",
    "_extract_usd_pbr_materials",
    "_install_render_model_import_guard",
    "_lens_model_from_camera_cfg",
    "_load_image_rgba32f",
    "_physics_is_newton",
    "_scene_dump_diagnosis",
    "_srgb_to_linear",
    "_usd_dome_hidden_from_camera",
    "_usd_shape_draw_mask",
    "_usd_world_pose",
    "_usd_world_scale",
]


# ── USD Light Extraction ──

def _extract_usd_lights(
    stage: Any, linear: bool = False
) -> tuple[list[RptLightDesc], tuple[float, float, float], str | None]:
    """Extract UsdLux lights (and optional DomeLight HDRI texture path) from a USD stage.

    ``linear``: map intensity x 2^exposure proportionally (the same factors as the default mapping has at its usual
    operating point, without its floors, ceilings and the switch of scale below 200), so that a scene which
    randomises exposure gets proportionally brighter and darker frames."""
    lights: list[RptLightDesc] = []
    dome_tint = (0.78, 0.86, 0.98)
    has_dome = False
    has_distant = False
    dome_hdri_path: str | None = None
    if stage is None:
        return lights, dome_tint, dome_hdri_path
    try:
        from pxr import Gf, UsdGeom, UsdLux  # type: ignore
    except Exception:
        return lights, dome_tint, dome_hdri_path

    def _norm_area_intensity(p: float, area: float, normalize_area: bool) -> float:
        if linear:
            v = max(0.0, p / 1000.0)
            return min(v / area, 500.0) if (normalize_area and area > 1e-4) else min(v, 500.0)
        if p > 200.0:
            v = max(0.2, min(p / 1000.0, 500.0))
        else:
            v = max(0.1, min(p, 80.0))
        if normalize_area and area > 1e-4:
            v = max(0.05, min(v / area, 500.0))
        return v

    xform_cache = UsdGeom.XformCache()
    for prim in stage.Traverse():
        if not prim.IsActive():
            continue
        type_name = prim.GetTypeName()
        if "Light" not in type_name:
            continue
        api = UsdLux.LightAPI(prim)
        try:
            if UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
                continue  # a hidden light does not emit
        except Exception:
            pass
        color_attr = api.GetColorAttr().Get()
        col = (float(color_attr[0]), float(color_attr[1]), float(color_attr[2])) if color_attr is not None else (1.0, 1.0, 1.0)
        try:
            if api.GetEnableColorTemperatureAttr().Get():
                bb = UsdLux.BlackbodyTemperatureAsRgb(float(api.GetColorTemperatureAttr().Get() or 6500.0))
                col = (col[0] * float(bb[0]), col[1] * float(bb[1]), col[2] * float(bb[2]))
        except Exception:
            pass
        intensity = float(api.GetIntensityAttr().Get() or 1.0)
        exposure = float(api.GetExposureAttr().Get() or 0.0)
        normalize_area = bool(api.GetNormalizeAttr().Get() or False)
        eff_intensity = intensity * (2.0 ** exposure)

        xform = xform_cache.GetLocalToWorldTransform(prim)
        pos = xform.ExtractTranslation()
        # USD lights emit along local -Z.
        dir_vec = xform.TransformDir(Gf.Vec3d(0.0, 0.0, -1.0)).GetNormalized()
        right_vec = xform.TransformDir(Gf.Vec3d(1.0, 0.0, 0.0)).GetNormalized()
        up_vec = xform.TransformDir(Gf.Vec3d(0.0, 1.0, 0.0)).GetNormalized()

        # UsdLuxShapingAPI spotlight cone angle, softness, and focus exponent
        def _read_light_float(names: tuple[str, ...], default: float) -> float:
            for nm in names:
                a = prim.GetAttribute(nm)
                if a and a.IsValid():
                    val = a.Get()
                    if val is not None:
                        return float(val)
            return default

        cone_deg = _read_light_float(("inputs:shaping:cone:angle", "shaping:cone:angle"), 180.0)
        cone_half_rad = (
            math.radians(max(0.5, min(cone_deg, 179.5)))
            if 0.0 < cone_deg < 179.9
            else 0.0
        )
        cone_soft = max(0.0, min(_read_light_float(("inputs:shaping:cone:softness", "shaping:cone:softness"), 0.0), 1.0))
        cone_focus = max(0.0, _read_light_float(("inputs:shaping:focus", "shaping:focus"), 0.0))

        ld = RptLightDesc()
        ld.color[0], ld.color[1], ld.color[2] = col
        ld.right_vec[0], ld.right_vec[1], ld.right_vec[2], ld.right_vec[3] = (
            float(right_vec[0]), float(right_vec[1]), float(right_vec[2]), float(cone_soft)
        )
        ld.up_vec[0], ld.up_vec[1], ld.up_vec[2], ld.up_vec[3] = (
            float(up_vec[0]), float(up_vec[1]), float(up_vec[2]), float(cone_focus)
        )

        if type_name == "DomeLight":
            has_dome = True
            if linear:
                # the same factor as the area lights, so that sky fill and lamps keep the ratio USD gives them
                dome_scale = max(0.0, min(eff_intensity * 0.001, 64.0))
            else:
                dome_scale = max(0.25, min(eff_intensity * 0.0003 if eff_intensity > 20.0 else eff_intensity * 0.85, 1.15))
            dome_tint = (col[0] * dome_scale, col[1] * dome_scale, col[2] * dome_scale)
            tex_attr = prim.GetAttribute("inputs:texture:file") or prim.GetAttribute("texture:file")
            if tex_attr and tex_attr.IsValid():
                asset = tex_attr.Get()
                resolved = getattr(asset, "resolvedPath", "") or getattr(asset, "path", "")
                if resolved and os.path.isfile(str(resolved)):
                    dome_hdri_path = str(resolved)
            ld.type = 4.0
            ld.pos_dir[0], ld.pos_dir[1], ld.pos_dir[2] = 0.0, 0.0, 1.0
            ld.intensity = dome_scale
            ld.right_vec[3] = 0.0
            ld.up_vec[3] = 0.0
            ld.size_params[0], ld.size_params[1], ld.size_params[2], ld.size_params[3] = 0.0, 0.0, 0.0, 1.0
            lights.append(ld)
        elif type_name == "DistantLight":
            has_distant = True
            angle_deg = float(prim.GetAttribute("inputs:angle").Get() or prim.GetAttribute("angle").Get() or 1.0)
            ld.type = 0.0
            # Path tracer distant light stores direction TOWARD the light (-emit_dir).
            ld.pos_dir[0], ld.pos_dir[1], ld.pos_dir[2] = (
                float(-dir_vec[0]), float(-dir_vec[1]), float(-dir_vec[2])
            )
            if linear:
                ld.intensity = max(0.0, min(eff_intensity * 0.0012, 50.0))
            else:
                ld.intensity = max(0.8, min(eff_intensity * 0.0012 if eff_intensity > 50.0 else eff_intensity, 4.5))
            ld.size_params[0] = math.radians(max(angle_deg, 0.5)) * 0.5
            ld.size_params[1] = 0.0
            ld.size_params[2] = float(cone_half_rad)
            ld.size_params[3] = 1.0
            lights.append(ld)
        elif type_name == "SphereLight":
            radius = max(float(prim.GetAttribute("inputs:radius").Get() or prim.GetAttribute("radius").Get() or 0.25), 0.05)
            ld.type = 1.0
            ld.pos_dir[0], ld.pos_dir[1], ld.pos_dir[2] = float(pos[0]), float(pos[1]), float(pos[2])
            ld.intensity = _norm_area_intensity(eff_intensity, math.pi * radius * radius, normalize_area)
            ld.size_params[0], ld.size_params[1], ld.size_params[2], ld.size_params[3] = radius, radius, float(cone_half_rad), 1.0
            lights.append(ld)
        elif type_name == "RectLight":
            w = max(float(prim.GetAttribute("inputs:width").Get() or prim.GetAttribute("width").Get() or 2.0), 0.05)
            h = max(float(prim.GetAttribute("inputs:height").Get() or prim.GetAttribute("height").Get() or 2.0), 0.05)
            ld.type = 2.0
            ld.pos_dir[0], ld.pos_dir[1], ld.pos_dir[2] = float(pos[0]), float(pos[1]), float(pos[2])
            ld.intensity = _norm_area_intensity(eff_intensity, w * h, normalize_area)
            ld.size_params[0], ld.size_params[1], ld.size_params[2], ld.size_params[3] = w, h, float(cone_half_rad), 1.0
            lights.append(ld)
        elif type_name == "DiskLight":
            radius = max(float(prim.GetAttribute("inputs:radius").Get() or prim.GetAttribute("radius").Get() or 0.5), 0.05)
            ld.type = 3.0
            ld.pos_dir[0], ld.pos_dir[1], ld.pos_dir[2] = float(pos[0]), float(pos[1]), float(pos[2])
            ld.intensity = _norm_area_intensity(eff_intensity, math.pi * radius * radius, normalize_area)
            ld.size_params[0], ld.size_params[1], ld.size_params[2], ld.size_params[3] = radius, radius, float(cone_half_rad), 1.0
            lights.append(ld)
        elif type_name == "CylinderLight":
            radius = max(float(prim.GetAttribute("inputs:radius").Get() or prim.GetAttribute("radius").Get() or 0.15), 0.02)
            length = max(float(prim.GetAttribute("inputs:length").Get() or prim.GetAttribute("length").Get() or 1.0), 0.05)
            ld.type = 5.0
            ld.pos_dir[0], ld.pos_dir[1], ld.pos_dir[2] = float(pos[0]), float(pos[1]), float(pos[2])
            ld.intensity = _norm_area_intensity(eff_intensity, 2.0 * math.pi * radius * length, normalize_area)
            ld.size_params[0], ld.size_params[1], ld.size_params[2], ld.size_params[3] = radius, length, float(cone_half_rad), 1.0
            lights.append(ld)
    if lights and not has_dome and not has_distant:
        dome_tint = (0.06, 0.06, 0.065)
    return lights, dome_tint, dome_hdri_path


def _usd_dome_hidden_from_camera(stage: Any) -> bool:
    """True when the stage's dome light lights the scene but is not shown to cameras (``visibleInPrimaryRay`` off,
    which Isaac Lab's ``DomeLightCfg.visible_in_primary_ray=False`` authors): RTX then draws black behind the scene."""
    try:
        from pxr import UsdGeom  # type: ignore

        found = False
        for prim in stage.Traverse():
            if prim.GetTypeName() != "DomeLight" or not prim.IsActive():
                continue
            if UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
                continue
            found = True
            for name in ("visibleInPrimaryRay", "inputs:visibleInPrimaryRay"):
                a = prim.GetAttribute(name)
                if a and a.IsValid() and a.Get() is not None:
                    if bool(a.Get()):
                        return False
                    break
            else:
                return False  # not authored: visible
        return found
    except Exception:
        return False


def _srgb_to_linear(rgb: Sequence[float]) -> tuple[float, float, float]:
    out = []
    for c in rgb[:3]:
        c = min(max(float(c), 0.0), 1.0)
        out.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    return (out[0], out[1], out[2])


def _usd_world_pose(stage: Any, prim_path: str, xform_cache: Any = None) -> tuple[np.ndarray, np.ndarray] | None:
    """World position and rotation (quaternion x, y, z, w) of a prim as USD has it now, or None. For a static shape
    this is the pose Newton's importer stored when the model was built."""
    try:
        from pxr import UsdGeom  # type: ignore

        prim = stage.GetPrimAtPath(prim_path) if stage is not None and str(prim_path).startswith("/") else None
        if not prim or not prim.IsValid() or not prim.IsA(UsdGeom.Xformable):
            return None
        m = (xform_cache or UsdGeom.XformCache()).GetLocalToWorldTransform(prim)
        t = m.ExtractTranslation()
        m.Orthonormalize()
        q = m.ExtractRotationQuat()
        im = q.GetImaginary()
        return (
            np.array([t[0], t[1], t[2]], dtype=np.float32),
            np.array([im[0], im[1], im[2], q.GetReal()], dtype=np.float32),
        )
    except Exception:
        return None


# ── USD Material & Texture Extraction ──

def _usd_world_scale(stage: Any, prim_path: str, xform_cache: Any = None) -> np.ndarray | None:
    """World scale of a prim along its own axes as USD has it now, or None."""
    try:
        from pxr import UsdGeom  # type: ignore

        prim = stage.GetPrimAtPath(prim_path) if stage is not None and str(prim_path).startswith("/") else None
        if not prim or not prim.IsValid() or not prim.IsA(UsdGeom.Xformable):
            return None
        m = (xform_cache or UsdGeom.XformCache()).GetLocalToWorldTransform(prim)
        return np.array([m.GetRow3(i).GetLength() for i in range(3)], dtype=np.float64)
    except Exception:
        return None


def _bound_material_prim(stage: Any, prim_path: str) -> Any:
    """The material USD resolves for a prim (direct, inherited, ``strongerThanDescendants`` and collection bindings),
    or None."""
    try:
        from pxr import UsdShade  # type: ignore

        prim = stage.GetPrimAtPath(prim_path) if stage is not None and str(prim_path).startswith("/") else None
        if not prim or not prim.IsValid():
            return None
        mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        return mat.GetPrim() if mat and mat.GetPrim().IsValid() else None
    except Exception:
        return None


# Approximate default looks (linear albedo) of Omniverse library MDL materials, by module name. Scenes reference these
# by URL without authoring any input, so there is nothing to read from USD; without an entry such a surface is mid-grey.
_MDL_LOOK_DEFAULTS: dict[str, dict[str, Any]] = {
    "paper": {"albedo": (0.80, 0.80, 0.78), "roughness": 0.9, "metallic": 0.0},
    "rubber_smooth": {"albedo": (0.02, 0.02, 0.02), "roughness": 0.55, "metallic": 0.0},
    "plastic_thick_translucent": {"albedo": (0.78, 0.78, 0.76), "roughness": 0.35, "metallic": 0.0},
    "plastic_abs": {"albedo": (0.03, 0.03, 0.03), "roughness": 0.4, "metallic": 0.0},
    "aluminum_anodized": {"albedo": (0.55, 0.55, 0.57), "roughness": 0.35, "metallic": 1.0},
    "aluminum_cast": {"albedo": (0.60, 0.60, 0.62), "roughness": 0.5, "metallic": 1.0},
}


def _extract_usd_pbr_materials(stage: Any, material_prims: Sequence[Any] | None = None) -> dict[str, dict[str, Any]]:
    """Extract PBR material properties (`UsdPreviewSurface` / MaterialX / OmniPBR / OmniSurface) keyed by USD prim
    path; with ``material_prims``, read just those materials and key by material path."""
    if stage is None:
        return {}
    try:
        from pxr import UsdShade  # type: ignore
    except Exception:
        return {}

    mat_props_cache: dict[str, dict[str, Any]] = {}

    def _resolve_connected_texture(shader: Any, attr_names: tuple[str, ...]) -> str | None:
        for name in attr_names:
            inp_name = name.split(":", 1)[1] if name.startswith("inputs:") else name
            inp = shader.GetInput(inp_name)
            if not inp or not inp.IsValid():
                continue
            # Direct asset attribute (e.g. OmniPBR diffuse_texture).
            val = inp.Get()
            resolved = getattr(val, "resolvedPath", "") or getattr(val, "path", "")
            if resolved and os.path.isfile(str(resolved)):
                return str(resolved)
            # Follow connected UsdUVTexture / MaterialX ND_image shader node.
            try:
                if inp.HasConnectedSource():
                    src_api, _, _ = inp.GetConnectedSource()
                    if src_api and src_api.GetPrim().IsValid():
                        sp = src_api.GetPrim()
                        for fname in ("inputs:file", "file", "inputs:filename"):
                            fa = sp.GetAttribute(fname)
                            if fa and fa.IsValid() and fa.Get() is not None:
                                fval = fa.Get()
                                fres = getattr(fval, "resolvedPath", "") or getattr(fval, "path", "")
                                if fres and os.path.isfile(str(fres)):
                                    return str(fres)
            except Exception:
                pass
        return None

    def _read_material(mat_prim: Any) -> dict[str, Any]:
        mpath = str(mat_prim.GetPath())
        if mpath in mat_props_cache:
            return mat_props_cache[mpath]
        props: dict[str, Any] = {}
        try:
            mat = UsdShade.Material(mat_prim)
            surf = mat.ComputeSurfaceSource()[0]
            shaders = [surf] if (surf and surf.GetPrim().IsValid()) else []
            if not shaders:
                for child in mat_prim.GetChildren():
                    if child.GetTypeName() == "Shader":
                        shaders.append(UsdShade.Shader(child))
            for sh in shaders:
                p = sh.GetPrim()
                for name in ("inputs:diffuseColor", "inputs:base_color", "inputs:diffuse_color_constant",
                             "inputs:diffuse_reflection_color"):
                    a = p.GetAttribute(name)
                    if a and a.IsValid() and a.Get() is not None:
                        v = a.Get()
                        if hasattr(v, "__len__") and len(v) >= 3:
                            props["albedo"] = (float(v[0]), float(v[1]), float(v[2]))
                            break
                # OmniPBR: albedo = diffuse_color_constant (MDL default 0.2) x diffuse_tint
                a = p.GetAttribute("inputs:diffuse_tint")
                if a and a.IsValid() and a.Get() is not None and len(a.Get()) >= 3:
                    base = props.get("albedo", (0.2, 0.2, 0.2))
                    t = a.Get()
                    props["albedo"] = (base[0] * float(t[0]), base[1] * float(t[1]), base[2] * float(t[2]))
                # OmniSurface: thin-walled / transmissive plastics. A transmission weight driven by an image is not
                # reproduced, so such a surface stays opaque rather than turning into clear glass.
                a = p.GetAttribute("inputs:enable_specular_transmission")
                if a and a.IsValid() and a.Get():
                    wimg = p.GetAttribute("inputs:specular_transmission_weight_image")
                    wimg_val = wimg.Get() if wimg and wimg.IsValid() else None
                    if not (wimg_val is not None and getattr(wimg_val, "path", "")):
                        w = p.GetAttribute("inputs:specular_transmission_weight")
                        wv = w.Get() if w and w.IsValid() else None
                        props["transmission"] = max(0.0, min(float(wv if wv is not None else 0.0), 1.0))
                for name in ("inputs:roughness", "inputs:specular_roughness", "inputs:reflection_roughness_constant",
                             "inputs:specular_reflection_roughness"):
                    a = p.GetAttribute(name)
                    if a and a.IsValid() and a.Get() is not None:
                        props["roughness"] = max(0.02, min(float(a.Get()), 1.0))
                        break
                for name in ("inputs:metallic", "inputs:metalness", "inputs:metallic_constant"):
                    a = p.GetAttribute(name)
                    if a and a.IsValid() and a.Get() is not None:
                        props["metallic"] = max(0.0, min(float(a.Get()), 1.0))
                        break
                for name in ("inputs:clearcoat", "inputs:coat", "inputs:coat_weight"):
                    a = p.GetAttribute(name)
                    if a and a.IsValid() and a.Get() is not None:
                        props["clearcoat"] = max(0.0, min(float(a.Get()), 1.0))
                        break
                for name in ("inputs:emissiveColor", "inputs:emissive_color"):
                    a = p.GetAttribute(name)
                    if a and a.IsValid() and a.Get() is not None:
                        v = a.Get()
                        if hasattr(v, "__len__") and len(v) >= 3 and (v[0] > 0 or v[1] > 0 or v[2] > 0):
                            props["emissive"] = (float(v[0]), float(v[1]), float(v[2]))
                            props["emissive_strength"] = 1.0
                            break
                for name in ("inputs:ior", "inputs:specular_ior"):
                    a = p.GetAttribute(name)
                    if a and a.IsValid() and a.Get() is not None:
                        props["ior"] = max(1.0, min(float(a.Get()), 3.0))
                        break
                for name in ("inputs:opacity", "inputs:opacity_constant"):
                    a = p.GetAttribute(name)
                    if a and a.IsValid() and a.Get() is not None:
                        op = max(0.0, min(float(a.Get()), 1.0))
                        if op < 0.99:
                            props["transmission"] = 1.0 - op
                        break
                tex_slots = (
                    ("albedo_tex", ("inputs:diffuseColor", "inputs:base_color", "inputs:diffuse_texture")),
                    ("normal_tex", ("inputs:normal", "inputs:normalmap_texture")),
                    ("roughness_tex", ("inputs:roughness", "inputs:specular_roughness", "inputs:reflectionroughness_texture")),
                    ("metallic_tex", ("inputs:metallic", "inputs:metalness", "inputs:metallic_texture")),
                    ("opacity_tex", ("inputs:opacity", "inputs:opacity_texture")),
                    ("emissive_tex", ("inputs:emissiveColor", "inputs:emissive_mask_texture")),
                    ("ao_tex", ("inputs:occlusion", "inputs:ao_texture")),
                )
                for key, cand_names in tex_slots:
                    if key not in props:
                        tpath = _resolve_connected_texture(sh, cand_names)
                        if tpath is not None:
                            props[key] = tpath
                if "albedo" not in props and "albedo_tex" not in props:
                    # An MDL module that is not read here (Omniverse's remote material library): its own default look
                    mdl = p.GetAttribute("info:mdl:sourceAsset")
                    mdl_val = mdl.Get() if mdl and mdl.IsValid() else None
                    stem = os.path.splitext(os.path.basename(str(getattr(mdl_val, "path", "") or "")))[0].lower()
                    for key, val in _MDL_LOOK_DEFAULTS.get(stem, {}).items():
                        props.setdefault(key, val)
        except Exception:
            pass
        mat_props_cache[mpath] = props
        return props

    if material_prims is not None:
        return {str(mp.GetPath()): _read_material(mp) for mp in material_prims if mp is not None and mp.IsValid()}

    prim_to_mat: dict[str, dict[str, Any]] = {}
    for prim in stage.Traverse():
        if not prim.IsActive():
            continue
        try:
            binding = UsdShade.MaterialBindingAPI(prim)
            mat, _ = binding.ComputeBoundMaterial()
            if mat and mat.GetPrim().IsValid():
                props = _read_material(mat.GetPrim())
                if props:
                    prim_to_mat[str(prim.GetPath())] = props
        except Exception:
            continue
    return prim_to_mat


def _load_image_rgba32f(path: str) -> np.ndarray | None:
    """Load an RGB/RGBA image (PNG/JPG/HDR/EXR if supported) into contiguous float32 (H, W, 4)."""
    if not path or not os.path.isfile(path):
        return None
    if path.lower().endswith((".exr", ".hdr")):
        try:
            # OpenCV ships its OpenEXR codec switched off; the switch is read at the first EXR decode.
            os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
            import cv2  # type: ignore

            bgr = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if bgr is not None and bgr.ndim == 3 and bgr.shape[-1] >= 3:
                arr = np.asarray(bgr[..., [2, 1, 0]], dtype=np.float32)
                arr = np.clip(np.nan_to_num(arr, nan=0.0, posinf=65000.0, neginf=0.0), 0.0, 65000.0)
                arr = np.concatenate([arr, np.ones((*arr.shape[:2], 1), dtype=np.float32)], axis=-1)
                return np.ascontiguousarray(arr)
        except Exception:
            pass
    try:
        from PIL import Image  # type: ignore

        with Image.open(path) as im:
            rgba = im.convert("RGBA")
            arr = np.asarray(rgba, dtype=np.float32) / 255.0
            return np.ascontiguousarray(arr)
    except Exception:
        pass
    try:
        import imageio.v3 as iio  # type: ignore

        arr = np.asarray(iio.imread(path), dtype=np.float32)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr, np.ones_like(arr)], axis=-1)
        elif arr.shape[-1] == 3:
            arr = np.concatenate([arr, np.ones((*arr.shape[:2], 1), dtype=np.float32)], axis=-1)
        elif arr.shape[-1] > 4:
            arr = arr[..., :4]
        if arr.max() > 1.5 and not path.lower().endswith((".hdr", ".exr")):
            arr = arr / 255.0
        return np.ascontiguousarray(arr)
    except Exception:
        return None


def _default_studio_lights() -> tuple[list[RptLightDesc], tuple[float, float, float]]:
    """Clean physically-based 2-light studio + sky dome for kitless RL environments."""
    lights: list[RptLightDesc] = []

    # Warm key directional sun (from upper front-right, Z-up).
    sun_dir = np.array([0.45, -0.55, 0.70], dtype=np.float32)
    sun_dir /= np.linalg.norm(sun_dir)
    key = RptLightDesc()
    key.pos_dir[0], key.pos_dir[1], key.pos_dir[2] = float(sun_dir[0]), float(sun_dir[1]), float(sun_dir[2])
    key.type = 0.0  # Distant
    key.color[0], key.color[1], key.color[2] = 1.0, 0.96, 0.90
    key.intensity = 3.4
    key.size_params[0], key.size_params[1], key.size_params[2], key.size_params[3] = 0.035, 0.0, 0.0, 1.0
    lights.append(key)

    # Cool fill directional light from opposite side for soft shadow readability.
    fill_dir = np.array([-0.60, 0.45, 0.66], dtype=np.float32)
    fill_dir /= np.linalg.norm(fill_dir)
    fill = RptLightDesc()
    fill.pos_dir[0], fill.pos_dir[1], fill.pos_dir[2] = float(fill_dir[0]), float(fill_dir[1]), float(fill_dir[2])
    fill.type = 0.0
    fill.color[0], fill.color[1], fill.color[2] = 0.72, 0.84, 1.0
    fill.intensity = 1.1
    fill.size_params[0], fill.size_params[1], fill.size_params[2], fill.size_params[3] = 0.12, 0.0, 0.0, 1.0
    lights.append(fill)

    return lights, (0.72, 0.82, 0.96)


# ── Camera Lens Distortion ──

def _lens_model_from_camera_cfg(cfg: Any, width: int, height: int) -> dict[str, Any] | None:
    """Arguments for `set_camera_distortion` from Isaac Lab's ``spawn.distortion`` (OpenCV pinhole / fisheye), or
    None for an ideal pinhole. Same source Isaac Lab's Newton Warp renderer uses; Kit RTX reads the equivalent
    ``omni:lensdistortion:*`` attributes from the camera prim."""
    dist = getattr(getattr(cfg, "spawn", None), "distortion", None)
    model = str(getattr(dist, "model", "") or "")
    if dist is None or model not in ("opencvFisheye", "opencvPinhole"):
        return None
    try:
        fx, fy = float(dist.fx), float(dist.fy)
        cx, cy = float(dist.cx), float(dist.cy)
    except (TypeError, ValueError):
        return None
    if fx <= 1e-4 or fy <= 1e-4:
        return None
    size = getattr(dist, "image_size", None)
    try:
        src_w, src_h = float(size[0]), float(size[1])
    except (TypeError, ValueError, IndexError):
        src_w, src_h = float(width), float(height)
    apply = bool(getattr(dist, "apply_lens_distortion", True))  # False: calibrated intrinsics, zero coefficients

    def _coef(name: str) -> float:
        return float(getattr(dist, name, 0.0) or 0.0) if apply else 0.0

    out: dict[str, Any] = {
        "model": model, "fx": fx, "fy": fy, "cx": cx, "cy": cy,
        "k1": _coef("k1"), "k2": _coef("k2"), "k3": _coef("k3"), "k4": _coef("k4"),
        "src_width": src_w, "src_height": src_h,
    }
    if model == "opencvPinhole":
        out.update(k5=_coef("k5"), k6=_coef("k6"), p1=_coef("p1"), p2=_coef("p2"))
    else:
        # Isaac Lab gives the full angular domain; the shader takes the largest angle from the optical axis
        out["max_fov_rad"] = min(0.5 * float(getattr(dist, "max_fov", math.pi) or math.pi), 1.56)
    return out


# ── Scene Diagnosis & Render-Model Guards ──

def _scene_dump_diagnosis(stage: Any, look_props: dict[str, Any]) -> dict[str, Any]:
    """Extra detail for ISAAC_RADEON_PT_SCENE_DUMP: is this the stage the app edits, and what do the materials hold."""
    out: dict[str, Any] = {}
    try:
        from pxr import Usd, UsdShade

        from isaaclab.sim import get_current_stage

        cur = get_current_stage()
        out["renderer_stage_is_current_stage"] = bool(cur is stage or cur == stage)
        out["renderer_stage_root"] = stage.GetRootLayer().identifier if stage else None
        out["current_stage_root"] = cur.GetRootLayer().identifier if cur else None
        mats = {}
        for mpath, props in look_props.items():
            mp = stage.GetPrimAtPath(mpath)
            shaders = {}
            for sp in Usd.PrimRange(mp):
                if sp.IsA(UsdShade.Shader):
                    shaders[sp.GetName()] = {
                        "id": str(UsdShade.Shader(sp).GetIdAttr().Get()),
                        "mdl": str(getattr(sp.GetAttribute("info:mdl:sourceAsset").Get(), "path", "")),
                        "inputs": {i.GetBaseName(): str(i.Get())[:60] for i in UsdShade.Shader(sp).GetInputs()},
                    }
            mats[mpath] = {"props": {k: (list(v) if isinstance(v, tuple) else v) for k, v in props.items()}, "shaders": shaders}
        out["materials"] = mats
    except Exception as exc:
        out["error"] = repr(exc)
    return out


def _physics_is_newton() -> bool:
    """False under Kit + PhysX, where the Newton model exists only to feed this renderer."""
    try:
        from isaaclab.sim import SimulationContext  # type: ignore

        sim = SimulationContext.instance()
        return "newton" in type(getattr(getattr(sim, "cfg", None), "physics", None)).__name__.lower()
    except Exception:
        return True


def _usd_shape_draw_mask(stage: Any, shape_labels: Sequence[Any], flag_visible: Sequence[bool]) -> list[bool] | None:
    """Which shapes of a render-only model to draw so that the picture holds what Kit RTX would show: the gprims
    that are visible in USD with purpose default/render.

    Newton's importer marks collision shapes hidden (``hide_collision_shapes``), which is right when every collider
    has a separate visual mesh. Many stages also have prims that are both (a light box's walls, a floor, primitive
    props): those must be drawn, and prims hidden in USD must not be. A shape without a USD gprim keeps its flag.
    Shapes sharing one prim are drawn once (the visible-flagged one when there is one).
    """
    if stage is None or not shape_labels:
        return None
    try:
        from pxr import UsdGeom
    except Exception:
        return None
    verdict: dict[str, bool | None] = {}
    for label in {str(lbl) for lbl in shape_labels}:
        prim = stage.GetPrimAtPath(label) if label.startswith("/") else None
        if not prim or not prim.IsValid() or not prim.IsA(UsdGeom.Gprim):
            verdict[label] = None
            continue
        img = UsdGeom.Imageable(prim)
        verdict[label] = (
            img.ComputeVisibility() != UsdGeom.Tokens.invisible
            and img.ComputePurpose() in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render)
        )
    has_flagged = {str(lbl) for lbl, vis in zip(shape_labels, flag_visible) if vis}
    drawn: set[str] = set()
    mask: list[bool] = []
    for lbl, vis in zip(shape_labels, flag_visible):
        key = str(lbl)
        usd = verdict.get(key)
        if usd is None:
            mask.append(bool(vis))
        elif not usd or key in drawn or (not vis and key in has_flagged):
            mask.append(False)
        else:
            drawn.add(key)
            mask.append(True)
    return mask


def _duplicate_fixed_joint_paths(stage: Any, root_path: str = "/") -> list[str]:
    """Fixed joints that share their body pair with another joint (e.g. the asset's own world-base joint plus the
    one ``fix_root_link=True`` adds). Newton's USD importer can only merge revolute and prismatic joints and raises
    on these; a render-only model does not need them."""
    from pxr import Usd, UsdPhysics

    root = stage.GetPseudoRoot() if root_path in ("", "/") else stage.GetPrimAtPath(root_path)
    if not root or not root.IsValid():
        return []
    groups: dict[frozenset, list[Any]] = {}
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        b0, b1 = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
        key = frozenset((str(b0[0]) if b0 else "", str(b1[0]) if b1 else ""))
        groups.setdefault(key, []).append(prim)
    out: list[str] = []
    for prims in groups.values():
        if len(prims) < 2:
            continue
        fixed = [p for p in prims if p.IsA(UsdPhysics.FixedJoint)]
        keep_first = len(fixed) == len(prims)
        out.extend(str(p.GetPath()) for i, p in enumerate(fixed) if not (keep_first and i == 0))
    return out


def _install_render_model_import_guard() -> None:
    """When physics is not Newton (Kit + PhysX), the Newton model only feeds this renderer: let its USD import skip
    duplicate fixed joints instead of failing. PhysX keeps every joint; nothing changes for Newton physics."""
    try:
        import newton
    except Exception:
        return
    cls = newton.ModelBuilder
    if getattr(cls, "_isaac_radeon_add_usd_guard", False):
        return
    orig_add_usd = cls.add_usd

    def add_usd(self: Any, source: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            from isaaclab.sim import SimulationContext  # type: ignore

            sim = SimulationContext.instance()
            physics_name = type(getattr(getattr(sim, "cfg", None), "physics", None)).__name__.lower()
            if "newton" not in physics_name and hasattr(source, "GetPrimAtPath"):
                # a render-only model wants the authored meshes, not collision approximations of them
                kwargs.setdefault("skip_mesh_approximation", True)
                extra = _duplicate_fixed_joint_paths(source, str(kwargs.get("root_path", "/")))
                if extra:
                    kwargs["ignore_paths"] = [*(kwargs.get("ignore_paths") or ()), *extra]
                    _trace_event("PATHTRACER", "render_model_skip_duplicate_fixed_joints", count=len(extra))
        except Exception:
            pass
        return orig_add_usd(self, source, *args, **kwargs)

    cls.add_usd = add_usd
    cls._isaac_radeon_add_usd_guard = True
