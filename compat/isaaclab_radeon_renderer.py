# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Native kitless AMD Radeon Vulkan Hardware Path Tracer backend for Isaac Lab v3.0.0.

Implements `RadeonPathTracerRendererCfg` and `RadeonPathTracerRenderer` (subclassing
`isaaclab.renderers.RendererCfg` and `isaaclab.renderers.BaseRenderer`) backed by
`libradeon_pathtracer_engine.so` (`PathTracerEngine` v7.2, `VK_KHR_ray_query`) and
zero-copy `VK_KHR_external_memory_fd` -> ROCm HIP -> PyTorch/Warp (`cuda:0`) AOV export.

Key properties:
  - 100% kitless (`launcher_type = None`): zero Isaac Sim Kit, zero OpenUSD Hydra runtime.
  - 1:1 physics-to-visual geometry & per-step transform sync directly from `NewtonBackend.model`
    with BLAS deduplication across cloned environments and zero-BLAS-rebuild TLAS updates.
  - Physically-based multi-bounce path tracing with ReSTIR-DI/GI, SVGF spatial/temporal
    denoising, and FXAA directly on AMD RDNA2/RDNA3/RDNA4 Vulkan RT hardware.
  - Zero-copy GPU-to-GPU AOV handoff into Isaac Lab `CameraData.output` (`rgb`, `rgba`,
    `rgb_hdr`, `albedo`, `depth`, `distance_to_camera`, `distance_to_image_plane`,
    `normals`, `instance_id_segmentation_fast`).
"""

from __future__ import annotations

import ctypes
import logging
import math
import os
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Sequence

import numpy as np

from compat.radeon_pathtracer_tensor_bridge import (
    MappedAovHandle,
    _resolve_hip_library,
    import_external_memory_aov_fd,
    verify_vulkan_hip_device_coherence,
)

try:
    from compat.python.radeon_config import trace_event as _trace_event
except Exception:
    def _trace_event(layer: str, action: str, **fields: object) -> None:
        return None

if TYPE_CHECKING:
    import warp as wp

logger = logging.getLogger(__name__)

RPT_EXPECTED_ABI_VERSION = 5


# ── C ABI Struct Definitions (matching plugins/hdRadeonPathTracer/radeon_pathtracer_capi.cpp) ──

class RptMeshDesc(ctypes.Structure):
    _fields_ = [
        ("geometry_key", ctypes.c_uint64),
        ("positions", ctypes.POINTER(ctypes.c_float)),
        ("normals", ctypes.POINTER(ctypes.c_float)),
        ("uvs", ctypes.POINTER(ctypes.c_float)),
        ("uvs1", ctypes.POINTER(ctypes.c_float)),
        ("display_colors", ctypes.POINTER(ctypes.c_float)),
        ("num_verts", ctypes.c_uint32),
        ("indices", ctypes.POINTER(ctypes.c_uint32)),
        ("num_indices", ctypes.c_uint32),
        ("material_id", ctypes.c_uint32),
        ("material_bound", ctypes.c_int32),
        ("prim_id", ctypes.c_int32),
        ("instance_id", ctypes.c_int32),
        ("transform", ctypes.c_float * 12),
    ]


class RptMaterialDesc(ctypes.Structure):
    _fields_ = [
        ("albedo", ctypes.c_float * 3),
        ("metallic", ctypes.c_float),
        ("roughness", ctypes.c_float),
        ("ior", ctypes.c_float),
        ("transmission", ctypes.c_float),
        ("clearcoat", ctypes.c_float),
        ("emissive", ctypes.c_float * 3),
        ("emissive_strength", ctypes.c_float),
        ("tex_ids", ctypes.c_int32 * 4),
        ("opacity_tex_id", ctypes.c_int32),
        ("emissive_tex_id", ctypes.c_int32),
        ("ao_tex_id", ctypes.c_int32),
        ("opacity_flags", ctypes.c_uint32),
        ("opacity_const", ctypes.c_float),
        ("opacity_threshold", ctypes.c_float),
        ("bump_factor", ctypes.c_float),
        ("ao_strength", ctypes.c_float),
    ]


class RptLightDesc(ctypes.Structure):
    _fields_ = [
        ("pos_dir", ctypes.c_float * 3),
        ("type", ctypes.c_float),
        ("color", ctypes.c_float * 3),
        ("intensity", ctypes.c_float),
        ("size_params", ctypes.c_float * 4),
        ("right_vec", ctypes.c_float * 4),
        ("up_vec", ctypes.c_float * 4),
    ]


def resolve_engine_artifacts(repo_root: Path | None = None) -> tuple[Path, Path, Path, Path, Path]:
    """Locate `libradeon_pathtracer_engine.so` and its 4 SPIR-V compute shaders."""
    root = repo_root or Path(__file__).resolve().parents[1]
    build_dir = Path(os.environ.get("ISAAC_RADEON_PT_BUILD_DIR", root / "build" / "hd-radeon-pathtracer"))
    plugin_dir = build_dir / "plugin"
    lib_path = plugin_dir / "libradeon_pathtracer_engine.so"
    if not lib_path.exists():
        # Also check packaged prebuilt bundle layout if present.
        alt = root / "prebuilt" / "hd-radeon-pathtracer" / "libradeon_pathtracer_engine.so"
        if alt.exists():
            plugin_dir = alt.parent
            lib_path = alt
    spv = plugin_dir / "radeon-pathtracer.comp.spv"
    denoise_spv = plugin_dir / "radeon-pathtracer-denoise.comp.spv"
    aa_spv = plugin_dir / "radeon-pathtracer-aa.comp.spv"
    gi_spv = plugin_dir / "radeon-pathtracer-restir-gi.comp.spv"
    return lib_path, spv, denoise_spv, aa_spv, gi_spv


def _load_engine_library(lib_path: Path) -> ctypes.CDLL:
    if not lib_path.exists():
        raise FileNotFoundError(
            f"RadeonPathTracer standalone engine not found at {lib_path}. "
            "Build it with `./scripts/ensure-hd-radeon-pathtracer.sh /path/to/isaacsim`."
        )
    lib = ctypes.CDLL(str(lib_path))

    if not hasattr(lib, "rpt_abi_version") or not hasattr(lib, "rpt_struct_sizes"):
        raise RuntimeError(
            "libradeon_pathtracer_engine.so missing required ABI handshake symbols "
            "(rpt_abi_version / rpt_struct_sizes). Rebuild with ./scripts/ensure-hd-radeon-pathtracer.sh."
        )
    lib.rpt_abi_version.argtypes = []
    lib.rpt_abi_version.restype = ctypes.c_uint32
    abi_ver = int(lib.rpt_abi_version())
    if abi_ver != RPT_EXPECTED_ABI_VERSION:
        raise RuntimeError(
            f"libradeon_pathtracer_engine.so ABI mismatch: library reports v{abi_ver}, "
            f"Python expects v{RPT_EXPECTED_ABI_VERSION}. Rebuild with ./scripts/ensure-hd-radeon-pathtracer.sh."
        )

    lib.rpt_struct_sizes.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.rpt_struct_sizes.restype = ctypes.c_int
    c_mesh_sz, c_mat_sz, c_light_sz = ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0)
    ok_sz = int(lib.rpt_struct_sizes(ctypes.byref(c_mesh_sz), ctypes.byref(c_mat_sz), ctypes.byref(c_light_sz)))
    expected_sizes = (ctypes.sizeof(RptMeshDesc), ctypes.sizeof(RptMaterialDesc), ctypes.sizeof(RptLightDesc))
    actual_sizes = (int(c_mesh_sz.value), int(c_mat_sz.value), int(c_light_sz.value))
    if ok_sz != 1 or actual_sizes != expected_sizes:
        raise RuntimeError(
            f"libradeon_pathtracer_engine.so struct layout drift: C++={actual_sizes} vs Python={expected_sizes}"
        )
    _trace_event("PT_CAPI", "abi_handshake_ok", abi_version=RPT_EXPECTED_ABI_VERSION, struct_sizes=str(actual_sizes))

    lib.rpt_aov_generation.argtypes = [ctypes.c_void_p]
    lib.rpt_aov_generation.restype = ctypes.c_uint64

    lib.rpt_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
    lib.rpt_create.restype = ctypes.c_void_p

    lib.rpt_destroy.argtypes = [ctypes.c_void_p]
    lib.rpt_destroy.restype = None

    lib.rpt_device_name.argtypes = [ctypes.c_void_p]
    lib.rpt_device_name.restype = ctypes.c_char_p

    lib.rpt_device_pci_bus_id.argtypes = [ctypes.c_void_p]
    lib.rpt_device_pci_bus_id.restype = ctypes.c_char_p

    lib.rpt_upload_textures.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int32,
    ]
    lib.rpt_upload_textures.restype = ctypes.c_int

    lib.rpt_upload_udim_table.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32]
    lib.rpt_upload_udim_table.restype = ctypes.c_int

    lib.rpt_upload_scene.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(RptMeshDesc),
        ctypes.c_uint32,
        ctypes.POINTER(RptMaterialDesc),
        ctypes.c_uint32,
        ctypes.POINTER(RptLightDesc),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.rpt_upload_scene.restype = ctypes.c_int

    lib.rpt_update_transforms.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_uint32]
    lib.rpt_update_transforms.restype = ctypes.c_int

    if hasattr(lib, "rpt_update_materials"):
        lib.rpt_update_materials.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(RptMaterialDesc)]
        lib.rpt_update_materials.restype = ctypes.c_int

    if hasattr(lib, "rpt_update_lights"):
        lib.rpt_update_lights.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(RptLightDesc),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
        ]
        lib.rpt_update_lights.restype = ctypes.c_int

    if hasattr(lib, "rpt_update_mesh_vertices"):
        lib.rpt_update_mesh_vertices.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
        ]
        lib.rpt_update_mesh_vertices.restype = ctypes.c_int

    if hasattr(lib, "rpt_set_render_scale"):
        lib.rpt_set_render_scale.argtypes = [ctypes.c_void_p, ctypes.c_float]
        lib.rpt_set_render_scale.restype = ctypes.c_int

    if hasattr(lib, "rpt_set_camera_distortion"):
        lib.rpt_set_camera_distortion.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
        ]
        lib.rpt_set_camera_distortion.restype = ctypes.c_int

    if hasattr(lib, "rpt_set_camera_clip_range"):
        lib.rpt_set_camera_clip_range.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_float]
        lib.rpt_set_camera_clip_range.restype = ctypes.c_int

    lib.rpt_reset_accumulation.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.rpt_reset_accumulation.restype = None

    lib.rpt_render_frame.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.rpt_render_frame.restype = ctypes.c_int

    if hasattr(lib, "rpt_render_frame_aovs"):
        lib.rpt_render_frame_aovs.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.rpt_render_frame_aovs.restype = ctypes.c_int

    lib.rpt_render_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.rpt_render_batch.restype = ctypes.c_int

    lib.rpt_export_aov_fd.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.rpt_export_aov_fd.restype = ctypes.c_int

    lib.rpt_get_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.rpt_get_stats.restype = ctypes.c_int

    if hasattr(lib, "rpt_get_stats_v2"):
        lib.rpt_get_stats_v2.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.rpt_get_stats_v2.restype = ctypes.c_int
    return lib


# ── Pure-NumPy Geometry Primitives (matching Newton GeoType local conventions) ──

def _build_unit_box() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unit box [-1, 1]^3 with crisp flat face normals and [0, 1] UVs."""
    faces = [
        ((0, 0, 1), [(-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]),
        ((0, 0, -1), [(1, -1, -1), (-1, -1, -1), (-1, 1, -1), (1, 1, -1)]),
        ((1, 0, 0), [(1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1)]),
        ((-1, 0, 0), [(-1, 1, -1), (-1, -1, -1), (-1, -1, 1), (-1, 1, 1)]),
        ((0, 1, 0), [(1, 1, -1), (-1, 1, -1), (-1, 1, 1), (1, 1, 1)]),
        ((0, -1, 0), [(-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1)]),
    ]
    pos, nrm, uvs, idx = [], [], [], []
    uv_quad = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    for fi, (n, corners) in enumerate(faces):
        base = fi * 4
        for ci, c in enumerate(corners):
            pos.append(c)
            nrm.append(n)
            uvs.append(uv_quad[ci])
        idx.extend([base, base + 1, base + 2, base, base + 2, base + 3])
    return (
        np.asarray(pos, dtype=np.float32),
        np.asarray(nrm, dtype=np.float32),
        np.asarray(uvs, dtype=np.float32),
        np.asarray(idx, dtype=np.uint32),
    )


def _build_unit_plane(uv_repeat: float = 20.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unit plane [-1, 1]^2 at z=0 with normal +Z."""
    pos = np.array(
        [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]],
        dtype=np.float32,
    )
    nrm = np.array([[0.0, 0.0, 1.0]] * 4, dtype=np.float32)
    uvs = np.array(
        [[0.0, 0.0], [uv_repeat, 0.0], [uv_repeat, uv_repeat], [0.0, uv_repeat]],
        dtype=np.float32,
    )
    idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    return pos, nrm, uvs, idx


def _build_unit_sphere(slices: int = 24, stacks: int = 16) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unit sphere of radius 1 centered at origin."""
    pos, nrm, uvs, idx = [], [], [], []
    for st in range(stacks + 1):
        v = st / stacks
        phi = math.pi * v
        sin_p, cos_p = math.sin(phi), math.cos(phi)
        for sl in range(slices + 1):
            u = sl / slices
            theta = 2.0 * math.pi * u
            x = sin_p * math.cos(theta)
            y = sin_p * math.sin(theta)
            z = cos_p
            pos.append((x, y, z))
            nrm.append((x, y, z))
            uvs.append((u, v))
    stride = slices + 1
    for st in range(stacks):
        for sl in range(slices):
            a = st * stride + sl
            b = a + stride
            idx.extend([a, b, a + 1, a + 1, b, b + 1])
    return (
        np.asarray(pos, dtype=np.float32),
        np.asarray(nrm, dtype=np.float32),
        np.asarray(uvs, dtype=np.float32),
        np.asarray(idx, dtype=np.uint32),
    )


def _build_cylinder(radius: float, half_height: float, slices: int = 24) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Z-aligned cylinder with radius `radius` and z in [-half_height, +half_height]."""
    pos, nrm, uvs, idx = [], [], [], []
    # Side wall
    for i in range(slices + 1):
        u = i / slices
        ang = 2.0 * math.pi * u
        ca, sa = math.cos(ang), math.sin(ang)
        pos.append((radius * ca, radius * sa, -half_height))
        nrm.append((ca, sa, 0.0))
        uvs.append((u, 0.0))
        pos.append((radius * ca, radius * sa, half_height))
        nrm.append((ca, sa, 0.0))
        uvs.append((u, 1.0))
    for i in range(slices):
        b = i * 2
        idx.extend([b, b + 2, b + 1, b + 1, b + 2, b + 3])
    # Top cap (+Z)
    top_center = len(pos)
    pos.append((0.0, 0.0, half_height))
    nrm.append((0.0, 0.0, 1.0))
    uvs.append((0.5, 0.5))
    top_ring = len(pos)
    for i in range(slices):
        ang = 2.0 * math.pi * i / slices
        ca, sa = math.cos(ang), math.sin(ang)
        pos.append((radius * ca, radius * sa, half_height))
        nrm.append((0.0, 0.0, 1.0))
        uvs.append((0.5 + 0.5 * ca, 0.5 + 0.5 * sa))
    for i in range(slices):
        idx.extend([top_center, top_ring + i, top_ring + ((i + 1) % slices)])
    # Bottom cap (-Z)
    bot_center = len(pos)
    pos.append((0.0, 0.0, -half_height))
    nrm.append((0.0, 0.0, -1.0))
    uvs.append((0.5, 0.5))
    bot_ring = len(pos)
    for i in range(slices):
        ang = 2.0 * math.pi * i / slices
        ca, sa = math.cos(ang), math.sin(ang)
        pos.append((radius * ca, radius * sa, -half_height))
        nrm.append((0.0, 0.0, -1.0))
        uvs.append((0.5 + 0.5 * ca, 0.5 + 0.5 * sa))
    for i in range(slices):
        idx.extend([bot_center, bot_ring + ((i + 1) % slices), bot_ring + i])
    return (
        np.asarray(pos, dtype=np.float32),
        np.asarray(nrm, dtype=np.float32),
        np.asarray(uvs, dtype=np.float32),
        np.asarray(idx, dtype=np.uint32),
    )


def _build_capsule(radius: float, half_height: float, slices: int = 24, hemi_stacks: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Z-aligned capsule with cylindrical z in [-half_height, +half_height] and hemisphere caps."""
    pos, nrm, uvs, idx = [], [], [], []
    rings: list[tuple[float, float, float, float]] = []  # (z, ring_r, nz, nr)
    # Top hemisphere (pole z = +half_height + radius down to equator z = +half_height)
    for st in range(hemi_stacks + 1):
        phi = 0.5 * math.pi * (st / hemi_stacks)
        nr = math.sin(phi)
        nz = math.cos(phi)
        rings.append((half_height + radius * nz, radius * nr, nz, nr))
    # Bottom hemisphere (equator z = -half_height down to pole z = -half_height - radius)
    for st in range(hemi_stacks + 1):
        phi = 0.5 * math.pi + 0.5 * math.pi * (st / hemi_stacks)
        nr = math.sin(phi)
        nz = math.cos(phi)
        rings.append((-half_height + radius * nz, radius * nr, nz, nr))

    total_rings = len(rings)
    for ri, (z, rr, nz, nr) in enumerate(rings):
        v = ri / max(total_rings - 1, 1)
        for sl in range(slices + 1):
            u = sl / slices
            ang = 2.0 * math.pi * u
            ca, sa = math.cos(ang), math.sin(ang)
            pos.append((rr * ca, rr * sa, z))
            nrm.append((nr * ca, nr * sa, nz))
            uvs.append((u, v))
    stride = slices + 1
    for ri in range(total_rings - 1):
        for sl in range(slices):
            a = ri * stride + sl
            b = a + stride
            idx.extend([a, b, a + 1, a + 1, b, b + 1])
    return (
        np.asarray(pos, dtype=np.float32),
        np.asarray(nrm, dtype=np.float32),
        np.asarray(uvs, dtype=np.float32),
        np.asarray(idx, dtype=np.uint32),
    )


def _build_cone(radius: float, half_height: float, slices: int = 24) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Z-aligned cone with tip at +half_height and circular base of `radius` at -half_height."""
    pos, nrm, uvs, idx = [], [], [], []
    height = max(2.0 * half_height, 1e-5)
    slope = radius / height
    inv_len = 1.0 / math.sqrt(1.0 + slope * slope)
    nr, nz = inv_len, slope * inv_len
    for i in range(slices + 1):
        u = i / slices
        ang = 2.0 * math.pi * u
        ca, sa = math.cos(ang), math.sin(ang)
        pos.append((radius * ca, radius * sa, -half_height))
        nrm.append((nr * ca, nr * sa, nz))
        uvs.append((u, 0.0))
        pos.append((0.0, 0.0, half_height))
        nrm.append((nr * ca, nr * sa, nz))
        uvs.append((u, 1.0))
    for i in range(slices):
        b = i * 2
        idx.extend([b, b + 2, b + 1])
    bot_center = len(pos)
    pos.append((0.0, 0.0, -half_height))
    nrm.append((0.0, 0.0, -1.0))
    uvs.append((0.5, 0.5))
    bot_ring = len(pos)
    for i in range(slices):
        ang = 2.0 * math.pi * i / slices
        ca, sa = math.cos(ang), math.sin(ang)
        pos.append((radius * ca, radius * sa, -half_height))
        nrm.append((0.0, 0.0, -1.0))
        uvs.append((0.5 + 0.5 * ca, 0.5 + 0.5 * sa))
    for i in range(slices):
        idx.extend([bot_center, bot_ring + ((i + 1) % slices), bot_ring + i])
    return (
        np.asarray(pos, dtype=np.float32),
        np.asarray(nrm, dtype=np.float32),
        np.asarray(uvs, dtype=np.float32),
        np.asarray(idx, dtype=np.uint32),
    )


# ── Camera & Transform Math Helpers ──

def quat_xyzw_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert quaternion(s) `(..., 4)` in `(x, y, z, w)` order to `(..., 3, 3)` rotation matrix."""
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    n = np.sqrt(x * x + y * y + z * z + w * w)
    n = np.where(n > 1e-8, n, 1.0)
    x, y, z, w = x / n, y / n, z / n, w / n
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    out = np.empty((*q.shape[:-1], 3, 3), dtype=np.float32)
    out[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
    out[..., 0, 1] = 2.0 * (xy - wz)
    out[..., 0, 2] = 2.0 * (xz + wy)
    out[..., 1, 0] = 2.0 * (xy + wz)
    out[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
    out[..., 1, 2] = 2.0 * (yz - wx)
    out[..., 2, 0] = 2.0 * (xz - wy)
    out[..., 2, 1] = 2.0 * (yz + wx)
    out[..., 2, 2] = 1.0 - 2.0 * (xx + yy)
    return out


def quat_mul_xyzw(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of quaternions `(..., 4)` in `(x, y, z, w)` order."""
    x1, y1, z1, w1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    x2, y2, z2, w2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        axis=-1,
    ).astype(np.float32)


def build_camera_matrices_glsl(
    pos_w: np.ndarray,
    quat_world_xyzw: np.ndarray,
    intrinsic_3x3: np.ndarray,
    width: int,
    height: int,
    near: float = 0.05,
    far: float = 1000.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute column-major GLSL `invView`, `invProj`, `viewProj` float32[16] arrays.

    Matches Isaac Lab's world camera convention (+X forward, +Z up) converted to OpenGL
    (-Z forward, +Y up) via `q_gl = quat_world * (0.5, -0.5, -0.5, 0.5)`.
    """
    q_world_to_gl = np.array([0.5, -0.5, -0.5, 0.5], dtype=np.float32)
    q_gl = quat_mul_xyzw(np.asarray(quat_world_xyzw, dtype=np.float32), q_world_to_gl)
    rot_c2w = quat_xyzw_to_rotmat(q_gl)

    inv_view = np.eye(4, dtype=np.float64)
    inv_view[:3, :3] = rot_c2w.astype(np.float64)
    inv_view[:3, 3] = np.asarray(pos_w, dtype=np.float64)

    view = np.eye(4, dtype=np.float64)
    view[:3, :3] = rot_c2w.T.astype(np.float64)
    view[:3, 3] = -rot_c2w.T.astype(np.float64) @ np.asarray(pos_w, dtype=np.float64)

    fx = float(intrinsic_3x3[0, 0]) if abs(float(intrinsic_3x3[0, 0])) > 1e-5 else float(width)
    fy = float(intrinsic_3x3[1, 1]) if abs(float(intrinsic_3x3[1, 1])) > 1e-5 else float(height)
    cx = float(intrinsic_3x3[0, 2]) if float(intrinsic_3x3[0, 2]) > 0.0 else 0.5 * float(width)
    cy = float(intrinsic_3x3[1, 2]) if float(intrinsic_3x3[1, 2]) > 0.0 else 0.5 * float(height)
    n = max(float(near), 1e-4)
    f = max(float(far), n + 1.0)

    proj = np.zeros((4, 4), dtype=np.float64)
    proj[0, 0] = 2.0 * fx / float(width)
    proj[0, 2] = 1.0 - 2.0 * cx / float(width)
    proj[1, 1] = 2.0 * fy / float(height)
    proj[1, 2] = 2.0 * cy / float(height) - 1.0
    proj[2, 2] = -(f + n) / (f - n)
    proj[2, 3] = -(2.0 * f * n) / (f - n)
    proj[3, 2] = -1.0

    inv_proj = np.linalg.inv(proj)
    view_proj = proj @ view

    # GLSL mat4 is column-major -> flatten transpose.
    inv_view16 = np.ascontiguousarray(inv_view.T, dtype=np.float32).ravel()
    inv_proj16 = np.ascontiguousarray(inv_proj.T, dtype=np.float32).ravel()
    view_proj16 = np.ascontiguousarray(view_proj.T, dtype=np.float32).ravel()
    return inv_view16, inv_proj16, view_proj16


def build_camera_matrices_glsl_batch(
    positions_w: np.ndarray,
    quats_world_xyzw: np.ndarray,
    intrinsics_3x3: np.ndarray,
    width: int,
    height: int,
    near: float = 0.05,
    far: float = 1000.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized column-major GLSL `(N, 16)` `invViews`, `invProjs`, `viewProjs` for multi-view batching."""
    pos = np.asarray(positions_w, dtype=np.float64)
    quats = np.asarray(quats_world_xyzw, dtype=np.float32)
    intr = np.asarray(intrinsics_3x3, dtype=np.float64)
    n_views = int(pos.shape[0])

    q_world_to_gl = np.broadcast_to(np.array([0.5, -0.5, -0.5, 0.5], dtype=np.float32), (n_views, 4))
    q_gl = quat_mul_xyzw(quats, q_world_to_gl)
    rot_c2w = quat_xyzw_to_rotmat(q_gl).astype(np.float64)  # (N, 3, 3)

    inv_view = np.broadcast_to(np.eye(4, dtype=np.float64), (n_views, 4, 4)).copy()
    inv_view[:, :3, :3] = rot_c2w
    inv_view[:, :3, 3] = pos

    rot_t = np.swapaxes(rot_c2w, 1, 2)
    view = np.broadcast_to(np.eye(4, dtype=np.float64), (n_views, 4, 4)).copy()
    view[:, :3, :3] = rot_t
    view[:, :3, 3] = -np.einsum("nij,nj->ni", rot_t, pos)

    fx = np.where(np.abs(intr[:, 0, 0]) > 1e-5, intr[:, 0, 0], float(width))
    fy = np.where(np.abs(intr[:, 1, 1]) > 1e-5, intr[:, 1, 1], float(height))
    cx = np.where(intr[:, 0, 2] > 0.0, intr[:, 0, 2], 0.5 * float(width))
    cy = np.where(intr[:, 1, 2] > 0.0, intr[:, 1, 2], 0.5 * float(height))
    n = max(float(near), 1e-4)
    f = max(float(far), n + 1.0)

    proj = np.zeros((n_views, 4, 4), dtype=np.float64)
    proj[:, 0, 0] = 2.0 * fx / float(width)
    proj[:, 0, 2] = 1.0 - 2.0 * cx / float(width)
    proj[:, 1, 1] = 2.0 * fy / float(height)
    proj[:, 1, 2] = 2.0 * cy / float(height) - 1.0
    proj[:, 2, 2] = -(f + n) / (f - n)
    proj[:, 2, 3] = -(2.0 * f * n) / (f - n)
    proj[:, 3, 2] = -1.0

    inv_proj = np.linalg.inv(proj)
    view_proj = proj @ view

    inv_views16 = np.ascontiguousarray(np.swapaxes(inv_view, 1, 2), dtype=np.float32).reshape(n_views, 16)
    inv_projs16 = np.ascontiguousarray(np.swapaxes(inv_proj, 1, 2), dtype=np.float32).reshape(n_views, 16)
    view_projs16 = np.ascontiguousarray(np.swapaxes(view_proj, 1, 2), dtype=np.float32).reshape(n_views, 16)
    return inv_views16, inv_projs16, view_projs16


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


def _maybe_stop_viewport_updates() -> bool:
    """``ISAAC_RADEON_PT_VIEWPORT_UPDATES=0``: stop the Kit viewport's own frames. Under Kit every app update renders
    the viewport through the active Hydra delegate as well, which nothing looks at in a headless camera run. Left on
    by default, because ``render_mode="rgb_array"`` (``--video``) reads the viewport."""
    if os.environ.get("ISAAC_RADEON_PT_VIEWPORT_UPDATES", "").strip().lower() not in ("0", "false", "off"):
        return False
    try:
        from omni.kit.viewport.utility import get_active_viewport  # type: ignore

        viewport = get_active_viewport()
        if viewport is None:
            return False
        viewport.updates_enabled = False
        logger.info("RadeonPathTracerRenderer: Kit viewport updates are off (ISAAC_RADEON_PT_VIEWPORT_UPDATES=0).")
        return True
    except Exception:
        return False


def _mesh_vertex_mark(vertices: Any) -> tuple[int, int] | None:
    """Fingerprint of a mesh's vertex array (count, CRC-32 of the float32 data), or None if it cannot be read."""
    try:
        arr = np.ascontiguousarray(vertices, dtype=np.float32)
        return (int(arr.size), zlib.crc32(memoryview(arr).cast("B")))
    except Exception:
        return None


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


# ── Isaac Lab Renderer Implementation (loaded when isaaclab is available) ──

try:
    import warp as wp
    from isaaclab.renderers import BaseRenderer, RenderBufferKind, RenderBufferSpec
    from isaaclab.renderers.camera_render_spec import CameraRenderSpec
    from isaaclab.renderers.renderer_cfg import RendererCfg
    from isaaclab.scene_data import REQUIRES_STAGE_AND_MODEL, SceneDataFormat
    from isaaclab.sim import SimulationContext
    from isaaclab.utils import configclass

    _ISAACLAB_AVAILABLE = True
except Exception:
    _ISAACLAB_AVAILABLE = False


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


_WARNED: set[str] = set()


def _warn_once(key: str, message: str) -> None:
    if key not in _WARNED:
        _WARNED.add(key)
        print(f"[isaac-radeon] RadeonPathTracerRenderer: {message}", flush=True)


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


if _ISAACLAB_AVAILABLE:

    @configclass
    class RadeonPathTracerRendererCfg(RendererCfg):
        """Configuration for the kitless AMD Radeon Vulkan Hardware Path Tracer renderer."""

        class_type: type[RadeonPathTracerRenderer] | str = (
            "compat.isaaclab_radeon_renderer:RadeonPathTracerRenderer"
        )
        """Renderer implementation class."""

        renderer_type: str = "radeon_pathtracer"
        """Type identifier for Radeon Vulkan path tracer renderer (100% kitless)."""

        launcher_type: ClassVar[str | None] = None
        """Kitless: requires no Isaac Sim Kit or OVRTX launcher."""

        cloning_contexts: tuple[type | str, ...] = ("isaaclab_newton.cloner:NewtonReplicateContext",)
        """Clone contexts that populate the shared Newton model across environments."""

        samples_per_frame: int = 2
        """Path-tracing samples per pixel per render call (2-4 recommended for realtime RL)."""

        max_bounces: int = 4
        """Maximum indirect path bounces (diffuse + specular GI)."""

        enable_denoise: bool = True
        """Enable SVGF spatial/temporal denoising + FXAA on Vulkan."""

        exposure: float = 1.0
        """Linear exposure multiplier before ACES filmic tone mapping."""

        enable_textures: bool = True
        """Upload mesh textures from Newton model into Vulkan bindless texture array."""

        max_distance: float = 1000.0
        """Maximum ray distance [m] used as fallback far clip."""

        depth_clipping_behavior: Literal["max", "zero", "none"] = "none"
        """Background depth sentinel behavior for misses beyond the far plane."""

        create_default_light: bool = True
        """Use a physically-based 2-light studio + sky dome when no UsdLux lights exist."""

        batch_views: bool = True
        """Batch multi-environment cameras into one atlas Vulkan dispatch via `rpt_render_batch`."""

        render_scale: float = 1.0
        """Internal path-tracing render scale in [0.5, 1.0] (1.0 = native, 0.67 = 1080p 60 FPS upscaled)."""

        engine_group: str = ""
        """Label that separates engines. Cameras with equal configs share one renderer, and so one engine, and an
        engine holds render targets for one tile size: when cameras of different resolutions share it, every camera
        call frees and reallocates all of them and drops the temporal history. Configs that differ in this label get
        a renderer, an engine and a scene upload each; use one label per camera resolution."""

        temporal_history: bool = True
        """Keep the previous frame for the engine's temporal accumulation and reuse (its default). False renders
        every frame from scratch: a frame then depends on the scene state alone and nothing carries over a reset,
        at the price of more noise at the same sample count."""

        def supported_output_types(self) -> dict[RenderBufferKind, RenderBufferSpec]:
            out = {
                RenderBufferKind.RGBA: RenderBufferSpec(4, wp.uint8),
                RenderBufferKind.RGB: RenderBufferSpec(3, wp.uint8),
                RenderBufferKind.RGB_HDR: RenderBufferSpec(3, wp.float32),
                RenderBufferKind.ALBEDO: RenderBufferSpec(4, wp.uint8),
                RenderBufferKind.DEPTH: RenderBufferSpec(1, wp.float32),
                RenderBufferKind.DISTANCE_TO_CAMERA: RenderBufferSpec(1, wp.float32),
                RenderBufferKind.DISTANCE_TO_IMAGE_PLANE: RenderBufferSpec(1, wp.float32),
                RenderBufferKind.NORMALS: RenderBufferSpec(3, wp.float32),
                RenderBufferKind.INSTANCE_ID_SEGMENTATION_FAST: RenderBufferSpec(1, wp.int32),
            }
            sem_kind = getattr(RenderBufferKind, "SEMANTIC_SEGMENTATION", None)
            if sem_kind is not None:
                out[sem_kind] = RenderBufferSpec(1, wp.int32)
            return out


    @dataclass
    class _ShapeInstanceRecord:
        shape_index: int
        body_index: int
        local_pos: np.ndarray  # (3,) float32
        local_quat: np.ndarray  # (4,) float32 xyzw
        scale_vec: np.ndarray  # (3,) float32 (baked into transform for unit primitives/meshes)


    class _RadeonRenderData:
        """Per-camera state owned by `RadeonPathTracerRenderer`."""

        def __init__(self, spec: CameraRenderSpec) -> None:
            self.width: int = int(spec.cfg.width)
            self.height: int = int(spec.cfg.height)
            spawn = spec.cfg.spawn
            clip = spawn.clipping_range if spawn is not None else None
            self.near_clip: float = float(clip[0]) if clip is not None else 0.05
            self.far_clip: float | None = float(clip[1]) if clip is not None else None
            self.output_data: dict[str, Any] = {}
            self.positions_np: np.ndarray | None = None
            self.orientations_np: np.ndarray | None = None
            self.intrinsics_np: np.ndarray | None = None
            self.cos_theta_cache: dict[tuple[float, float, float, float], Any] = {}
            self.lens_model: dict[str, Any] | None = _lens_model_from_camera_cfg(spec.cfg, self.width, self.height)


    class RadeonPathTracerRenderer(BaseRenderer):
        """Kitless AMD Radeon Vulkan `VK_KHR_ray_query` Path Tracer backend for Isaac Lab v3.0.0."""

        def __init__(self, cfg: RadeonPathTracerRendererCfg) -> None:
            self.cfg = cfg
            self._stage: Any = None
            self.backend: Any = None
            self._scene_data_provider: Any = None
            self._transform_mapping: Any = None
            self._lib: ctypes.CDLL | None = None
            self._engine: int = 0
            self._hip: ctypes.CDLL | None = None
            self._mapped_aovs: dict[tuple[Any, ...], MappedAovHandle] = {}
            self._scene_uploaded: bool = False
            self._instances: list[_ShapeInstanceRecord] = []
            self._shape_local_pos: np.ndarray | None = None
            self._shape_local_quat: np.ndarray | None = None
            self._shape_body_idx: np.ndarray | None = None
            self._shape_scale_mat: np.ndarray | None = None
            self._last_transforms_ts: int = -1
            self._last_render_stats: dict[str, float | int] = {}
            self._materials_cpu: list[RptMaterialDesc] = []
            self._lights_cpu: list[RptLightDesc] = []
            self._dome_tint_cpu: tuple[float, float, float] = (0.72, 0.82, 0.96)
            self._hdri_yaw_rad: float = 0.0
            self._deformable_mesh_refs: list[tuple[int, Any, int]] = []
            # id(mesh source) -> fingerprint of the vertices the engine holds (see update_geometries)
            self._mesh_vertex_marks: dict[int, tuple[int, int]] = {}
            self._always_upload_mesh_vertices = os.environ.get(
                "ISAAC_RADEON_PT_ALWAYS_UPLOAD_MESHES", ""
            ).strip().lower() in ("1", "true", "on")
            self._semantic_class_lut_gpu: Any = None
            self._gpu_xform_cache: dict[str, Any] = {}

            from isaaclab_newton.physics import NewtonBackendCfg

            # here, not at module import: this module is first imported while configs resolve, before Kit (and pxr)
            # exist, and an early `import newton` would cache "no USD support"
            _install_render_model_import_guard()

            sim = SimulationContext.instance()
            self.newton_cfg = NewtonBackendCfg(physics_cfg=sim.cfg.physics, device=sim.device)
            requires_stage, requires_model = REQUIRES_STAGE_AND_MODEL["newton_warp"]
            sim.requires_usd_stage |= requires_stage
            sim.requires_newton_model |= requires_model

        def initialize(self) -> None:
            sim = SimulationContext.instance()
            self.backend = sim.get_or_create_backend(self.newton_cfg)
            self._scene_data_provider = sim.get_scene_data_provider()
            # The physics backend does not have to publish every body of the render model: under Kit + PhysX, bodies
            # that are static, kinematic props or have their rigid body disabled are in the Newton render model but
            # not among the published transforms. Map those to None (create_mapping raises KeyError on a named body
            # without a source) and keep them at the model's rest pose.
            body_labels = list(self.backend.model.body_label)
            published = set(getattr(self._scene_data_provider.backend, "transform_paths", None) or body_labels)
            mapped_labels = [label if label in published else None for label in body_labels]
            self._unpublished_body_count = sum(1 for label in mapped_labels if label is None)
            self._rest_pose_buffer = None
            if self._unpublished_body_count:
                logger.info(
                    "RadeonPathTracerRenderer: %d of %d render-model bodies are not published by the physics backend;"
                    " they stay at their rest pose.", self._unpublished_body_count, len(body_labels),
                )
                self._rest_pose_buffer = wp.clone(self.backend.model.body_q)
            self._transform_mapping = self._scene_data_provider.create_mapping(mapped_labels)
            self._static_usd_scale0 = self._static_usd_scales_now()  # as the model was built from the stage
            _maybe_stop_viewport_updates()

            lib_path, spv, denoise_spv, aa_spv, gi_spv = resolve_engine_artifacts()
            self._lib = _load_engine_library(lib_path)
            self._engine = self._lib.rpt_create(
                str(spv).encode("utf-8"),
                str(denoise_spv).encode("utf-8") if denoise_spv.exists() else None,
                str(aa_spv).encode("utf-8") if aa_spv.exists() else None,
                str(gi_spv).encode("utf-8") if gi_spv.exists() else None,
            )
            if not self._engine:
                raise RuntimeError("rpt_create() failed to initialize Vulkan PathTracerEngine")
            dev_name = self._lib.rpt_device_name(self._engine).decode("utf-8", errors="replace")
            vk_bdf = self._lib.rpt_device_pci_bus_id(self._engine).decode("utf-8", errors="replace").strip().lower()
            logger.info("[RadeonPathTracerRenderer] Initialized kitless Vulkan path tracer on %s (PCI %s)", dev_name, vk_bdf)

            self._hip = _resolve_hip_library()
            import torch

            hip_dev = int(torch.cuda.current_device())
            self._hip.hipInit(0)
            self._hip.hipSetDevice(hip_dev)
            verify_vulkan_hip_device_coherence(
                self._hip,
                vk_bdf,
                hip_device=hip_dev,
                vk_device_name=dev_name,
                require_bdf=True,
            )
            self._vk_pci_bus_id = vk_bdf
            if hasattr(self._lib, "rpt_set_render_scale"):
                self._lib.rpt_set_render_scale(self._engine, ctypes.c_float(float(self.cfg.render_scale)))

        def _invalidate_mapped_aovs(self) -> None:
            if not self._mapped_aovs:
                return
            try:
                import torch

                if torch.cuda.is_available() and torch.cuda.is_initialized():
                    torch.cuda.synchronize()
            except Exception:
                pass
            while self._mapped_aovs:
                _, h = self._mapped_aovs.popitem()
                h.close()

        def set_render_scale(self, scale: float) -> None:
            """Update internal path-tracing render scale in [0.5, 1.0] without rebuilding the scene."""
            f_scale = float(scale)
            if not math.isfinite(f_scale):
                return
            s = max(0.5, min(f_scale, 1.0))
            if abs(s - float(self.cfg.render_scale)) > 1e-6:
                self._invalidate_mapped_aovs()
            self.cfg.render_scale = s
            if self._lib is not None and self._engine and hasattr(self._lib, "rpt_set_render_scale"):
                self._lib.rpt_set_render_scale(self._engine, ctypes.c_float(s))

        def set_camera_distortion(
            self,
            *,
            model: str | int = 0,
            fx: float = 0.0,
            fy: float = 0.0,
            cx: float = 0.0,
            cy: float = 0.0,
            k1: float = 0.0,
            k2: float = 0.0,
            k3: float = 0.0,
            k4: float = 0.0,
            k5: float = 0.0,
            k6: float = 0.0,
            p1: float = 0.0,
            p2: float = 0.0,
            src_width: float = 0.0,
            src_height: float = 0.0,
            max_fov_rad: float = 1.56,
        ) -> bool:
            """Configure GPU hardware OpenCV Pinhole (1) or OpenCV Fisheye (2) lens distortion."""
            if isinstance(model, str):
                m_low = model.strip().lower()
                if m_low in ("opencvpinhole", "pinhole", "plumb_bob", "rational_polynomial"):
                    m_id = 1
                elif m_low in ("opencvfisheye", "fisheye", "equidistant", "kannala_brandt"):
                    m_id = 2
                else:
                    m_id = 0
            else:
                m_id = int(model) if int(model) in (1, 2) else 0
            if self._lib is None or not self._engine or not hasattr(self._lib, "rpt_set_camera_distortion"):
                return False
            return bool(
                self._lib.rpt_set_camera_distortion(
                    self._engine,
                    ctypes.c_int32(m_id),
                    ctypes.c_float(float(fx)),
                    ctypes.c_float(float(fy)),
                    ctypes.c_float(float(cx)),
                    ctypes.c_float(float(cy)),
                    ctypes.c_float(float(k1)),
                    ctypes.c_float(float(k2)),
                    ctypes.c_float(float(k3)),
                    ctypes.c_float(float(k4)),
                    ctypes.c_float(float(k5)),
                    ctypes.c_float(float(k6)),
                    ctypes.c_float(float(p1)),
                    ctypes.c_float(float(p2)),
                    ctypes.c_float(float(src_width)),
                    ctypes.c_float(float(src_height)),
                    ctypes.c_float(float(max_fov_rad)),
                )
            )

        def set_camera_clip_range(self, near_clip: float, far_clip: float) -> bool:
            """Configure camera primary-ray near/far clipping range in meters."""
            if self._lib is None or not self._engine or not hasattr(self._lib, "rpt_set_camera_clip_range"):
                return False
            return bool(
                self._lib.rpt_set_camera_clip_range(
                    self._engine,
                    ctypes.c_float(float(near_clip)),
                    ctypes.c_float(float(far_clip)),
                )
            )

        def set_semantic_class_map(self, prim_to_class_id: dict[int, int]) -> None:
            """Register a prim_id -> semantic class_id LUT evaluated directly on GPU."""
            import torch

            valid = {int(k): int(v) for k, v in (prim_to_class_id or {}).items() if int(k) >= 0}
            if not valid:
                self._semantic_class_lut_gpu = None
                return
            max_pid = max(valid)
            lut = torch.zeros(max_pid + 1, dtype=torch.int32, device="cuda")
            for pid, cid in valid.items():
                lut[pid] = cid
            self._semantic_class_lut_gpu = lut

        def randomize_materials(
            self,
            *,
            material_overrides: dict[int, dict[str, Any]] | None = None,
            albedo_scale: tuple[float, float] | None = None,
            roughness_range: tuple[float, float] | None = None,
            seed: int | None = None,
        ) -> bool:
            """In-place GPU material Domain Randomization (zero BLAS/TLAS rebuild)."""
            self._ensure_scene_uploaded()
            if not self._materials_cpu or not hasattr(self._lib, "rpt_update_materials"):
                return False
            rng = np.random.default_rng(seed)
            updated: list[RptMaterialDesc] = []
            for idx, base in enumerate(self._materials_cpu):
                md = RptMaterialDesc()
                ctypes.memmove(ctypes.byref(md), ctypes.byref(base), ctypes.sizeof(RptMaterialDesc))
                if albedo_scale is not None:
                    s = rng.uniform(float(albedo_scale[0]), float(albedo_scale[1]), size=3)
                    for c in range(3):
                        md.albedo[c] = float(np.clip(md.albedo[c] * s[c], 0.01, 1.0))
                if roughness_range is not None:
                    md.roughness = float(rng.uniform(float(roughness_range[0]), float(roughness_range[1])))
                if material_overrides and idx in material_overrides:
                    ov = material_overrides[idx]
                    if "albedo" in ov:
                        md.albedo[0], md.albedo[1], md.albedo[2] = [float(x) for x in ov["albedo"][:3]]
                    if "roughness" in ov:
                        md.roughness = float(ov["roughness"])
                    if "metallic" in ov:
                        md.metallic = float(ov["metallic"])
                    if "emissive" in ov:
                        md.emissive[0], md.emissive[1], md.emissive[2] = [float(x) for x in ov["emissive"][:3]]
                    if "emissive_strength" in ov:
                        md.emissive_strength = float(ov["emissive_strength"])
                updated.append(md)
            arr = (RptMaterialDesc * len(updated))(*updated)
            ok = self._lib.rpt_update_materials(self._engine, len(updated), arr) == 1
            if ok:
                self._materials_cpu = updated
            return ok

        def _usd_look_signature_now(self) -> tuple[Any, ...] | None:
            """Values of the USD attributes that decide materials and lights; cheap enough to read every frame."""
            slots = getattr(self, "_usd_look_slots", None)
            stage = getattr(self, "_stage", None)
            if slots is None or stage is None:
                return None
            watch = getattr(self, "_usd_look_watch", None)
            if watch is None:
                from pxr import Usd  # type: ignore

                mat_attrs: list[Any] = []
                for mpath in slots:
                    mprim = stage.GetPrimAtPath(mpath)
                    if not mprim or not mprim.IsValid():
                        continue
                    for sp in Usd.PrimRange(mprim):  # the material and its shaders
                        for a in sp.GetAttributes():
                            name = a.GetName()
                            if name.startswith("inputs:") and "texture" not in name and "image" not in name:
                                mat_attrs.append(a)
                light_attrs: list[Any] = []
                for prim in stage.Traverse():
                    if "Light" in prim.GetTypeName():
                        light_attrs.extend(
                            a for a in prim.GetAttributes()
                            if a.GetName().startswith("inputs:") or a.GetName() == "visibility"
                        )
                watch = self._usd_look_watch = (mat_attrs, light_attrs)

            def _val(a: Any) -> Any:
                v = a.Get()
                if hasattr(v, "path"):
                    return str(v.path)
                return tuple(v) if hasattr(v, "__len__") and not isinstance(v, str) else v

            return (tuple(_val(a) for a in watch[0]), tuple(_val(a) for a in watch[1]))

        def _static_usd_scales_now(self) -> dict[str, np.ndarray]:
            """USD world scale of the prim behind each static shape of the render model. The model stores a shape's
            size once, when it is built; an event that resizes a static prim afterwards (xformOp:scale on a unit
            cube) is followed through the ratio to this."""
            out: dict[str, np.ndarray] = {}
            try:
                from pxr import UsdGeom  # type: ignore

                stage = self._stage
                if stage is None:
                    from isaaclab.sim import get_current_stage

                    stage = get_current_stage()
                model = self.backend.model
                labels = list(getattr(model, "shape_label", None) or [])
                bodies = model.shape_body.numpy()
                cache = UsdGeom.XformCache()
                for si, lbl in enumerate(labels):
                    if si < len(bodies) and int(bodies[si]) < 0 and str(lbl) not in out:
                        sc = _usd_world_scale(stage, str(lbl), cache)
                        if sc is not None:
                            out[str(lbl)] = sc
            except Exception as exc:
                _warn_once("usd-scale", f"static prim sizes are not followed ({exc!r})")
            return out

        def _usd_structure_now(self) -> tuple[Any, ...]:
            """What a material or light value update cannot express: which prims are drawn, which material each one
            resolves to, and the dome texture."""
            labels, flags, use_visibility, is_static = self._usd_struct_inputs
            stage = self._stage
            mask = _usd_shape_draw_mask(stage, labels, flags) if use_visibility else None
            mask = tuple(mask) if mask is not None else tuple(flags)
            mats: dict[str, Any] = {}
            xform_cache = None
            for lbl, drawn, static in zip(labels, mask, is_static):
                if drawn and lbl not in mats:
                    mp = _bound_material_prim(stage, lbl)
                    pose = None
                    if static:  # a static prim's pose is fixed at upload
                        if xform_cache is None:
                            from pxr import UsdGeom  # type: ignore

                            xform_cache = UsdGeom.XformCache()
                        wp_pose = _usd_world_pose(stage, lbl, xform_cache)
                        if wp_pose is not None:
                            wp_scale = _usd_world_scale(stage, lbl, xform_cache)
                            pose = tuple(
                                round(float(v), 5)
                                for v in (*wp_pose[0], *wp_pose[1], *(wp_scale if wp_scale is not None else ()))
                            )
                    mats[lbl] = (str(mp.GetPath()) if mp is not None else None, pose)
            dome_attrs = getattr(self, "_usd_dome_texture_attrs", None)
            if dome_attrs is None:
                dome_attrs = []
                for prim in stage.Traverse():
                    if prim.GetTypeName() == "DomeLight":
                        for name in ("inputs:texture:file", "texture:file"):
                            a = prim.GetAttribute(name)
                            if a and a.IsValid():
                                dome_attrs.append(a)
                                break
                self._usd_dome_texture_attrs = dome_attrs
            dome = tuple(str(getattr(a.Get(), "path", a.Get())) for a in dome_attrs)
            return (mask, tuple(mats.items()), dome, _usd_dome_hidden_from_camera(stage))

        def _sync_usd_look(self) -> None:
            """Under a render-only model, follow what USD says after the scene upload: material and light values
            (colour, exposure and colour-temperature randomisation at reset) are pushed to the engine; a change of
            structure (a prim hidden or shown, a material rebound, another dome texture) uploads the scene again.
            Startup events can make such changes after the first upload."""
            if getattr(self, "_usd_look_slots", None) is None:
                return
            try:
                sig = self._usd_look_signature_now()
            except Exception as exc:
                _warn_once("usd-look", f"USD material and light tracking is off ({exc!r})")
                return
            last = getattr(self, "_usd_look_signature", None)
            self._usd_look_checks = getattr(self, "_usd_look_checks", 0) + 1
            if sig is None or (sig == last and self._usd_look_checks > 3):
                return
            if self._usd_struct_sig is not None and (sig != last or self._usd_look_checks <= 3):
                try:
                    struct = self._usd_structure_now()
                except Exception as exc:
                    struct = self._usd_struct_sig
                    _warn_once("usd-structure", f"USD structure tracking is off ({exc!r})")
                if struct != self._usd_struct_sig:
                    logger.info("RadeonPathTracerRenderer: the stage changed after the scene upload; uploading again.")
                    if os.environ.get("ISAAC_RADEON_PT_SCENE_DUMP"):
                        print("[isaac-radeon] stage changed after the scene upload; uploading again", flush=True)
                    refs = getattr(self, "_deformable_mesh_refs", None)
                    if refs is not None:
                        refs.clear()
                    self._mesh_vertex_marks.clear()
                    self._scene_uploaded = False
                    self._ensure_scene_uploaded()
                    self._usd_look_signature = self._usd_look_signature_now()
                    return
            if sig == last:
                return
            self._usd_look_signature = sig
            if last is None:
                return  # first frame: the upload just read these values
            stage = self._stage
            if sig[0] != last[0] and self._materials_cpu and hasattr(self._lib, "rpt_update_materials"):
                slots = self._usd_look_slots
                prims = [stage.GetPrimAtPath(m) for m in slots]
                props_by_mat = _extract_usd_pbr_materials(stage, [mp for mp in prims if mp and mp.IsValid()])
                updated: list[RptMaterialDesc] = []
                for base in self._materials_cpu:
                    md = RptMaterialDesc()
                    ctypes.memmove(ctypes.byref(md), ctypes.byref(base), ctypes.sizeof(RptMaterialDesc))
                    updated.append(md)
                for mpath, mids in slots.items():
                    props = props_by_mat.get(mpath) or {}
                    for mid, fallback_rgb in mids.items():
                        if mid >= len(updated):
                            continue
                        md = updated[mid]
                        rgb = props.get("albedo", fallback_rgb)
                        if rgb is not None:
                            md.albedo[0], md.albedo[1], md.albedo[2] = float(rgb[0]), float(rgb[1]), float(rgb[2])
                        md.roughness = float(props.get("roughness", 0.5))
                        md.metallic = float(props.get("metallic", 0.0))
                        md.transmission = float(props.get("transmission", 0.0))
                        em = props.get("emissive", (0.0, 0.0, 0.0))
                        md.emissive[0], md.emissive[1], md.emissive[2] = float(em[0]), float(em[1]), float(em[2])
                        md.emissive_strength = float(props.get("emissive_strength", 0.0))
                arr = (RptMaterialDesc * len(updated))(*updated)
                if self._lib.rpt_update_materials(self._engine, len(updated), arr) == 1:
                    self._materials_cpu = updated
            if sig[1] != last[1] and hasattr(self._lib, "rpt_update_lights"):
                lights, dome_tint, _ = _extract_usd_lights(stage, linear=True)  # only reached with the USD look
                if lights or not self._lights_cpu:
                    self.randomize_lighting(lights=lights, dome_tint=dome_tint)

        def randomize_lighting(
            self,
            *,
            dome_tint: tuple[float, float, float] | None = None,
            hdri_yaw_rad: float | None = None,
            lights: list[RptLightDesc] | None = None,
            key_intensity_scale: float | None = None,
            key_color: tuple[float, float, float] | None = None,
        ) -> bool:
            """In-place GPU lighting & HDRI yaw Domain Randomization (zero scene re-upload)."""
            self._ensure_scene_uploaded()
            if not hasattr(self._lib, "rpt_update_lights"):
                return False
            use_lights = list(lights) if lights is not None else list(self._lights_cpu)
            if use_lights and (key_intensity_scale is not None or key_color is not None):
                ld0 = RptLightDesc()
                ctypes.memmove(ctypes.byref(ld0), ctypes.byref(use_lights[0]), ctypes.sizeof(RptLightDesc))
                if key_intensity_scale is not None:
                    ld0.intensity = float(max(0.05, ld0.intensity * float(key_intensity_scale)))
                if key_color is not None:
                    ld0.color[0], ld0.color[1], ld0.color[2] = [float(x) for x in key_color[:3]]
                use_lights[0] = ld0
            use_dome = dome_tint if dome_tint is not None else self._dome_tint_cpu
            use_yaw = float(hdri_yaw_rad) if hdri_yaw_rad is not None else self._hdri_yaw_rad
            l_arr = (RptLightDesc * len(use_lights))(*use_lights) if use_lights else None
            d_arr = (ctypes.c_float * 3)(float(use_dome[0]), float(use_dome[1]), float(use_dome[2]))
            ok = self._lib.rpt_update_lights(self._engine, len(use_lights), l_arr, d_arr, ctypes.c_float(use_yaw)) == 1
            if ok:
                self._lights_cpu = use_lights
                self._dome_tint_cpu = (float(use_dome[0]), float(use_dome[1]), float(use_dome[2]))
                self._hdri_yaw_rad = use_yaw
            return ok

        def update_mesh_vertices(
            self,
            instance_idx: int,
            positions: np.ndarray,
            normals: np.ndarray | None = None,
        ) -> bool:
            """Update deformable mesh vertices in-place and trigger Vulkan BLAS refit."""
            self._ensure_scene_uploaded()
            if not hasattr(self._lib, "rpt_update_mesh_vertices"):
                return False
            pos = np.ascontiguousarray(positions, dtype=np.float32).reshape(-1, 3)
            nrm_ptr = None
            nrm_arr = None
            if normals is not None:
                nrm_arr = np.ascontiguousarray(normals, dtype=np.float32).reshape(-1, 3)
                if nrm_arr.shape[0] == pos.shape[0]:
                    nrm_ptr = nrm_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            ok = (
                self._lib.rpt_update_mesh_vertices(
                    self._engine,
                    ctypes.c_uint32(int(instance_idx)),
                    pos.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    nrm_ptr,
                    ctypes.c_uint32(int(pos.shape[0])),
                )
                == 1
            )
            return ok

        @property
        def visual_material_writer(self):
            return self.backend.create_visual_material_writer if self.backend is not None else None

        @property
        def last_render_stats(self) -> dict[str, float | int]:
            return dict(self._last_render_stats)

        def supported_output_types(self) -> dict[RenderBufferKind, RenderBufferSpec]:
            return self.cfg.supported_output_types()

        def prepare_cameras(self, stage: Any, spec: CameraRenderSpec) -> None:
            self._stage = stage

        def prepare_stage(self, stage: Any, num_envs: int) -> None:
            self._stage = stage

        def create_render_data(self, spec: CameraRenderSpec) -> _RadeonRenderData:
            return _RadeonRenderData(spec)

        def set_outputs(self, render_data: _RadeonRenderData, output_data: dict[str, Any]) -> None:
            render_data.output_data = dict(output_data)

        def update_transforms(self) -> None:
            pass

        def update_geometries(self) -> None:
            """Push changed mesh vertices (deformables) to the engine.

            Every mesh of the model is a candidate, and this is called once per camera per step, so vertices are
            sent only when they differ from what the engine holds: a rigid scene of 200 meshes otherwise pays 200
            vertex copies, normal rebuilds and BLAS refits per camera per step for nothing
            (``ISAAC_RADEON_PT_ALWAYS_UPLOAD_MESHES=1`` restores that)."""
            if not self._scene_uploaded or not self._deformable_mesh_refs:
                return
            always = self._always_upload_mesh_vertices
            marks = self._mesh_vertex_marks
            checked: dict[int, bool] = {}  # per mesh source, shared by the instances that draw it
            for inst_idx, mesh_src, expected_verts in self._deformable_mesh_refs:
                verts = getattr(mesh_src, "vertices", None)
                if verts is None:
                    continue
                if not always:
                    key = id(mesh_src)
                    changed = checked.get(key)
                    if changed is None:
                        mark = _mesh_vertex_mark(verts)
                        changed = mark is None or marks.get(key) != mark
                        if mark is not None:
                            marks[key] = mark
                        checked[key] = changed
                    if not changed:
                        continue
                v_arr = np.asarray(verts, dtype=np.float32).reshape(-1, 3)
                if v_arr.shape[0] != expected_verts:
                    continue
                n_src = getattr(mesh_src, "normals", None)
                n_arr = (
                    np.asarray(n_src, dtype=np.float32).reshape(-1, 3)
                    if (n_src is not None and len(n_src) == expected_verts)
                    else None
                )
                self.update_mesh_vertices(inst_idx, v_arr, n_arr)

        def update_camera(
            self,
            render_data: _RadeonRenderData,
            positions: Any,
            orientations: Any,
            intrinsics: Any,
        ) -> None:
            render_data.positions_np = positions.torch.detach().cpu().numpy().astype(np.float32, copy=False)
            render_data.orientations_np = orientations.torch.detach().cpu().numpy().astype(np.float32, copy=False)
            render_data.intrinsics_np = intrinsics.torch.detach().cpu().numpy().astype(np.float32, copy=False)

        def update_camera_intrinsics(self, render_data: _RadeonRenderData, intrinsics: Any, parameters: Any) -> None:
            render_data.intrinsics_np = intrinsics.numpy().astype(np.float32, copy=False)
            render_data.cos_theta_cache.clear()

        def _ensure_scene_uploaded(self) -> None:
            if self._scene_uploaded:
                return
            import newton

            model = self.backend.model
            shape_count = int(model.shape_count)
            shape_types = model.shape_type.numpy()
            shape_bodies = model.shape_body.numpy()
            shape_xforms = model.shape_transform.numpy()  # (S, 7): px, py, pz, qx, qy, qz, qw
            shape_scales = model.shape_scale.numpy()      # (S, 3)
            shape_flags = model.shape_flags.numpy() if model.shape_flags is not None else None
            shape_colors = model.shape_color.numpy() if model.shape_color is not None else None
            shape_sources = model.shape_source
            body_q = self.backend.state_0.body_q.numpy() if (self.backend.state_0 is not None and model.body_count > 0) else None

            # Upload unique mesh textures (if enabled).
            tex_rgba_arrays: list[np.ndarray] = []
            tex_widths: list[int] = []
            tex_heights: list[int] = []
            tex_is_srgb: list[int] = []
            tex_hash_to_id: dict[Any, int] = {}
            if self.cfg.enable_textures:
                try:
                    from newton._src.sensors.warp_raytrace.textures import load_texture, normalize_texture
                except Exception:
                    load_texture = normalize_texture = None
                if load_texture is not None and normalize_texture is not None:
                    for src in shape_sources:
                        if isinstance(src, newton.Mesh) and src.texture is not None:
                            th = getattr(src, "texture_hash", id(src.texture))
                            if th in tex_hash_to_id:
                                continue
                            try:
                                pix = load_texture(src.texture)
                                if pix is None:
                                    continue
                                pix = normalize_texture(pix, require_channels=True)
                                rgba_f = np.ascontiguousarray(pix.astype(np.float32) / 255.0)
                                tex_hash_to_id[th] = len(tex_rgba_arrays)
                                tex_rgba_arrays.append(rgba_f)
                                tex_heights.append(int(rgba_f.shape[0]))
                                tex_widths.append(int(rgba_f.shape[1]))
                                tex_is_srgb.append(1)
                            except Exception:
                                pass

            usd_look_mode = os.environ.get("ISAAC_RADEON_PT_USD_LOOK", "auto").strip().lower()
            usd_look = self._stage is not None and (
                usd_look_mode in ("1", "true", "on") or (usd_look_mode == "auto" and not _physics_is_newton())
            )
            lights, dome_tint, dome_hdri_path = _extract_usd_lights(self._stage, linear=usd_look)
            # the engine always shows its environment to primary rays; where USD hides the dome from cameras, pixels
            # whose primary ray left the scene are blacked out after the render
            self._hide_env_from_camera = bool(usd_look and _usd_dome_hidden_from_camera(self._stage))
            if not lights and self.cfg.create_default_light:
                lights, dome_tint = _default_studio_lights()

            env_tex_id = -1
            if self.cfg.enable_textures and dome_hdri_path is not None:
                hdri_rgba = _load_image_rgba32f(dome_hdri_path)
                if hdri_rgba is not None:
                    env_tex_id = len(tex_rgba_arrays)
                    tex_rgba_arrays.append(hdri_rgba)
                    tex_heights.append(int(hdri_rgba.shape[0]))
                    tex_widths.append(int(hdri_rgba.shape[1]))
                    tex_is_srgb.append(0 if dome_hdri_path.lower().endswith((".hdr", ".exr")) else 1)

            usd_mat_map = _extract_usd_pbr_materials(self._stage)
            usd_tex_path_to_id: dict[str, int] = {}
            if self.cfg.enable_textures and usd_mat_map:
                for props in usd_mat_map.values():
                    for tkey, is_srgb_slot in (
                        ("albedo_tex", 1),
                        ("normal_tex", 0),
                        ("roughness_tex", 0),
                        ("metallic_tex", 0),
                        ("opacity_tex", 0),
                        ("emissive_tex", 1),
                        ("ao_tex", 0),
                    ):
                        tpath = props.get(tkey)
                        if not tpath or tpath in usd_tex_path_to_id:
                            continue
                        img_rgba = _load_image_rgba32f(tpath)
                        if img_rgba is not None:
                            usd_tex_path_to_id[tpath] = len(tex_rgba_arrays)
                            tex_rgba_arrays.append(img_rgba)
                            tex_heights.append(int(img_rgba.shape[0]))
                            tex_widths.append(int(img_rgba.shape[1]))
                            tex_is_srgb.append(is_srgb_slot)

            if tex_rgba_arrays:
                n_tex = len(tex_rgba_arrays)
                w_arr = (ctypes.c_uint32 * n_tex)(*tex_widths)
                h_arr = (ctypes.c_uint32 * n_tex)(*tex_heights)
                s_arr = (ctypes.c_uint32 * n_tex)(*tex_is_srgb)
                p_arr = (ctypes.POINTER(ctypes.c_float) * n_tex)(
                    *[a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for a in tex_rgba_arrays]
                )
                self._lib.rpt_upload_textures(self._engine, n_tex, w_arr, h_arr, s_arr, p_arr, env_tex_id)

            shape_labels = list(getattr(model, "shape_label", []) or [])

            # Deduplicated geometry & material caches (keep numpy backing arrays alive until upload finishes).
            geom_cache: dict[tuple[Any, ...], tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
            next_geom_key = 100
            mat_cache: dict[tuple[Any, ...], int] = {}
            mat_descs: list[RptMaterialDesc] = []
            mesh_descs: list[RptMeshDesc] = []
            instances: list[_ShapeInstanceRecord] = []
            keep_alive: list[np.ndarray] = []

            unit_box = _build_unit_box()
            unit_sphere = _build_unit_sphere()
            unit_plane = _build_unit_plane()

            def _get_mat_id(
                rgb: tuple[float, float, float],
                roughness: float,
                metallic: float,
                tex_id: int,
                *,
                normal_tex_id: int = -1,
                roughness_tex_id: int = -1,
                metallic_tex_id: int = -1,
                opacity_tex_id: int = -1,
                emissive_tex_id: int = -1,
                ao_tex_id: int = -1,
                ior: float = 1.5,
                transmission: float = 0.0,
                clearcoat: float | None = None,
                emissive: tuple[float, float, float] = (0.0, 0.0, 0.0),
                emissive_strength: float = 0.0,
                slot: Any = None,
            ) -> int:
                cc = (0.08 if metallic < 0.5 else 0.0) if clearcoat is None else float(clearcoat)
                mkey = (
                    slot,
                    round(rgb[0], 3), round(rgb[1], 3), round(rgb[2], 3),
                    round(roughness, 3), round(metallic, 3), tex_id,
                    normal_tex_id, roughness_tex_id, metallic_tex_id,
                    opacity_tex_id, emissive_tex_id, ao_tex_id,
                    round(ior, 3), round(transmission, 3), round(cc, 3),
                    round(emissive[0], 3), round(emissive[1], 3), round(emissive[2], 3),
                    round(emissive_strength, 3),
                )
                if mkey in mat_cache:
                    return mat_cache[mkey]
                mid = len(mat_descs)
                md = RptMaterialDesc()
                md.albedo[0], md.albedo[1], md.albedo[2] = float(rgb[0]), float(rgb[1]), float(rgb[2])
                md.metallic = float(metallic)
                md.roughness = float(roughness)
                md.ior = float(ior)
                md.transmission = float(transmission)
                md.clearcoat = float(cc)
                md.emissive[0], md.emissive[1], md.emissive[2] = (
                    float(emissive[0]), float(emissive[1]), float(emissive[2])
                )
                md.emissive_strength = float(emissive_strength)
                md.tex_ids[0] = int(tex_id)
                md.tex_ids[1] = int(normal_tex_id)
                md.tex_ids[2] = int(roughness_tex_id)
                md.tex_ids[3] = int(metallic_tex_id)
                md.opacity_tex_id = int(opacity_tex_id)
                md.emissive_tex_id = int(emissive_tex_id)
                md.ao_tex_id = int(ao_tex_id)
                md.opacity_flags = 0
                md.opacity_const = 1.0
                md.opacity_threshold = 0.5
                md.bump_factor = 1.0
                md.ao_strength = 1.0
                mat_descs.append(md)
                mat_cache[mkey] = mid
                return mid

            look_mat_of_label: dict[str, str | None] = {}
            look_props: dict[str, dict[str, Any]] = {}
            look_slots: dict[str, dict[int, Any]] = {}

            visible_flag = int(newton.ShapeFlags.VISIBLE)
            flag_visible = [
                shape_flags is None or (int(shape_flags[si]) & visible_flag) != 0 for si in range(shape_count)
            ]
            draw_mask = flag_visible
            usd_visibility = os.environ.get("ISAAC_RADEON_PT_USD_VISIBILITY", "auto").strip().lower()
            if usd_visibility in ("1", "true", "on") or (usd_visibility == "auto" and not _physics_is_newton()):
                try:
                    draw_mask = _usd_shape_draw_mask(self._stage, shape_labels[:shape_count], flag_visible) or flag_visible
                except Exception:
                    draw_mask = flag_visible
            look_debug: dict[int, Any] = {}
            for si in range(shape_count):
                if not (draw_mask[si] if si < len(draw_mask) else flag_visible[si]):
                    continue
                gtype = int(shape_types[si])
                sx, sy, sz = float(shape_scales[si, 0]), float(shape_scales[si, 1]), float(shape_scales[si, 2])
                src = shape_sources[si] if si < len(shape_sources) else None
                tex_id = -1
                scale_for_xform = np.array([1.0, 1.0, 1.0], dtype=np.float32)

                if gtype == int(newton.GeoType.BOX):
                    gkey_id = ("box",)
                    if gkey_id not in geom_cache:
                        next_geom_key += 1
                        geom_cache[gkey_id] = (next_geom_key, *unit_box)
                    scale_for_xform = np.array([max(abs(sx), 1e-4), max(abs(sy), 1e-4), max(abs(sz), 1e-4)], dtype=np.float32)
                elif gtype == int(newton.GeoType.SPHERE):
                    gkey_id = ("sphere",)
                    if gkey_id not in geom_cache:
                        next_geom_key += 1
                        geom_cache[gkey_id] = (next_geom_key, *unit_sphere)
                    r = max(abs(sx), 1e-4)
                    scale_for_xform = np.array([r, r, r], dtype=np.float32)
                elif gtype == int(newton.GeoType.ELLIPSOID):
                    gkey_id = ("sphere",)
                    if gkey_id not in geom_cache:
                        next_geom_key += 1
                        geom_cache[gkey_id] = (next_geom_key, *unit_sphere)
                    scale_for_xform = np.array([max(abs(sx), 1e-4), max(abs(sy), 1e-4), max(abs(sz), 1e-4)], dtype=np.float32)
                elif gtype == int(newton.GeoType.PLANE):
                    gkey_id = ("plane",)
                    if gkey_id not in geom_cache:
                        next_geom_key += 1
                        geom_cache[gkey_id] = (next_geom_key, *unit_plane)
                    hx = 0.5 * sx if sx > 1e-4 else 120.0
                    hy = 0.5 * sy if sy > 1e-4 else 120.0
                    scale_for_xform = np.array([hx, hy, 1.0], dtype=np.float32)
                elif gtype == int(newton.GeoType.CYLINDER):
                    r, h = max(abs(sx), 1e-4), max(abs(sy), 1e-4)
                    gkey_id = ("cyl", round(r, 5), round(h, 5))
                    if gkey_id not in geom_cache:
                        next_geom_key += 1
                        geom_cache[gkey_id] = (next_geom_key, *_build_cylinder(r, h))
                elif gtype == int(newton.GeoType.CAPSULE):
                    r, h = max(abs(sx), 1e-4), max(abs(sy), 1e-4)
                    gkey_id = ("cap", round(r, 5), round(h, 5))
                    if gkey_id not in geom_cache:
                        next_geom_key += 1
                        geom_cache[gkey_id] = (next_geom_key, *_build_capsule(r, h))
                elif gtype == int(newton.GeoType.CONE):
                    r, h = max(abs(sx), 1e-4), max(abs(sy), 1e-4)
                    gkey_id = ("cone", round(r, 5), round(h, 5))
                    if gkey_id not in geom_cache:
                        next_geom_key += 1
                        geom_cache[gkey_id] = (next_geom_key, *_build_cone(r, h))
                elif gtype in (int(newton.GeoType.MESH), int(newton.GeoType.CONVEX_MESH), int(newton.GeoType.HFIELD)):
                    if not isinstance(src, newton.Mesh) or src.vertices is None or src.indices is None:
                        continue
                    gkey_id = ("mesh", id(src))
                    if gkey_id not in geom_cache:
                        next_geom_key += 1
                        v_arr = np.ascontiguousarray(src.vertices, dtype=np.float32).reshape(-1, 3)
                        i_arr = np.ascontiguousarray(src.indices, dtype=np.uint32).reshape(-1)
                        n_arr = (
                            np.ascontiguousarray(src.normals, dtype=np.float32).reshape(-1, 3)
                            if src.normals is not None and len(src.normals) == len(v_arr)
                            else np.zeros((0, 3), dtype=np.float32)
                        )
                        uv_arr = (
                            np.ascontiguousarray(src.uvs, dtype=np.float32).reshape(-1, 2)
                            if src.uvs is not None and len(src.uvs) == len(v_arr)
                            else np.zeros((0, 2), dtype=np.float32)
                        )
                        geom_cache[gkey_id] = (next_geom_key, v_arr, n_arr, uv_arr, i_arr)
                    if src.texture is not None:
                        th = getattr(src, "texture_hash", id(src.texture))
                        tex_id = tex_hash_to_id.get(th, -1)
                    scale_for_xform = np.array([sx, sy, sz], dtype=np.float32)
                else:
                    continue

                geom_key, pos_arr, nrm_arr, uv_arr, idx_arr = geom_cache[gkey_id]
                keep_alive.extend([pos_arr, nrm_arr, uv_arr, idx_arr])

                if shape_colors is not None:
                    c = shape_colors[si]
                    rgb = (float(c[0]), float(c[1]), float(c[2]))
                else:
                    rgb = (0.55, 0.58, 0.62)
                if gtype == int(newton.GeoType.PLANE):
                    # Subtle matte studio floor if Newton left ground plain white/near-white.
                    if rgb[0] > 0.72 and rgb[1] > 0.72 and rgb[2] > 0.72:
                        rgb = (0.34, 0.37, 0.42)
                    roughness, metallic = 0.65, 0.0
                else:
                    roughness, metallic = 0.36, 0.12

                usd_props: dict[str, Any] = {}
                look_slot = None
                if usd_look and si < len(shape_labels):
                    # Render-only model: take the look USD resolves for this prim, one engine material per USD
                    # material, so a change to that material (domain randomisation) can be pushed later.
                    lbl = str(shape_labels[si])
                    if lbl not in look_mat_of_label:
                        mp = _bound_material_prim(self._stage, lbl)
                        look_mat_of_label[lbl] = str(mp.GetPath()) if mp is not None else None
                        if mp is not None and look_mat_of_label[lbl] not in look_props:
                            look_props.update(_extract_usd_pbr_materials(self._stage, [mp]))
                    mpath = look_mat_of_label[lbl]
                    rgb = _srgb_to_linear(rgb)  # Newton / Isaac Lab shape colours are sRGB-encoded
                    if mpath is not None:
                        usd_props = dict(look_props.get(mpath) or {})
                        look_slot = ("usd", mpath, tex_id)
                        roughness, metallic = 0.5, 0.0  # UsdPreviewSurface / OmniPBR defaults
                        usd_props.setdefault("clearcoat", 0.0)
                elif usd_mat_map and si < len(shape_labels):
                    lbl = str(shape_labels[si])
                    usd_props = usd_mat_map.get(lbl, {})
                    if not usd_props and "/" in lbl:
                        # Check parent prim path for inherited material binding.
                        parent = lbl.rsplit("/", 1)[0]
                        usd_props = usd_mat_map.get(parent, {})
                if usd_props:
                    rgb = usd_props.get("albedo", rgb)
                    roughness = float(usd_props.get("roughness", roughness))
                    metallic = float(usd_props.get("metallic", metallic))
                    if tex_id < 0 and "albedo_tex" in usd_props:
                        tex_id = usd_tex_path_to_id.get(usd_props["albedo_tex"], -1)

                mat_id = _get_mat_id(
                    rgb,
                    roughness,
                    metallic,
                    tex_id,
                    normal_tex_id=usd_tex_path_to_id.get(usd_props.get("normal_tex", ""), -1),
                    roughness_tex_id=usd_tex_path_to_id.get(usd_props.get("roughness_tex", ""), -1),
                    metallic_tex_id=usd_tex_path_to_id.get(usd_props.get("metallic_tex", ""), -1),
                    opacity_tex_id=usd_tex_path_to_id.get(usd_props.get("opacity_tex", ""), -1),
                    emissive_tex_id=usd_tex_path_to_id.get(usd_props.get("emissive_tex", ""), -1),
                    ao_tex_id=usd_tex_path_to_id.get(usd_props.get("ao_tex", ""), -1),
                    ior=float(usd_props.get("ior", 1.5)),
                    transmission=float(usd_props.get("transmission", 0.0)),
                    clearcoat=usd_props.get("clearcoat"),
                    emissive=usd_props.get("emissive", (0.0, 0.0, 0.0)),
                    emissive_strength=float(usd_props.get("emissive_strength", 0.0)),
                    slot=look_slot,
                )
                if look_slot is not None:
                    look_slots.setdefault(look_slot[1], {})[mat_id] = (rgb if "albedo" not in usd_props else None)
                look_debug[si] = {
                    "material": look_slot[1] if look_slot is not None else None,
                    "albedo": [round(float(c), 4) for c in rgb],
                    "roughness": round(float(roughness), 3),
                    "metallic": round(float(metallic), 3),
                    "mat_id": int(mat_id),
                }

                body_idx = int(shape_bodies[si])
                l_pos = shape_xforms[si, :3].astype(np.float32).copy()
                l_quat = shape_xforms[si, 3:7].astype(np.float32).copy()
                if (
                    usd_look
                    and body_idx < 0
                    and si < len(shape_labels)
                    and gtype in (int(newton.GeoType.MESH), int(newton.GeoType.BOX), int(newton.GeoType.SPHERE))
                ):
                    # A static prim moved in USD after the model was built (a reset event turning a mat, say).
                    usd_pose = _usd_world_pose(self._stage, str(shape_labels[si]))
                    if usd_pose is not None:
                        l_pos, l_quat = usd_pose
                    scale0 = getattr(self, "_static_usd_scale0", {}).get(str(shape_labels[si]))
                    scale_now = _usd_world_scale(self._stage, str(shape_labels[si])) if scale0 is not None else None
                    if scale_now is not None and bool(np.all(scale0 > 1e-9)):
                        ratio = scale_now / scale0
                        if gtype == int(newton.GeoType.SPHERE):
                            ratio = np.full(3, float(ratio.mean()))
                        scale_for_xform = (scale_for_xform * ratio).astype(np.float32)
                if body_idx < 0:
                    look_debug[si]["static_pos"] = [round(float(v), 4) for v in l_pos]
                    look_debug[si]["scale"] = [round(float(v), 4) for v in scale_for_xform]
                inst_idx = len(instances)
                if isinstance(src, newton.Mesh) and src.vertices is not None:
                    self._deformable_mesh_refs.append((inst_idx, src, int(pos_arr.shape[0])))
                    if id(src) not in self._mesh_vertex_marks:
                        mark = _mesh_vertex_mark(src.vertices)
                        if mark is not None:
                            self._mesh_vertex_marks[id(src)] = mark

                instances.append(
                    _ShapeInstanceRecord(
                        shape_index=si,
                        body_index=body_idx,
                        local_pos=l_pos,
                        local_quat=l_quat,
                        scale_vec=scale_for_xform,
                    )
                )

                # Initial world transform = body_q[body_idx] * local_xform * diag(scale)
                w_pos, w_rot = self._compose_shape_pose(body_q, body_idx, l_pos, l_quat, scale_for_xform)

                md = RptMeshDesc()
                md.geometry_key = int(geom_key)
                md.positions = pos_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                md.normals = (
                    nrm_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                    if nrm_arr.size == pos_arr.size
                    else None
                )
                md.uvs = (
                    uv_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                    if uv_arr.shape[0] == pos_arr.shape[0]
                    else None
                )
                md.uvs1 = None
                md.display_colors = None
                md.num_verts = int(pos_arr.shape[0])
                md.indices = idx_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
                md.num_indices = int(idx_arr.size)
                md.material_id = int(mat_id)
                md.material_bound = 1
                md.prim_id = int(si)
                md.instance_id = int(body_idx if body_idx >= 0 else si)
                md.transform[0], md.transform[1], md.transform[2], md.transform[3] = (
                    float(w_rot[0, 0]), float(w_rot[0, 1]), float(w_rot[0, 2]), float(w_pos[0])
                )
                md.transform[4], md.transform[5], md.transform[6], md.transform[7] = (
                    float(w_rot[1, 0]), float(w_rot[1, 1]), float(w_rot[1, 2]), float(w_pos[1])
                )
                md.transform[8], md.transform[9], md.transform[10], md.transform[11] = (
                    float(w_rot[2, 0]), float(w_rot[2, 1]), float(w_rot[2, 2]), float(w_pos[2])
                )
                mesh_descs.append(md)

            if not mat_descs:
                _get_mat_id((0.6, 0.6, 0.6), 0.5, 0.0, -1)

            dump_path = os.environ.get("ISAAC_RADEON_PT_SCENE_DUMP", "").strip()
            if dump_path:
                try:
                    import json as _json

                    with open(dump_path, "w", encoding="utf-8") as _dump_fh:
                        _json.dump(
                            {
                                "shape_count": shape_count,
                                "body_count": int(model.body_count),
                                "lights": len(lights),
                                "light_list": [
                                    {"type": float(ld.type), "intensity": round(float(ld.intensity), 4),
                                     "color": [round(float(c), 3) for c in ld.color]}
                                    for ld in lights
                                ],
                                "dome_tint": list(dome_tint),
                                "dome_hdri": dome_hdri_path,
                                "dome_hdri_loaded": env_tex_id >= 0,
                                "dome_hidden_from_camera": bool(getattr(self, "_hide_env_from_camera", False)),
                                "usd_look": bool(usd_look),
                                "diagnosis": _scene_dump_diagnosis(self._stage, look_props),
                                "unpublished_bodies": int(getattr(self, "_unpublished_body_count", 0)),
                                "shapes": [
                                    {
                                        "i": si,
                                        "label": str(shape_labels[si]) if si < len(shape_labels) else "",
                                        "body": int(shape_bodies[si]),
                                        "type": int(shape_types[si]),
                                        "flag_visible": bool(flag_visible[si]),
                                        "drawn": bool(draw_mask[si]) if si < len(draw_mask) else bool(flag_visible[si]),
                                        **look_debug.get(si, {}),
                                    }
                                    for si in range(shape_count)
                                ],
                            },
                            _dump_fh,
                            indent=1,
                        )
                except Exception:
                    pass

            mesh_arr = (RptMeshDesc * len(mesh_descs))(*mesh_descs)
            mat_arr = (RptMaterialDesc * len(mat_descs))(*mat_descs)
            light_arr = (RptLightDesc * len(lights))(*lights) if lights else None
            dome_arr = (ctypes.c_float * 3)(*dome_tint)

            ok = self._lib.rpt_upload_scene(
                self._engine,
                len(mesh_descs),
                mesh_arr,
                len(mat_descs),
                mat_arr,
                len(lights),
                light_arr,
                dome_arr,
            )
            if ok != 1:
                raise RuntimeError("rpt_upload_scene() failed")

            self._materials_cpu = list(mat_descs)
            self._lights_cpu = list(lights)
            self._dome_tint_cpu = (float(dome_tint[0]), float(dome_tint[1]), float(dome_tint[2]))
            self._usd_look_slots = look_slots if usd_look else None
            self._usd_look_watch = None
            self._usd_look_signature = None
            self._usd_look_checks = 0
            self._usd_struct_inputs = (
                [str(lbl) for lbl in shape_labels[:shape_count]],
                list(flag_visible),
                draw_mask is not flag_visible,
                [int(b) < 0 for b in shape_bodies[:shape_count]],
            )
            self._usd_struct_sig = None
            if usd_look:
                try:
                    self._usd_struct_sig = self._usd_structure_now()
                except Exception as exc:
                    self._usd_struct_sig = None
                    _warn_once("usd-structure", f"USD structure tracking is off ({exc!r})")
            self._instances = instances
            self._gpu_xform_cache.clear()
            if instances:
                self._shape_body_idx = np.array([r.body_index for r in instances], dtype=np.int32)
                self._shape_local_pos = np.stack([r.local_pos for r in instances], axis=0)
                self._shape_local_quat = np.stack([r.local_quat for r in instances], axis=0)
                self._shape_scale_mat = np.stack([r.scale_vec for r in instances], axis=0)
            self._scene_uploaded = True

        @staticmethod
        def _compose_shape_pose(
            body_q: np.ndarray | None,
            body_idx: int,
            local_pos: np.ndarray,
            local_quat: np.ndarray,
            scale_vec: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray]:
            if body_q is not None and 0 <= body_idx < len(body_q):
                bp = body_q[body_idx, :3]
                bq = body_q[body_idx, 3:7]
                br = quat_xyzw_to_rotmat(bq)
                w_pos = bp + br @ local_pos
                w_quat = quat_mul_xyzw(bq, local_quat)
                w_rot = quat_xyzw_to_rotmat(w_quat) * scale_vec[None, :]
            else:
                w_pos = local_pos
                w_rot = quat_xyzw_to_rotmat(local_quat) * scale_vec[None, :]
            return w_pos, w_rot

        def _sync_dynamic_transforms(self) -> None:
            if not self._instances:
                return
            backend, provider = self.backend, self._scene_data_provider
            poses = SceneDataFormat.Transform()
            rest = getattr(self, "_rest_pose_buffer", None)
            if rest is not None:
                # Unpublished bodies are skipped by the conversion, so their slots keep the rest pose. That needs
                # our own output array: a passthrough binding is provider-owned and zero-filled for unmapped slots.
                poses.transforms = rest
            if provider.get_transforms(
                poses, mapping=self._transform_mapping, count=backend.model.body_count, allow_passthrough=rest is None
            ):
                backend.state_0.body_q = poses.transforms

            ts = int(provider.backend.transforms_timestamp)
            if ts == self._last_transforms_ts:
                return
            self._last_transforms_ts = ts

            n = len(self._instances)
            # GPU-accelerated transform composition for large multi-env scenes (avoids CPU NumPy einsum/quat work).
            if n >= 32 and backend.state_0 is not None and backend.model.body_count > 0:
                try:
                    import torch

                    bq_wp = backend.state_0.body_q
                    bq_t = wp.to_torch(bq_wp) if not isinstance(bq_wp, torch.Tensor) else bq_wp
                    if bq_t.is_cuda:
                        dev = bq_t.device
                        if self._gpu_xform_cache.get("device") != dev:
                            bidx_t = torch.from_numpy(self._shape_body_idx).to(dev, dtype=torch.long)
                            valid_t = (bidx_t >= 0) & (bidx_t < int(bq_t.shape[0]))
                            safe_idx_t = torch.where(valid_t, bidx_t, torch.zeros_like(bidx_t))
                            lp_t = torch.from_numpy(self._shape_local_pos).to(dev, dtype=torch.float32)
                            lq_t = torch.from_numpy(self._shape_local_quat).to(dev, dtype=torch.float32)
                            sc_t = torch.from_numpy(self._shape_scale_mat).to(dev, dtype=torch.float32)
                            self._gpu_xform_cache = {
                                "device": dev,
                                "valid": valid_t,
                                "safe_idx": safe_idx_t,
                                "lp": lp_t,
                                "lq": lq_t,
                                "sc": sc_t,
                            }
                        c = self._gpu_xform_cache
                        valid_t = c["valid"]
                        b_sel = bq_t[c["safe_idx"]].float()
                        bp = b_sel[:, :3]
                        bq = b_sel[:, 3:7]
                        # Normalize body quaternion
                        bn = torch.linalg.norm(bq, dim=-1, keepdim=True).clamp(min=1e-8)
                        bq = bq / bn
                        bx, by, bz, bw = bq[:, 0], bq[:, 1], bq[:, 2], bq[:, 3]
                        # Body rotation applied to local_pos: v + 2*cross(q.xyz, cross(q.xyz, v) + q.w*v)
                        lp = c["lp"]
                        qv = bq[:, :3]
                        t_vec = 2.0 * torch.cross(qv, lp, dim=-1)
                        w_pos_dyn = bp + lp + bw.unsqueeze(-1) * t_vec + torch.cross(qv, t_vec, dim=-1)
                        w_pos = torch.where(valid_t.unsqueeze(-1), w_pos_dyn, lp)
                        # Hamilton product bq * lq
                        lq = c["lq"]
                        lx, ly, lz, lw = lq[:, 0], lq[:, 1], lq[:, 2], lq[:, 3]
                        wq_dyn = torch.stack(
                            [
                                bw * lx + bx * lw + by * lz - bz * ly,
                                bw * ly - bx * lz + by * lw + bz * lx,
                                bw * lz + bx * ly - by * lx + bz * lw,
                                bw * lw - bx * lx - by * ly - bz * lz,
                            ],
                            dim=-1,
                        )
                        wq = torch.where(valid_t.unsqueeze(-1), wq_dyn, lq)
                        wn = torch.linalg.norm(wq, dim=-1, keepdim=True).clamp(min=1e-8)
                        wq = wq / wn
                        x, y, z, w = wq[:, 0], wq[:, 1], wq[:, 2], wq[:, 3]
                        xx, yy, zz = x * x, y * y, z * z
                        xy, xz, yz = x * y, x * z, y * z
                        wx, wy, wz = w * x, w * y, w * z
                        rot = torch.stack(
                            [
                                torch.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], dim=-1),
                                torch.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], dim=-1),
                                torch.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], dim=-1),
                            ],
                            dim=-2,
                        )
                        rot = rot * c["sc"].unsqueeze(1)
                        mats_t = torch.cat([rot, w_pos.unsqueeze(-1)], dim=-1)  # (N, 3, 4)
                        flat = np.ascontiguousarray(mats_t.reshape(-1).detach().cpu().numpy(), dtype=np.float32)
                        ok = self._lib.rpt_update_transforms(
                            self._engine, flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n
                        )
                        if ok != 1:
                            raise RuntimeError("rpt_update_transforms() failed")
                        return
                except Exception:
                    pass

            body_q = backend.state_0.body_q.numpy() if (backend.state_0 is not None and backend.model.body_count > 0) else None
            mats = np.empty((n, 3, 4), dtype=np.float32)

            if body_q is not None and len(body_q) > 0:
                bidx = self._shape_body_idx
                valid = (bidx >= 0) & (bidx < len(body_q))
                if np.any(valid):
                    vb = bidx[valid]
                    bp = body_q[vb, :3]
                    bq = body_q[vb, 3:7]
                    br = quat_xyzw_to_rotmat(bq)
                    lp = self._shape_local_pos[valid]
                    lq = self._shape_local_quat[valid]
                    w_pos = bp + np.einsum("nij,nj->ni", br, lp)
                    w_quat = quat_mul_xyzw(bq, lq)
                    w_rot = quat_xyzw_to_rotmat(w_quat) * self._shape_scale_mat[valid, None, :]
                    mats[valid, :, :3] = w_rot
                    mats[valid, :, 3] = w_pos
                if np.any(~valid):
                    inv = ~valid
                    w_rot = quat_xyzw_to_rotmat(self._shape_local_quat[inv]) * self._shape_scale_mat[inv, None, :]
                    mats[inv, :, :3] = w_rot
                    mats[inv, :, 3] = self._shape_local_pos[inv]
            else:
                w_rot = quat_xyzw_to_rotmat(self._shape_local_quat) * self._shape_scale_mat[:, None, :]
                mats[:, :, :3] = w_rot
                mats[:, :, 3] = self._shape_local_pos

            flat = np.ascontiguousarray(mats, dtype=np.float32).ravel()
            ok = self._lib.rpt_update_transforms(
                self._engine, flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n
            )
            if ok != 1:
                raise RuntimeError("rpt_update_transforms() failed")

        def _get_mapped_aov(self, width: int, height: int, aov_name: str) -> MappedAovHandle:
            gen_fn = getattr(self._lib, "rpt_aov_generation", None)
            aov_gen = int(gen_fn(self._engine)) if callable(gen_fn) else 0
            if aov_gen > 0:
                key: tuple[Any, ...] = ("gen", aov_name, aov_gen)
                aov_idx = 1
            else:
                scale_key = int(round(float(self.cfg.render_scale) * 10000.0))
                key = (width, height, aov_name, scale_key)
                aov_idx = 2
            existing = self._mapped_aovs.get(key)
            if existing is not None and not existing._closed:
                return existing

            # Close stale handles for the same AOV name whenever C++ renderTargetGen_ advances.
            stale_keys = [k for k in self._mapped_aovs if (len(k) > aov_idx and k[aov_idx] == aov_name and k != key)]
            if stale_keys:
                try:
                    import torch

                    if torch.cuda.is_available() and torch.cuda.is_initialized():
                        torch.cuda.synchronize()
                except Exception:
                    pass
                for old_key in stale_keys:
                    self._mapped_aovs.pop(old_key).close()

            fd = ctypes.c_int(-1)
            alloc_sz = ctypes.c_uint64(0)
            data_sz = ctypes.c_uint64(0)
            w = ctypes.c_uint32(0)
            h = ctypes.c_uint32(0)
            ok = self._lib.rpt_export_aov_fd(
                self._engine,
                aov_name.encode("utf-8"),
                ctypes.byref(fd),
                ctypes.byref(alloc_sz),
                ctypes.byref(data_sz),
                ctypes.byref(w),
                ctypes.byref(h),
            )
            if ok != 1 or fd.value < 0 or alloc_sz.value == 0 or data_sz.value == 0:
                if fd.value >= 0:
                    try:
                        os.close(fd.value)
                    except OSError:
                        pass
                raise RuntimeError(f"rpt_export_aov_fd({aov_name!r}) failed (ok={ok}, fd={fd.value})")

            handle = import_external_memory_aov_fd(
                self._hip,
                aov_name=aov_name,
                fd=fd.value,
                alloc_bytes=int(alloc_sz.value),
                data_bytes=int(data_sz.value),
                width=int(w.value),
                height=int(h.value),
                generation=aov_gen,
            )
            self._mapped_aovs[key] = handle
            return handle

        @staticmethod
        def _resize_aov_hwc(tensor: Any, target_h: int, target_w: int, mode: str = "nearest") -> Any:
            """Upsample a single-view `(H, W, C)` trace-resolution AOV on GPU to `(target_h, target_w, C)`."""
            if int(tensor.shape[0]) == int(target_h) and int(tensor.shape[1]) == int(target_w):
                return tensor
            import torch
            import torch.nn.functional as F

            orig_dtype = tensor.dtype
            # F.interpolate operates on (N, C, H, W) floating tensors.
            nchw = tensor.permute(2, 0, 1).unsqueeze(0)
            if not nchw.is_floating_point():
                nchw = nchw.float()
            kwargs: dict[str, Any] = {"size": (int(target_h), int(target_w)), "mode": mode}
            if mode == "bilinear":
                kwargs["align_corners"] = False
            up = F.interpolate(nchw, **kwargs).squeeze(0).permute(1, 2, 0)
            return up.to(orig_dtype) if up.dtype != orig_dtype else up

        @staticmethod
        def _linear_to_srgb_u8(lin_rgb: Any) -> Any:
            import torch

            c = lin_rgb.float().clamp_(0.0, 1.0)
            srgb = torch.where(c <= 0.0031308, c * 12.92, 1.055 * torch.pow(c.clamp(min=1e-7), 1.0 / 2.4) - 0.055)
            return (srgb.clamp_(0.0, 1.0) * 255.0 + 0.5).to(torch.uint8)

        @staticmethod
        def _get_cos_theta_grid(
            render_data: _RadeonRenderData,
            intrinsic_3x3: np.ndarray,
            device: Any,
        ) -> Any:
            import torch

            fx = float(intrinsic_3x3[0, 0]) if abs(float(intrinsic_3x3[0, 0])) > 1e-5 else float(render_data.width)
            fy = float(intrinsic_3x3[1, 1]) if abs(float(intrinsic_3x3[1, 1])) > 1e-5 else float(render_data.height)
            cx = float(intrinsic_3x3[0, 2]) if float(intrinsic_3x3[0, 2]) > 0.0 else 0.5 * float(render_data.width)
            cy = float(intrinsic_3x3[1, 2]) if float(intrinsic_3x3[1, 2]) > 0.0 else 0.5 * float(render_data.height)
            key = (round(fx, 4), round(fy, 4), round(cx, 4), round(cy, 4))
            cached = render_data.cos_theta_cache.get(key)
            if cached is not None:
                return cached
            ys = torch.arange(render_data.height, device=device, dtype=torch.float32) + 0.5
            xs = torch.arange(render_data.width, device=device, dtype=torch.float32) + 0.5
            dx = (xs[None, :] - cx) / fx
            dy = (ys[:, None] - cy) / fy
            cos_theta = torch.rsqrt(1.0 + dx * dx + dy * dy).unsqueeze(-1)
            render_data.cos_theta_cache[key] = cos_theta
            return cos_theta

        def render(self, render_data: _RadeonRenderData) -> None:
            import torch

            self._ensure_scene_uploaded()
            self._sync_usd_look()  # may upload the scene again, so before the transforms
            self._sync_dynamic_transforms()

            if render_data.positions_np is None or render_data.orientations_np is None or render_data.intrinsics_np is None:
                return

            # Lens model of this camera (several cameras share one engine, so it is set per render call).
            lens = getattr(render_data, "lens_model", None)
            lens_key = tuple(sorted(lens.items())) if lens else ()
            if getattr(self, "_applied_lens_key", None) != lens_key:
                if self.set_camera_distortion(**lens) if lens else self.set_camera_distortion(model=0):
                    self._applied_lens_key = lens_key

            n_views = int(render_data.positions_np.shape[0])
            w, h = render_data.width, render_data.height
            tile = (int(w), int(h), n_views)
            last_tile = getattr(self, "_last_tile", None)
            if last_tile is not None and last_tile != tile:
                _warn_once(
                    "engine-shared-by-sizes",
                    f"cameras of different sizes share one engine ({last_tile[0]}x{last_tile[1]} x{last_tile[2]} and "
                    f"{tile[0]}x{tile[1]} x{tile[2]}), which rebuilds every render target on each camera call. "
                    "Give each size its own engine: RadeonPathTracerRendererCfg(engine_group=...).",
                )
            self._last_tile = tile
            far_clip = render_data.far_clip if render_data.far_clip is not None else float(self.cfg.max_distance)
            outs = render_data.output_data

            need_color = any(k in outs for k in (str(RenderBufferKind.RGBA), str(RenderBufferKind.RGB), str(RenderBufferKind.RGB_HDR)))
            need_normal = any(
                k in outs
                for k in (
                    str(RenderBufferKind.NORMALS),
                    str(RenderBufferKind.DEPTH),
                    str(RenderBufferKind.DISTANCE_TO_IMAGE_PLANE),
                    str(RenderBufferKind.DISTANCE_TO_CAMERA),
                )
            )
            need_albedo = str(RenderBufferKind.ALBEDO) in outs
            sem_kind = getattr(RenderBufferKind, "SEMANTIC_SEGMENTATION", None)
            sem_key = str(sem_kind) if sem_kind is not None else None
            need_ids = (str(RenderBufferKind.INSTANCE_ID_SEGMENTATION_FAST) in outs) or (
                sem_key is not None and sem_key in outs
            )

            use_batched = bool(self.cfg.batch_views and n_views > 1)
            atlas_cols = 1
            atlas_rows = 1

            if use_batched:
                inv_vs, inv_ps, vps = build_camera_matrices_glsl_batch(
                    render_data.positions_np,
                    render_data.orientations_np,
                    render_data.intrinsics_np,
                    w,
                    h,
                    near=render_data.near_clip,
                    far=far_clip,
                )
                c_cols = ctypes.c_uint32(1)
                c_rows = ctypes.c_uint32(1)
                if not getattr(self.cfg, "temporal_history", True):
                    self._lib.rpt_reset_accumulation(self._engine, 1)
                ok = self._lib.rpt_render_batch(
                    self._engine,
                    w,
                    h,
                    n_views,
                    inv_vs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    inv_ps.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    vps.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    max(int(self.cfg.samples_per_frame), 1),
                    max(int(self.cfg.max_bounces), 1),
                    float(self.cfg.exposure),
                    1 if self.cfg.enable_denoise else 0,
                    1,  # z_up
                    0,  # flip_y=0 -> top-down directly matching PyTorch/Isaac Lab
                    ctypes.byref(c_cols),
                    ctypes.byref(c_rows),
                )
                if ok != 1:
                    raise RuntimeError(f"rpt_render_batch() failed for n_views={n_views}")
                atlas_cols = int(c_cols.value)
                atlas_rows = int(c_rows.value)
                aw = atlas_cols * w
                ah = atlas_rows * h

                def _unpack_tiles(atlas_t: Any, mode: str = "nearest") -> Any:
                    if int(atlas_t.shape[0]) != ah or int(atlas_t.shape[1]) != aw:
                        atlas_t = self._resize_aov_hwc(atlas_t, ah, aw, mode=mode)
                    c_dim = atlas_t.shape[-1]
                    return (
                        atlas_t.reshape(atlas_rows, h, atlas_cols, w, c_dim)
                        .permute(0, 2, 1, 3, 4)
                        .reshape(atlas_rows * atlas_cols, h, w, c_dim)[:n_views]
                    )

                if need_color:
                    color_tiles = _unpack_tiles(self._get_mapped_aov(aw, ah, "color").as_torch_tensor(), mode="bilinear")
                    if getattr(self, "_hide_env_from_camera", False):
                        miss_d = _unpack_tiles(self._get_mapped_aov(aw, ah, "normal").as_torch_tensor(), mode="nearest")[
                            :, :, :, 3:4
                        ]
                        color_tiles = torch.where(
                            (~torch.isfinite(miss_d)) | (miss_d > 5.0e4), torch.zeros_like(color_tiles), color_tiles
                        )
                    need_srgb = str(RenderBufferKind.RGBA) in outs or str(RenderBufferKind.RGB) in outs
                    srgb_u8 = self._linear_to_srgb_u8(color_tiles[:, :, :, :3]) if need_srgb else None
                    if str(RenderBufferKind.RGBA) in outs:
                        dst_rgba = outs[str(RenderBufferKind.RGBA)].torch
                        dst_rgba[:, :, :, :3].copy_(srgb_u8)
                        dst_rgba[:, :, :, 3].fill_(255)
                    if str(RenderBufferKind.RGB) in outs:
                        outs[str(RenderBufferKind.RGB)].torch.copy_(srgb_u8)
                    if str(RenderBufferKind.RGB_HDR) in outs:
                        outs[str(RenderBufferKind.RGB_HDR)].torch.copy_(color_tiles[:, :, :, :3].float())

                if need_normal:
                    nd_tiles = _unpack_tiles(self._get_mapped_aov(aw, ah, "normal").as_torch_tensor(), mode="nearest")
                    if str(RenderBufferKind.NORMALS) in outs:
                        outs[str(RenderBufferKind.NORMALS)].torch.copy_(nd_tiles[:, :, :, :3])

                    ray_d = nd_tiles[:, :, :, 3:4]
                    is_miss = (~torch.isfinite(ray_d)) | (ray_d > 5.0e4) | (ray_d > far_clip) | (ray_d <= 0.0)
                    bg_val = far_clip if self.cfg.depth_clipping_behavior == "max" else 0.0
                    clean_ray_d = torch.where(is_miss, torch.full_like(ray_d, bg_val), ray_d)

                    if str(RenderBufferKind.DISTANCE_TO_CAMERA) in outs:
                        outs[str(RenderBufferKind.DISTANCE_TO_CAMERA)].torch.copy_(clean_ray_d)

                    if str(RenderBufferKind.DEPTH) in outs or str(RenderBufferKind.DISTANCE_TO_IMAGE_PLANE) in outs:
                        # Fast path when all views share identical intrinsics (standard Isaac Lab camera).
                        intr0 = render_data.intrinsics_np[0]
                        if np.allclose(render_data.intrinsics_np, intr0, atol=1e-4):
                            cos_batch = self._get_cos_theta_grid(render_data, intr0, ray_d.device).unsqueeze(0)
                        else:
                            cos_batch = torch.stack(
                                [
                                    self._get_cos_theta_grid(render_data, render_data.intrinsics_np[vi], ray_d.device)
                                    for vi in range(n_views)
                                ],
                                dim=0,
                            )
                        plane_d = torch.where(is_miss, torch.full_like(ray_d, bg_val), ray_d * cos_batch)
                        if str(RenderBufferKind.DEPTH) in outs:
                            outs[str(RenderBufferKind.DEPTH)].torch.copy_(plane_d)
                        if str(RenderBufferKind.DISTANCE_TO_IMAGE_PLANE) in outs:
                            outs[str(RenderBufferKind.DISTANCE_TO_IMAGE_PLANE)].torch.copy_(plane_d)

                if need_albedo:
                    alb_tiles = _unpack_tiles(self._get_mapped_aov(aw, ah, "albedo").as_torch_tensor(), mode="bilinear")
                    dst_alb = outs[str(RenderBufferKind.ALBEDO)].torch
                    dst_alb[:, :, :, :3].copy_(self._linear_to_srgb_u8(alb_tiles[:, :, :, :3]))
                    dst_alb[:, :, :, 3].fill_(255)

                if need_ids:
                    ids_tiles = _unpack_tiles(self._get_mapped_aov(aw, ah, "ids").as_torch_tensor(), mode="nearest")
                    prim_ids = ids_tiles[:, :, :, 0:1]
                    if str(RenderBufferKind.INSTANCE_ID_SEGMENTATION_FAST) in outs:
                        outs[str(RenderBufferKind.INSTANCE_ID_SEGMENTATION_FAST)].torch.copy_(prim_ids)
                    if sem_key is not None and sem_key in outs:
                        if self._semantic_class_lut_gpu is not None:
                            lut = self._semantic_class_lut_gpu
                            in_range = (prim_ids >= 0) & (prim_ids < int(lut.shape[0]))
                            safe_idx = torch.where(in_range, prim_ids.long(), torch.zeros_like(prim_ids, dtype=torch.long))
                            sem_t = torch.where(in_range, lut[safe_idx], torch.zeros_like(prim_ids))
                        else:
                            sem_t = torch.where(prim_ids >= 0, prim_ids + 1, torch.zeros_like(prim_ids))
                        outs[sem_key].torch.copy_(sem_t)
            else:
                for vi in range(n_views):
                    if n_views > 1:
                        self._lib.rpt_reset_accumulation(self._engine, 1)

                    inv_v, inv_p, vp = build_camera_matrices_glsl(
                        render_data.positions_np[vi],
                        render_data.orientations_np[vi],
                        render_data.intrinsics_np[vi],
                        w,
                        h,
                        near=render_data.near_clip,
                        far=far_clip,
                    )
                    ok = self._lib.rpt_render_frame(
                        self._engine,
                        w,
                        h,
                        inv_v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        inv_p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        vp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        max(int(self.cfg.samples_per_frame), 1),
                        max(int(self.cfg.max_bounces), 1),
                        float(self.cfg.exposure),
                        1 if self.cfg.enable_denoise else 0,
                        1,  # z_up
                        0,  # flip_y=0 -> top-down directly matching PyTorch/Isaac Lab!
                    )
                    if ok != 1:
                        raise RuntimeError(f"rpt_render_frame() failed for view {vi}")

                    # Zero-copy GPU-to-GPU AOV copy directly into Isaac Lab's CameraData.output buffers.
                    if need_color:
                        color_t = self._resize_aov_hwc(
                            self._get_mapped_aov(w, h, "color").as_torch_tensor(), h, w, mode="bilinear"
                        )  # (H, W, 4) fp16
                        if getattr(self, "_hide_env_from_camera", False):
                            miss_d = self._resize_aov_hwc(
                                self._get_mapped_aov(w, h, "normal").as_torch_tensor(), h, w, mode="nearest"
                            )[:, :, 3:4]
                            color_t = torch.where(
                                (~torch.isfinite(miss_d)) | (miss_d > 5.0e4), torch.zeros_like(color_t), color_t
                            )
                        need_srgb = str(RenderBufferKind.RGBA) in outs or str(RenderBufferKind.RGB) in outs
                        srgb_u8 = self._linear_to_srgb_u8(color_t[:, :, :3]) if need_srgb else None
                        if str(RenderBufferKind.RGBA) in outs:
                            dst_rgba = outs[str(RenderBufferKind.RGBA)].torch
                            dst_rgba[vi, :, :, :3].copy_(srgb_u8)
                            dst_rgba[vi, :, :, 3].fill_(255)
                        if str(RenderBufferKind.RGB) in outs:
                            outs[str(RenderBufferKind.RGB)].torch[vi].copy_(srgb_u8)
                        if str(RenderBufferKind.RGB_HDR) in outs:
                            outs[str(RenderBufferKind.RGB_HDR)].torch[vi].copy_(color_t[:, :, :3].float())

                    if need_normal:
                        nd_t = self._resize_aov_hwc(
                            self._get_mapped_aov(w, h, "normal").as_torch_tensor(), h, w, mode="nearest"
                        )  # (H, W, 4) fp32 (nx,ny,nz,ray_dist)
                        if str(RenderBufferKind.NORMALS) in outs:
                            outs[str(RenderBufferKind.NORMALS)].torch[vi].copy_(nd_t[:, :, :3])

                        ray_d = nd_t[:, :, 3:4]
                        is_miss = (~torch.isfinite(ray_d)) | (ray_d > 5.0e4) | (ray_d > far_clip) | (ray_d <= 0.0)
                        bg_val = far_clip if self.cfg.depth_clipping_behavior == "max" else 0.0
                        clean_ray_d = torch.where(is_miss, torch.full_like(ray_d, bg_val), ray_d)

                        if str(RenderBufferKind.DISTANCE_TO_CAMERA) in outs:
                            outs[str(RenderBufferKind.DISTANCE_TO_CAMERA)].torch[vi].copy_(clean_ray_d)

                        if str(RenderBufferKind.DEPTH) in outs or str(RenderBufferKind.DISTANCE_TO_IMAGE_PLANE) in outs:
                            cos_grid = self._get_cos_theta_grid(render_data, render_data.intrinsics_np[vi], ray_d.device)
                            plane_d = torch.where(is_miss, torch.full_like(ray_d, bg_val), ray_d * cos_grid)
                            if str(RenderBufferKind.DEPTH) in outs:
                                outs[str(RenderBufferKind.DEPTH)].torch[vi].copy_(plane_d)
                            if str(RenderBufferKind.DISTANCE_TO_IMAGE_PLANE) in outs:
                                outs[str(RenderBufferKind.DISTANCE_TO_IMAGE_PLANE)].torch[vi].copy_(plane_d)

                    if need_albedo:
                        alb_t = self._resize_aov_hwc(
                            self._get_mapped_aov(w, h, "albedo").as_torch_tensor(), h, w, mode="bilinear"
                        )  # (H, W, 4) fp32
                        dst_alb = outs[str(RenderBufferKind.ALBEDO)].torch
                        dst_alb[vi, :, :, :3].copy_(self._linear_to_srgb_u8(alb_t[:, :, :3]))
                        dst_alb[vi, :, :, 3].fill_(255)

                    if need_ids:
                        ids_t = self._resize_aov_hwc(
                            self._get_mapped_aov(w, h, "ids").as_torch_tensor(), h, w, mode="nearest"
                        )  # (H, W, 2) int32 (primId, instId)
                        prim_ids = ids_t[:, :, 0:1]
                        if str(RenderBufferKind.INSTANCE_ID_SEGMENTATION_FAST) in outs:
                            outs[str(RenderBufferKind.INSTANCE_ID_SEGMENTATION_FAST)].torch[vi].copy_(prim_ids)
                        if sem_key is not None and sem_key in outs:
                            if self._semantic_class_lut_gpu is not None:
                                lut = self._semantic_class_lut_gpu
                                in_range = (prim_ids >= 0) & (prim_ids < int(lut.shape[0]))
                                safe_idx = torch.where(in_range, prim_ids.long(), torch.zeros_like(prim_ids, dtype=torch.long))
                                sem_t = torch.where(in_range, lut[safe_idx], torch.zeros_like(prim_ids))
                            else:
                                sem_t = torch.where(prim_ids >= 0, prim_ids + 1, torch.zeros_like(prim_ids))
                            outs[sem_key].torch[vi].copy_(sem_t)

            torch.cuda.synchronize()
            last_ms = ctypes.c_double(0.0)
            blas = ctypes.c_uint64(0)
            tlas = ctypes.c_uint64(0)
            refits = ctypes.c_uint64(0)
            tris = ctypes.c_uint32(0)
            uncomp_b = ctypes.c_uint64(0)
            comp_b = ctypes.c_uint64(0)
            rscale = ctypes.c_float(1.0)
            is_igpu = ctypes.c_int(0)
            if hasattr(self._lib, "rpt_get_stats_v2") and self._lib.rpt_get_stats_v2(
                self._engine,
                ctypes.byref(last_ms),
                ctypes.byref(blas),
                ctypes.byref(tlas),
                ctypes.byref(refits),
                ctypes.byref(uncomp_b),
                ctypes.byref(comp_b),
                ctypes.byref(tris),
                ctypes.byref(rscale),
                ctypes.byref(is_igpu),
            ):
                self._last_render_stats = {
                    "last_render_ms": float(last_ms.value),
                    "blas_builds": int(blas.value),
                    "tlas_updates": int(tlas.value),
                    "blas_refits": int(refits.value),
                    "triangle_count": int(tris.value),
                    "blas_uncompacted_bytes": int(uncomp_b.value),
                    "blas_compacted_bytes": int(comp_b.value),
                    "render_scale": float(rscale.value),
                    "is_integrated_gpu": bool(is_igpu.value),
                    "num_views": n_views,
                    "batched": use_batched,
                    "atlas_cols": atlas_cols,
                    "atlas_rows": atlas_rows,
                }
            elif self._lib.rpt_get_stats(
                self._engine, ctypes.byref(last_ms), ctypes.byref(blas), ctypes.byref(tlas), ctypes.byref(tris)
            ):
                self._last_render_stats = {
                    "last_render_ms": float(last_ms.value),
                    "blas_builds": int(blas.value),
                    "tlas_updates": int(tlas.value),
                    "triangle_count": int(tris.value),
                    "num_views": n_views,
                    "batched": use_batched,
                    "atlas_cols": atlas_cols,
                    "atlas_rows": atlas_rows,
                }

        def read_output(self, render_data: _RadeonRenderData, camera_data: Any) -> None:
            pass

        def reset(self, render_data: _RadeonRenderData, env_ids: Sequence[int] | None = None) -> None:
            if self._lib is not None and self._engine:
                self._lib.rpt_reset_accumulation(self._engine, 1)

        def cleanup(self, render_data: _RadeonRenderData | None) -> None:
            if render_data is not None:
                render_data.output_data.clear()
                render_data.cos_theta_cache.clear()

        def close(self) -> None:
            while self._mapped_aovs:
                _, h = self._mapped_aovs.popitem()
                h.close()
            if self._lib is not None and self._engine:
                self._lib.rpt_destroy(self._engine)
                self._engine = 0
            self.backend = None
            self._scene_data_provider = None
            self._transform_mapping = None
            self._scene_uploaded = False


__all__ = [
    "RptLightDesc",
    "RptMaterialDesc",
    "RptMeshDesc",
    "build_camera_matrices_glsl",
    "build_camera_matrices_glsl_batch",
    "quat_mul_xyzw",
    "quat_xyzw_to_rotmat",
    "resolve_engine_artifacts",
    *(["RadeonPathTracerRenderer", "RadeonPathTracerRendererCfg"] if _ISAACLAB_AVAILABLE else []),
]
