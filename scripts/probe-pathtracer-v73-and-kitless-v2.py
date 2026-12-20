#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Live AMD Radeon hardware verification for Phase 7 + Phase 8 + Phase 9:
  1. Vulkan BLAS Compaction (`blas_compacted_bytes` vs `blas_uncompacted_bytes`)
  2. 1080p Upscaling Realtime Mode (`render_scale=0.67` Catmull-Rom + RCAS vs native `1.0`)
  3. 2D PBR Texture Sampling (Albedo + Normal + Roughness via C ABI)
  4. Domain Randomization API (`rpt_update_materials` + `rpt_update_lights`, 0 BLAS rebuilds)
  5. Deformable Mesh BLAS Refit (`rpt_update_mesh_vertices`, `blas_refits >= 1`, 0 BLAS rebuilds)
  6. AMD-Native Replicator SDG Annotators (`rgb`, `depth`, `normals`, `instance`, `semantic`, `bbox_2d`, `bbox_3d`)
  7. Multi-Camera (Wrist + Overhead) RGB-D Zero-Copy Vision-RL Manipulation Policy Step (PyTorch ROCm)
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from compat.isaaclab_radeon_renderer import (
    RptLightDesc,
    RptMaterialDesc,
    RptMeshDesc,
    _build_unit_box,
    _build_unit_plane,
    _build_unit_sphere,
    _load_engine_library,
    build_camera_matrices_glsl,
    build_camera_matrices_glsl_batch,
    resolve_engine_artifacts,
)
from compat.radeon_pathtracer_tensor_bridge import (
    MappedAovHandle,
    _HipExtMemBufferDesc,
    _HipExtMemHandleDesc,
    _resolve_hip_library,
)
from compat.radeon_replicator_annotators import (
    BACKEND_ID,
    RadeonPrimAnnotation,
    RadeonReplicatorAnnotatorAdapter,
)


def _make_grid_mesh(nx: int = 32, ny: int = 32, size: float = 1.6, z0: float = 0.45):
    xs = np.linspace(-0.5 * size, 0.5 * size, nx, dtype=np.float32)
    ys = np.linspace(-0.5 * size, 0.5 * size, ny, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    gz = np.full_like(gx, z0)
    pos = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3).astype(np.float32)
    nrm = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (pos.shape[0], 1))
    u = np.linspace(0.0, 1.0, nx, dtype=np.float32)
    v = np.linspace(0.0, 1.0, ny, dtype=np.float32)
    gu, gv = np.meshgrid(u, v)
    uvs = np.stack([gu, gv], axis=-1).reshape(-1, 2).astype(np.float32)
    idx = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            b = a + 1
            c = a + nx
            d = c + 1
            idx.extend([a, b, d, a, d, c])
    return (
        np.ascontiguousarray(pos, dtype=np.float32),
        np.ascontiguousarray(nrm, dtype=np.float32),
        np.ascontiguousarray(uvs, dtype=np.float32),
        np.ascontiguousarray(idx, dtype=np.uint32),
    )


def _make_transform(tx: float, ty: float, tz: float, sx: float = 1.0, sy: float = 1.0, sz: float = 1.0):
    arr = (ctypes.c_float * 12)()
    arr[0], arr[1], arr[2], arr[3] = sx, 0.0, 0.0, tx
    arr[4], arr[5], arr[6], arr[7] = 0.0, sy, 0.0, ty
    arr[8], arr[9], arr[10], arr[11] = 0.0, 0.0, sz, tz
    return arr


def _look_at_quat_world_xyzw(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Compute Isaac Lab world camera quaternion (+X forward, +Z up) looking from eye -> target."""
    fwd = np.asarray(target, dtype=np.float64) - np.asarray(eye, dtype=np.float64)
    fwd /= np.linalg.norm(fwd)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(fwd, up))) > 0.99:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    left = np.cross(up, fwd)
    left /= np.linalg.norm(left)
    true_up = np.cross(fwd, left)
    # Columns of rotation matrix are +X=fwd, +Y=left, +Z=true_up
    R = np.stack([fwd, left, true_up], axis=1)
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return np.array([x, y, z, w], dtype=np.float32)


def _export_aov(lib, engine, hip, name: str) -> MappedAovHandle:
    fd = ctypes.c_int(-1)
    alloc_sz = ctypes.c_uint64(0)
    data_sz = ctypes.c_uint64(0)
    w = ctypes.c_uint32(0)
    h = ctypes.c_uint32(0)
    ok = lib.rpt_export_aov_fd(
        engine, name.encode("utf-8"), ctypes.byref(fd), ctypes.byref(alloc_sz), ctypes.byref(data_sz), ctypes.byref(w), ctypes.byref(h)
    )
    if ok != 1 or fd.value < 0:
        raise RuntimeError(f"rpt_export_aov_fd({name}) failed")
    ext_mem = ctypes.c_void_p(0)
    hdesc = _HipExtMemHandleDesc()
    hdesc.type = 1
    hdesc.handle.fd = fd.value
    hdesc.size = alloc_sz.value
    hdesc.flags = 0
    if hip.hipImportExternalMemory(ctypes.byref(ext_mem), ctypes.byref(hdesc)) != 0:
        os.close(fd.value)
        raise RuntimeError(f"hipImportExternalMemory({name}) failed")
    dev_ptr = ctypes.c_void_p(0)
    bdesc = _HipExtMemBufferDesc()
    bdesc.offset = 0
    bdesc.size = data_sz.value
    bdesc.flags = 0
    if hip.hipExternalMemoryGetMappedBuffer(ctypes.byref(dev_ptr), ext_mem, ctypes.byref(bdesc)) != 0:
        hip.hipDestroyExternalMemory(ext_mem)
        raise RuntimeError(f"hipExternalMemoryGetMappedBuffer({name}) failed")
    return MappedAovHandle(
        name=name,
        width=int(w.value),
        height=int(h.value),
        data_bytes=int(data_sz.value),
        alloc_bytes=int(alloc_sz.value),
        dev_ptr=int(dev_ptr.value),
        ext_mem=int(ext_mem.value),
        _hip=hip,
    )


def _stats_v2(lib, engine) -> dict:
    last_ms = ctypes.c_double(0.0)
    blas = ctypes.c_uint64(0)
    tlas = ctypes.c_uint64(0)
    refits = ctypes.c_uint64(0)
    tris = ctypes.c_uint32(0)
    uncomp = ctypes.c_uint64(0)
    comp = ctypes.c_uint64(0)
    rscale = ctypes.c_float(1.0)
    is_igpu = ctypes.c_int(0)
    ok = lib.rpt_get_stats_v2(
        engine,
        ctypes.byref(last_ms),
        ctypes.byref(blas),
        ctypes.byref(tlas),
        ctypes.byref(refits),
        ctypes.byref(uncomp),
        ctypes.byref(comp),
        ctypes.byref(tris),
        ctypes.byref(rscale),
        ctypes.byref(is_igpu),
    )
    assert ok == 1, "rpt_get_stats_v2 failed"
    return {
        "last_render_ms": round(float(last_ms.value), 3),
        "blas_builds": int(blas.value),
        "tlas_updates": int(tlas.value),
        "blas_refits": int(refits.value),
        "triangle_count": int(tris.value),
        "blas_uncompacted_bytes": int(uncomp.value),
        "blas_compacted_bytes": int(comp.value),
        "render_scale": round(float(rscale.value), 3),
        "is_integrated_gpu": bool(is_igpu.value),
    }


def main() -> int:
    assert torch.cuda.is_available(), "PyTorch ROCm/CUDA device required"
    hip = _resolve_hip_library()
    hip.hipInit(0)
    hip.hipSetDevice(int(torch.cuda.current_device()))

    lib_path, spv, denoise_spv, aa_spv, gi_spv = resolve_engine_artifacts(REPO_ROOT)
    lib = _load_engine_library(lib_path)
    engine = lib.rpt_create(
        str(spv).encode(),
        str(denoise_spv).encode() if denoise_spv.exists() else None,
        str(aa_spv).encode() if aa_spv.exists() else None,
        str(gi_spv).encode() if gi_spv.exists() else None,
    )
    assert engine, "rpt_create failed"

    handles: list[MappedAovHandle] = []
    try:
        device_name = lib.rpt_device_name(engine).decode("utf-8", errors="replace")

        # ── Build procedural 2D PBR textures: Albedo checker, Normal ripple, Roughness gradient, + HDRI sky ──
        tw, th = 128, 128
        yy, xx = np.mgrid[0:th, 0:tw]
        checker = (((xx // 16) + (yy // 16)) % 2).astype(np.float32)
        albedo_tex = np.zeros((th, tw, 4), dtype=np.float32)
        albedo_tex[..., 0] = 0.15 + 0.75 * checker
        albedo_tex[..., 1] = 0.25 + 0.55 * (1.0 - checker)
        albedo_tex[..., 2] = 0.20 + 0.40 * checker
        albedo_tex[..., 3] = 1.0

        normal_tex = np.zeros((th, tw, 4), dtype=np.float32)
        normal_tex[..., 0] = 0.5 + 0.25 * np.sin(xx * 0.25)
        normal_tex[..., 1] = 0.5 + 0.25 * np.cos(yy * 0.25)
        normal_tex[..., 2] = 0.92
        normal_tex[..., 3] = 1.0

        rough_tex = np.zeros((th, tw, 4), dtype=np.float32)
        grad = (xx / float(tw - 1)).astype(np.float32)
        rough_tex[..., 0] = 0.10 + 0.80 * grad
        rough_tex[..., 1] = rough_tex[..., 0]
        rough_tex[..., 2] = rough_tex[..., 0]
        rough_tex[..., 3] = 1.0

        # Simple directional equirectangular HDRI (bright warm patch at azimuth 0)
        hw, hh = 128, 64
        hy, hx = np.mgrid[0:hh, 0:hw]
        az = (hx / float(hw)) * 2.0 * math.pi
        el = (0.5 - hy / float(hh)) * math.pi
        hdri = np.zeros((hh, hw, 4), dtype=np.float32)
        spot = np.exp(-((az - 1.0) ** 2) * 4.0) * np.clip(np.cos(el), 0.0, 1.0)
        hdri[..., 0] = 0.35 + 2.5 * spot
        hdri[..., 1] = 0.42 + 1.8 * spot
        hdri[..., 2] = 0.58 + 0.9 * spot
        hdri[..., 3] = 1.0

        tex_list = [
            np.ascontiguousarray(albedo_tex),
            np.ascontiguousarray(normal_tex),
            np.ascontiguousarray(rough_tex),
            np.ascontiguousarray(hdri),
        ]
        w_arr = (ctypes.c_uint32 * 4)(tw, tw, tw, hw)
        h_arr = (ctypes.c_uint32 * 4)(th, th, th, hh)
        s_arr = (ctypes.c_uint32 * 4)(1, 0, 0, 0)
        p_arr = (ctypes.POINTER(ctypes.c_float) * 4)(*[t.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for t in tex_list])
        assert lib.rpt_upload_textures(engine, 4, w_arr, h_arr, s_arr, p_arr, 3) == 1

        # ── Build Scene: Floor + High-res sphere (for BLAS compaction) + PBR Textured Box + Deformable Cloth Grid ──
        plane_p, plane_n, plane_uv, plane_i = _build_unit_plane()
        sphere_p, sphere_n, sphere_uv, sphere_i = _build_unit_sphere(slices=64, stacks=48)  # 6,144 tris
        box_p, box_n, box_uv, box_i = _build_unit_box()
        cloth_p, cloth_n, cloth_uv, cloth_i = _make_grid_mesh(nx=36, ny=36, size=1.4, z0=0.45)  # 2,450 tris

        def _mat(albedo, rough, metal, t0=-1, t1=-1, t2=-1):
            m = RptMaterialDesc()
            m.albedo[0], m.albedo[1], m.albedo[2] = albedo
            m.roughness = rough
            m.metallic = metal
            m.ior = 1.5
            m.tex_ids[0], m.tex_ids[1], m.tex_ids[2], m.tex_ids[3] = t0, t1, t2, -1
            m.opacity_tex_id = m.emissive_tex_id = m.ao_tex_id = -1
            m.opacity_const = 1.0
            m.opacity_threshold = 0.5
            m.bump_factor = 1.0
            m.ao_strength = 1.0
            return m

        mats = [
            _mat((0.40, 0.42, 0.45), 0.70, 0.0),               # 0: floor
            _mat((0.90, 0.12, 0.10), 0.25, 0.15),              # 1: red sphere (DR target)
            _mat((1.0, 1.0, 1.0), 0.50, 0.10, 0, 1, 2),        # 2: 2D PBR textured cube
            _mat((0.20, 0.65, 0.90), 0.45, 0.05),              # 3: deformable cloth
        ]

        def _mesh(gkey, p, n, uv, idx, mat_id, prim_id, xform):
            md = RptMeshDesc()
            md.geometry_key = gkey
            md.positions = p.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            md.normals = n.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            md.uvs = uv.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            md.num_verts = int(p.shape[0])
            md.indices = idx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
            md.num_indices = int(idx.size)
            md.material_id = mat_id
            md.material_bound = 1
            md.prim_id = prim_id
            md.instance_id = prim_id
            md.transform = xform
            return md

        meshes = [
            _mesh(101, plane_p, plane_n, plane_uv, plane_i, 0, 0, _make_transform(0.0, 0.0, 0.0, 20.0, 20.0, 1.0)),
            _mesh(102, sphere_p, sphere_n, sphere_uv, sphere_i, 1, 1, _make_transform(-0.9, 0.0, 0.45, 0.42, 0.42, 0.42)),
            _mesh(103, box_p, box_n, box_uv, box_i, 2, 2, _make_transform(0.9, 0.0, 0.42, 0.40, 0.40, 0.40)),
            _mesh(0, cloth_p, cloth_n, cloth_uv, cloth_i, 3, 3, _make_transform(0.0, 0.0, 0.0, 1.0, 1.0, 1.0)),
        ]

        key_light = RptLightDesc()
        key_light.pos_dir[0], key_light.pos_dir[1], key_light.pos_dir[2] = 0.45, -0.55, 0.70
        key_light.type = 0.0
        key_light.color[0], key_light.color[1], key_light.color[2] = 1.0, 0.96, 0.90
        key_light.intensity = 3.5
        key_light.size_params[0], key_light.size_params[3] = 0.04, 1.0

        lights = [key_light]
        dome = (ctypes.c_float * 3)(0.75, 0.85, 0.98)
        assert lib.rpt_upload_scene(
            engine,
            len(meshes),
            (RptMeshDesc * len(meshes))(*meshes),
            len(mats),
            (RptMaterialDesc * len(mats))(*mats),
            len(lights),
            (RptLightDesc * len(lights))(*lights),
            dome,
        ) == 1

        st_init = _stats_v2(lib, engine)
        # ── Check 1: BLAS Compaction ──
        assert st_init["blas_builds"] == 4
        assert st_init["blas_uncompacted_bytes"] > 0
        assert st_init["blas_compacted_bytes"] > 0
        assert st_init["blas_compacted_bytes"] <= st_init["blas_uncompacted_bytes"]
        compaction_saved_pct = round(
            100.0 * (1.0 - st_init["blas_compacted_bytes"] / max(1, st_init["blas_uncompacted_bytes"])), 2
        )

        # ── Check 2: 1080p Native vs Upscaled (`render_scale=0.67`) 60 FPS Realtime Mode ──
        eye = np.array([0.0, -3.2, 1.65], dtype=np.float32)
        target = np.array([0.0, 0.0, 0.42], dtype=np.float32)
        q_cam = _look_at_quat_world_xyzw(eye, target)
        intr_1080 = np.array([[1400.0, 0.0, 960.0], [0.0, 1400.0, 540.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        inv_v, inv_p, vp = build_camera_matrices_glsl(eye, q_cam, intr_1080, 1920, 1080)

        def _bench_1080p(scale: float, n_iters: int = 8) -> tuple[float, float, dict]:
            assert lib.rpt_set_render_scale(engine, ctypes.c_float(scale)) == 1
            lib.rpt_reset_accumulation(engine, 1)
            times = []
            for _ in range(n_iters):
                assert lib.rpt_render_frame(
                    engine, 1920, 1080,
                    inv_v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    inv_p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    vp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    1, 3, 1.0, 1, 1, 0,
                ) == 1
                st = _stats_v2(lib, engine)
                times.append(st["last_render_ms"])
            med_ms = float(np.median(times[2:]))
            return med_ms, round(1000.0 / max(med_ms, 1e-3), 1), st

        native_ms, native_fps, _ = _bench_1080p(1.0)
        upscaled_ms, upscaled_fps, st_up = _bench_1080p(0.67)
        assert st_up["render_scale"] == 0.67
        h_col_1080 = _export_aov(lib, engine, hip, "color")
        t_col_1080 = h_col_1080.as_torch_tensor()
        assert tuple(t_col_1080.shape) == (1080, 1920, 4)
        assert torch.isfinite(t_col_1080).all()
        assert float(t_col_1080[..., :3].float().mean()) > 0.05
        torch.cuda.synchronize()
        h_col_1080.close()
        del t_col_1080
        assert upscaled_ms < native_ms, f"Expected upscaled ({upscaled_ms}ms) < native ({native_ms}ms)"

        # Reset render_scale=1.0 for AOV-exact checks (Replicator SDG, DR, Refit, Multi-Cam RL)
        assert lib.rpt_set_render_scale(engine, ctypes.c_float(1.0)) == 1
        w, h = 512, 384
        intr_sdg = np.array([[420.0, 0.0, w * 0.5], [0.0, 420.0, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float32)
        inv_v_s, inv_p_s, vp_s = build_camera_matrices_glsl(eye, q_cam, intr_sdg, w, h)

        def _render_sdg(spp: int = 4):
            lib.rpt_reset_accumulation(engine, 1)
            assert lib.rpt_render_frame(
                engine, w, h,
                inv_v_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                inv_p_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                vp_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                spp, 4, 1.0, 1, 1, 0,
            ) == 1

        _render_sdg()
        h_col = _export_aov(lib, engine, hip, "color")
        h_nrm = _export_aov(lib, engine, hip, "normal")
        h_ids = _export_aov(lib, engine, hip, "ids")
        handles.extend([h_col, h_nrm, h_ids])

        col_before = h_col.as_torch_tensor().float().clone().cpu().numpy()
        nrm_before = h_nrm.as_torch_tensor().float().clone().cpu().numpy()
        ids_before = h_ids.as_torch_tensor().clone().cpu().numpy()

        # ── Check 3: 2D PBR Texture Variance on prim 2 (textured box) ──
        box_mask = ids_before[..., 0] == 2
        assert int(box_mask.sum()) > 500, f"Textured box barely visible: {box_mask.sum()} px"
        box_rgb_std = float(col_before[box_mask, :3].std())
        assert box_rgb_std > 0.05, f"2D PBR texture produced flat box shading (std={box_rgb_std})"

        # ── Check 6 (now while base scene is rendered): Replicator SDG Annotators ──
        adapter = RadeonReplicatorAnnotatorAdapter(
            [
                RadeonPrimAnnotation(0, "/World/Floor", "floor", 1, (-20, -20, -0.01), (20, 20, 0.01), np.eye(4, dtype=np.float32)),
                RadeonPrimAnnotation(1, "/World/RedSphere", "target_object", 2, (-0.42, -0.42, -0.42), (0.42, 0.42, 0.42), np.eye(4, dtype=np.float32)),
                RadeonPrimAnnotation(2, "/World/TexturedBox", "pbr_crate", 3, (-0.40, -0.40, -0.40), (0.40, 0.40, 0.40), np.eye(4, dtype=np.float32)),
                RadeonPrimAnnotation(3, "/World/DeformableCloth", "cloth", 4, (-0.7, -0.7, 0.40), (0.7, 0.7, 0.50), np.eye(4, dtype=np.float32)),
            ]
        )
        sdg = adapter.get_annotators(
            color_aov=h_col.as_torch_tensor(),
            normal_depth_aov=h_nrm.as_torch_tensor(),
            ids_aov=h_ids.as_torch_tensor(),
            intrinsic_3x3=intr_sdg,
        )
        assert len(sdg) == 8
        assert sdg["rgb"]["data"].shape == (h, w, 4) and sdg["rgb"]["data"].dtype == np.uint8
        assert sdg["rgb"]["info"]["backend"] == BACKEND_ID
        assert sdg["distance_to_image_plane"]["data"].shape == (h, w)
        assert float(sdg["distance_to_image_plane"]["data"][box_mask].mean()) > 1.5
        assert len(sdg["bounding_box_2d_tight"]["data"]) >= 4
        assert len(sdg["bounding_box_3d"]["data"]) >= 4
        sem_unique = sorted(int(x) for x in np.unique(sdg["semantic_segmentation"]["data"]))
        assert {1, 2, 3, 4}.issubset(set(sem_unique)), f"Missing semantic IDs: {sem_unique}"

        # ── Check 4: Domain Randomization API (Materials + Lights, 0 BLAS rebuilds) ──
        sphere_mask = ids_before[..., 0] == 1
        assert int(sphere_mask.sum()) > 500
        sphere_rgb_before = col_before[sphere_mask, :3].mean(axis=0)

        mats[1].albedo[0], mats[1].albedo[1], mats[1].albedo[2] = 0.05, 0.85, 0.92  # Red -> Cyan
        assert lib.rpt_update_materials(engine, len(mats), (RptMaterialDesc * len(mats))(*mats)) == 1
        key_light.color[0], key_light.color[1], key_light.color[2] = 0.85, 0.95, 1.0
        key_light.intensity = 4.2
        dome_dr = (ctypes.c_float * 3)(0.45, 0.72, 0.98)
        assert lib.rpt_update_lights(engine, 1, (RptLightDesc * 1)(key_light), dome_dr, ctypes.c_float(1.57)) == 1
        _render_sdg()
        col_after_dr = h_col.as_torch_tensor().float().clone().cpu().numpy()
        sphere_rgb_after = col_after_dr[sphere_mask, :3].mean(axis=0)
        dr_delta = float(np.linalg.norm(sphere_rgb_after - sphere_rgb_before))
        st_dr = _stats_v2(lib, engine)
        assert st_dr["blas_builds"] == st_init["blas_builds"], "DR unexpectedly rebuilt BLAS!"
        assert dr_delta > 0.10, f"Domain Randomization color shift too small: {dr_delta}"

        # ── Check 5: Deformable Mesh BLAS Refit (0 full rebuilds, blas_refits >= 1) ──
        cloth_mask_before = ids_before[..., 0] == 3
        cloth_depth_before = float(nrm_before[cloth_mask_before, 3].mean())
        cloth_p_def = cloth_p.copy()
        r2 = cloth_p_def[:, 0] ** 2 + cloth_p_def[:, 1] ** 2
        cloth_p_def[:, 2] = 0.45 + 0.55 * np.exp(-r2 * 4.0)  # Raise central tent peak +0.55m
        t_refit0 = time.perf_counter()
        assert lib.rpt_update_mesh_vertices(
            engine,
            3,
            cloth_p_def.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            None,  # Engine auto-recomputes smooth normals!
            int(cloth_p_def.shape[0]),
        ) == 1
        refit_ms = (time.perf_counter() - t_refit0) * 1000.0
        _render_sdg()
        nrm_after_refit = h_nrm.as_torch_tensor().float().clone().cpu().numpy()
        ids_after_refit = h_ids.as_torch_tensor().clone().cpu().numpy()
        cloth_mask_after = ids_after_refit[..., 0] == 3
        cloth_depth_after = float(nrm_after_refit[cloth_mask_after, 3].mean())
        st_refit = _stats_v2(lib, engine)
        assert st_refit["blas_refits"] >= 1, f"Expected blas_refits>=1, got {st_refit}"
        assert st_refit["blas_builds"] == st_init["blas_builds"], "BLAS refit triggered full BLAS rebuild!"
        assert abs(cloth_depth_after - cloth_depth_before) > 0.05, (
            f"Deformable cloth depth did not change: {cloth_depth_before} -> {cloth_depth_after}"
        )

        # Close 512x384 AOV handles cleanly before resizing render targets to multi-cam atlas.
        torch.cuda.synchronize()
        for _h in (h_col, h_nrm, h_ids):
            _h.close()
            if _h in handles:
                handles.remove(_h)

        # ── Check 7: Multi-Camera (Wrist + Overhead) Batched Zero-Copy RGB-D Vision-RL Policy ──
        mw, mh = 256, 256
        eyes_mc = np.array([[0.0, -2.6, 1.9], [0.55, -0.95, 0.95]], dtype=np.float32)  # Overhead + Wrist
        targets_mc = np.array([[0.0, 0.0, 0.45], [0.0, 0.0, 0.55]], dtype=np.float32)
        quats_mc = np.stack([_look_at_quat_world_xyzw(eyes_mc[i], targets_mc[i]) for i in range(2)], axis=0)
        intr_mc = np.broadcast_to(
            np.array([[220.0, 0.0, mw * 0.5], [0.0, 220.0, mh * 0.5], [0.0, 0.0, 1.0]], dtype=np.float32), (2, 3, 3)
        ).copy()
        inv_vs, inv_ps, vps = build_camera_matrices_glsl_batch(eyes_mc, quats_mc, intr_mc, mw, mh)
        c_cols, c_rows = ctypes.c_uint32(1), ctypes.c_uint32(1)
        assert lib.rpt_render_batch(
            engine, mw, mh, 2,
            inv_vs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            inv_ps.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            vps.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            2, 3, 1.0, 1, 1, 0, ctypes.byref(c_cols), ctypes.byref(c_rows),
        ) == 1
        h_mc_col = _export_aov(lib, engine, hip, "color")
        h_mc_nrm = _export_aov(lib, engine, hip, "normal")
        handles.extend([h_mc_col, h_mc_nrm])

        cols, rows = int(c_cols.value), int(c_rows.value)
        c_tiles = (
            h_mc_col.as_torch_tensor().float()
            .reshape(rows, mh, cols, mw, 4).permute(0, 2, 1, 3, 4).reshape(rows * cols, mh, mw, 4)[:2, ..., :3]
        )
        d_tiles = (
            h_mc_nrm.as_torch_tensor().float()
            .reshape(rows, mh, cols, mw, 4).permute(0, 2, 1, 3, 4).reshape(rows * cols, mh, mw, 4)[:2, ..., 3:4]
            .clamp(0.0, 10.0) / 10.0
        )
        rgbd = torch.cat([c_tiles, d_tiles], dim=-1).permute(0, 3, 1, 2).contiguous()  # (2, 4, 256, 256) on cuda:0
        assert rgbd.is_cuda and tuple(rgbd.shape) == (2, 4, mh, mw)

        torch.manual_seed(42)
        policy = torch.nn.Sequential(
            torch.nn.Conv2d(4, 16, kernel_size=5, stride=4, padding=2),
            torch.nn.ReLU(),
            torch.nn.Conv2d(16, 32, kernel_size=3, stride=4, padding=1),
            torch.nn.ReLU(),
            torch.nn.AdaptiveAvgPool2d((1, 1)),
            torch.nn.Flatten(),
            torch.nn.Linear(32, 7),
        ).cuda()
        opt = torch.optim.Adam(policy.parameters(), lr=3e-3)
        target_act = torch.tensor([[0.2, -0.3, 0.5, 0.1, -0.2, 0.4, 0.8], [-0.1, 0.2, 0.3, -0.4, 0.5, 0.1, 0.9]], device="cuda")
        losses = []
        for _ in range(8):
            opt.zero_grad()
            pred = policy(rgbd)
            loss = torch.nn.functional.mse_loss(pred, target_act)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        assert all(math.isfinite(x) for x in losses) and losses[-1] < losses[0], f"Policy loss did not decrease: {losses}"

        summary = {
            "device": device_name,
            "blas_compaction": {
                "blas_builds": st_init["blas_builds"],
                "uncompacted_bytes": st_init["blas_uncompacted_bytes"],
                "compacted_bytes": st_init["blas_compacted_bytes"],
                "saved_pct": compaction_saved_pct,
            },
            "upscaling_1080p": {
                "native_1080p_ms": round(native_ms, 2),
                "native_1080p_fps": native_fps,
                "upscaled_067_1080p_ms": round(upscaled_ms, 2),
                "upscaled_067_1080p_fps": upscaled_fps,
                "speedup": round(native_ms / max(upscaled_ms, 1e-3), 2),
            },
            "pbr_2d_textures": {"box_pixels": int(box_mask.sum()), "rgb_std": round(box_rgb_std, 4)},
            "domain_randomization": {
                "blas_builds_unchanged": st_dr["blas_builds"] == st_init["blas_builds"],
                "sphere_rgb_delta": round(dr_delta, 4),
            },
            "deformable_blas_refit": {
                "blas_refits": st_refit["blas_refits"],
                "blas_builds_unchanged": st_refit["blas_builds"] == st_init["blas_builds"],
                "refit_ms": round(refit_ms, 3),
                "cloth_depth_before_m": round(cloth_depth_before, 4),
                "cloth_depth_after_m": round(cloth_depth_after, 4),
            },
            "replicator_sdg_annotators": {
                "backend": BACKEND_ID,
                "annotator_count": len(sdg),
                "bbox_2d_count": len(sdg["bounding_box_2d_tight"]["data"]),
                "bbox_3d_count": len(sdg["bounding_box_3d"]["data"]),
                "semantic_ids": sem_unique,
            },
            "multicam_manipulation_vision_rl": {
                "atlas_grid": [cols, rows],
                "rgbd_shape": list(rgbd.shape),
                "loss_start": round(losses[0], 5),
                "loss_end": round(losses[-1], 5),
            },
        }
        print(f"PATHTRACER_V73_KITLESS_V2_SUMMARY={json.dumps(summary, sort_keys=True)}")
        print("PATHTRACER_V73_KITLESS_V2=PASS")
        return 0
    finally:
        for hnd in handles:
            hnd.close()
        lib.rpt_destroy(engine)


if __name__ == "__main__":
    raise SystemExit(main())
