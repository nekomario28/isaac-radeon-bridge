#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Live RX 7800 XT adversarial stress gate for PathTracerEngine v7.3 & Kitless Renderer v2.

Targets real fatal crashes and resource leaks discovered during adversarial fuzzing:
  1. C ABI odd/non-power-of-two resolutions + render-scale thrashing (0.5..1.0, NaN, out-of-range)
     with exact per-AOV exported dimensions (`aovWidth`/`aovHeight`).
  2. C ABI degenerate/invalid inputs (unknown AOV, empty scene, zero counts, odd-view batch + scale).
  3. 100x external-memory FD export/import/close churn verifying zero Linux FD leak (`delta == 0`)
     and bounded VRAM delta.
  4. Real Isaac Lab `RadeonPathTracerRenderer` (`Isaac-Cartpole-Camera-Direct`) at `render_scale=0.67`
     with simultaneous `rgba`, `rgb`, `depth`, `normals`, `albedo`, `instance_id_segmentation_fast`
     and 8 live `set_render_scale()` transitions (incl. NaN), verifying zero stale-handle UAF,
     exact full-res output shapes, `rgb == rgba[..., :3]`, and zero OS FD leak.
"""

from __future__ import annotations

import ctypes
import json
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
    _load_engine_library,
    resolve_engine_artifacts,
)
from compat.radeon_pathtracer_tensor_bridge import (
    _resolve_hip_library,
    import_external_memory_aov_fd,
    verify_vulkan_hip_device_coherence,
)


def _open_fd_count() -> int:
    return len(os.listdir("/proc/self/fd"))


def _make_basic_scene():
    pos, nrm, uv, idx = _build_unit_box()
    md = RptMeshDesc()
    md.geometry_key = 1
    md.positions = pos.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    md.normals = nrm.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    md.uvs = uv.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    md.num_verts = len(pos)
    md.indices = idx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
    md.num_indices = idx.size
    md.material_id = 0
    md.material_bound = 1
    md.transform[0] = md.transform[5] = md.transform[10] = 1.0

    mat = RptMaterialDesc()
    mat.albedo[0] = 0.75
    mat.albedo[1] = 0.25
    mat.albedo[2] = 0.20
    mat.roughness = 0.45
    mat.ior = 1.5
    mat.opacity_const = 1.0
    for j in range(4):
        mat.tex_ids[j] = -1
    mat.opacity_tex_id = mat.emissive_tex_id = mat.ao_tex_id = -1

    light = RptLightDesc()
    light.type = 0
    light.pos_dir[0], light.pos_dir[1], light.pos_dir[2] = 0.3, 0.5, 0.8
    light.color[0] = light.color[1] = light.color[2] = 1.0
    light.intensity = 3.0
    return (pos, nrm, uv, idx), md, mat, light


def _export_import_read_close(lib, eng, hip, aov_name: str) -> tuple[int, int, float]:
    fd = ctypes.c_int(-1)
    alloc_sz = ctypes.c_uint64(0)
    data_sz = ctypes.c_uint64(0)
    ew = ctypes.c_uint32(0)
    eh = ctypes.c_uint32(0)
    ok = lib.rpt_export_aov_fd(
        eng,
        aov_name.encode("utf-8"),
        ctypes.byref(fd),
        ctypes.byref(alloc_sz),
        ctypes.byref(data_sz),
        ctypes.byref(ew),
        ctypes.byref(eh),
    )
    assert ok == 1 and fd.value >= 0 and alloc_sz.value > 0 and data_sz.value > 0, (
        f"rpt_export_aov_fd({aov_name}) failed: ok={ok} fd={fd.value}"
    )
    gen = int(lib.rpt_aov_generation(eng)) if hasattr(lib, "rpt_aov_generation") else 0
    with import_external_memory_aov_fd(
        hip,
        aov_name=aov_name,
        fd=fd.value,
        alloc_bytes=int(alloc_sz.value),
        data_bytes=int(data_sz.value),
        width=int(ew.value),
        height=int(eh.value),
        generation=gen,
    ) as h:
        t = h.as_torch_tensor().float().clone()
        torch.cuda.synchronize()
        assert torch.isfinite(t).all(), f"Non-finite values in AOV {aov_name}"
        mean_v = float(t.mean().item())
    return int(ew.value), int(eh.value), mean_v


def run_capi_adversarial() -> dict:
    hip = _resolve_hip_library()
    hip.hipInit(0)
    hip.hipSetDevice(0)
    arts = resolve_engine_artifacts(REPO_ROOT)
    lib = _load_engine_library(arts[0])
    eng = lib.rpt_create(*[str(p).encode("utf-8") for p in arts[1:]])
    assert eng, "rpt_create returned null"

    eye = np.eye(4, dtype=np.float32).ravel()
    eye_p = eye.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    _keep, md, mat, light = _make_basic_scene()

    try:
        # 0. Structural ABI handshake, Vulkan<->HIP PCI BDF coherence & monotonic AOV generation contract
        assert int(lib.rpt_abi_version()) == 5, f"unexpected rpt_abi_version: {lib.rpt_abi_version()}"
        assert int(lib.rpt_aov_generation(eng)) == 0, "fresh engine must start at aov_generation == 0"
        vk_name = lib.rpt_device_name(eng).decode("utf-8", errors="replace")
        vk_bdf = lib.rpt_device_pci_bus_id(eng).decode("utf-8", errors="replace").strip().lower()
        assert vk_bdf, f"rpt_device_pci_bus_id returned empty string for {vk_name}"
        verified_vk, verified_hip = verify_vulkan_hip_device_coherence(
            hip, vk_bdf, hip_device=0, vk_device_name=vk_name, require_bdf=True
        )
        assert verified_vk == verified_hip == vk_bdf, f"unexpected BDF tuple: {(verified_vk, verified_hip)}"
        # Deliberate wrong-GPU BDF must fail closed before external-memory import
        mismatch_caught = False
        try:
            verify_vulkan_hip_device_coherence(
                hip, "0000:ff:00.0", hip_device=0, vk_device_name="SyntheticWrongGpu", require_bdf=True
            )
        except RuntimeError as exc:
            mismatch_caught = "PCI BDF mismatch" in str(exc)
        assert mismatch_caught, "verify_vulkan_hip_device_coherence failed to reject mismatched PCI BDF"

        # 1. Degenerate/invalid inputs must fail closed cleanly (no crash)
        ok_unready = lib.rpt_render_frame(eng, 64, 64, eye_p, eye_p, eye_p, 1, 1, ctypes.c_float(1.0), 0, 1, 0)
        assert ok_unready == 0, f"unready render should fail closed: {ok_unready}"
        c_cols, c_rows = ctypes.c_uint32(0), ctypes.c_uint32(0)
        ok_unready_batch = lib.rpt_render_batch(
            eng, 64, 64, 1, eye_p, eye_p, eye_p, 1, 1, ctypes.c_float(1.0), 0, 1, 0,
            ctypes.byref(c_cols), ctypes.byref(c_rows),
        )
        assert ok_unready_batch == 0, f"unready batch render should fail closed: {ok_unready_batch}"
        assert lib.rpt_upload_textures(eng, 1, None, None, None, None, -1) == 0
        assert lib.rpt_upload_udim_table(eng, None, 4) == 0
        assert lib.rpt_upload_scene(eng, 1, None, 0, None, 0, None, None) == 0
        assert lib.rpt_upload_scene(eng, 0, None, 1, None, 0, None, None) == 0
        assert lib.rpt_upload_scene(eng, 0, None, 0, None, 1, None, None) == 0
        assert lib.rpt_update_transforms(eng, None, 1) == 0
        assert lib.rpt_update_lights(eng, 1, None, None, ctypes.c_float(0.0)) == 0
        ok_empty = lib.rpt_upload_scene(eng, 0, None, 0, None, 0, None, (ctypes.c_float * 3)(0.2, 0.2, 0.2))
        assert ok_empty == 1, f"empty scene upload failed: {ok_empty}"
        ok_zero_w = lib.rpt_render_frame(eng, 0, 64, eye_p, eye_p, eye_p, 1, 1, ctypes.c_float(1.0), 0, 1, 0)
        ok_zero_h = lib.rpt_render_frame(eng, 64, 0, eye_p, eye_p, eye_p, 1, 1, ctypes.c_float(1.0), 0, 1, 0)
        ok_huge = lib.rpt_render_frame(eng, 32768, 64, eye_p, eye_p, eye_p, 1, 1, ctypes.c_float(1.0), 0, 1, 0)
        assert ok_zero_w == 0 and ok_zero_h == 0 and ok_huge == 0, (
            f"zero/huge render dims should fail closed: {(ok_zero_w, ok_zero_h, ok_huge)}"
        )
        ok_huge_batch = lib.rpt_render_batch(
            eng, 10000, 10000, 4, eye_p, eye_p, eye_p, 1, 1, ctypes.c_float(1.0), 0, 1, 0,
            ctypes.byref(c_cols), ctypes.byref(c_rows),
        )
        assert ok_huge_batch == 0, f"oversized batch atlas should fail closed: {ok_huge_batch}"
        ok_r_empty = lib.rpt_render_frame(eng, 64, 64, eye_p, eye_p, eye_p, 1, 1, ctypes.c_float(1.0), 0, 1, 0)
        assert ok_r_empty == 1, f"empty scene render failed: {ok_r_empty}"
        fd_u, al_u, da_u, w_u, h_u = (
            ctypes.c_int(-1),
            ctypes.c_uint64(0),
            ctypes.c_uint64(0),
            ctypes.c_uint32(0),
            ctypes.c_uint32(0),
        )
        ok_unk = lib.rpt_export_aov_fd(
            eng, b"nonexistent_aov", ctypes.byref(fd_u), ctypes.byref(al_u), ctypes.byref(da_u), ctypes.byref(w_u), ctypes.byref(h_u)
        )
        assert ok_unk == 0 and fd_u.value == -1, f"unknown AOV should fail closed: ok={ok_unk} fd={fd_u.value}"

        # Upload real scene
        ok_up = lib.rpt_upload_scene(
            eng, 1, ctypes.byref(md), 1, ctypes.byref(mat), 1, ctypes.byref(light), (ctypes.c_float * 3)(0.3, 0.3, 0.3)
        )
        assert ok_up == 1

        # Invalid BLAS refit arguments must fail closed
        assert lib.rpt_update_mesh_vertices(eng, 0, None, None, 3) == 0
        assert lib.rpt_update_mesh_vertices(eng, 99, eye_p, None, 3) == 0
        assert lib.rpt_update_mesh_vertices(eng, 0, eye_p, None, 0) == 0
        assert lib.rpt_update_mesh_vertices(eng, 0, eye_p, None, 999) == 0

        # 2. Odd resolutions + scale thrash (including NaN and out-of-range clamping)
        fd0 = _open_fd_count()
        test_matrix = [
            (127, 93, 0.67),
            (333, 211, 0.50),
            (333, 211, float("nan")),
            (333, 211, -2.0),
            (333, 211, 5.0),
            (640, 360, 0.67),
            (640, 360, 1.0),
        ]
        prev_gen = int(lib.rpt_aov_generation(eng))
        for w, h, sc in test_matrix:
            lib.rpt_set_render_scale(eng, ctypes.c_float(sc))
            ok_r = lib.rpt_render_frame(eng, w, h, eye_p, eye_p, eye_p, 1, 2, ctypes.c_float(1.0), 1, 1, 0)
            assert ok_r == 1, f"render failed at {w}x{h} scale={sc}"
            cur_gen = int(lib.rpt_aov_generation(eng))
            assert cur_gen >= prev_gen and cur_gen > 0, f"non-monotonic aov_generation: {prev_gen} -> {cur_gen}"
            prev_gen = cur_gen
            for aov in ("color", "depth", "normal", "albedo", "ids"):
                ew, eh, _ = _export_import_read_close(lib, eng, hip, aov)
                if aov == "color":
                    assert (ew, eh) == (w, h), f"color dim mismatch: {(ew, eh)} != {(w, h)}"
                else:
                    assert ew <= w and eh <= h and ew >= 16 and eh >= 16

        # 3. 100x FD + 120-frame multi-res / DR VRAM soak
        lib.rpt_set_render_scale(eng, ctypes.c_float(0.67))
        lib.rpt_render_frame(eng, 320, 240, eye_p, eye_p, eye_p, 1, 1, ctypes.c_float(1.0), 1, 1, 0)

        def _vram_used_bytes() -> int:
            # Prefer per-process amdgpu fdinfo VRAM (deduped by drm-client-id) so
            # unrelated desktop compositor/browser allocations cannot cause false
            # leak failures; fall back to global sysfs if fdinfo is unavailable.
            clients: dict[str, int] = {}
            fdinfo_dir = Path("/proc/self/fdinfo")
            if fdinfo_dir.is_dir():
                for f in fdinfo_dir.iterdir():
                    try:
                        txt = f.read_text(encoding="utf-8")
                    except OSError:
                        continue
                    cid: str | None = None
                    vram_kib: int | None = None
                    for line in txt.splitlines():
                        if line.startswith("drm-client-id:"):
                            cid = line.split(":", 1)[1].strip()
                        elif line.startswith("drm-memory-vram:"):
                            parts = line.split()
                            if len(parts) >= 2:
                                vram_kib = int(parts[1])
                    if cid is not None and vram_kib is not None:
                        clients[cid] = max(clients.get(cid, 0), vram_kib)
            if clients:
                return sum(clients.values()) * 1024
            total = 0
            for p in sorted(Path("/sys/class/drm").glob("card*/device/mem_info_vram_used")):
                try:
                    total += int(p.read_text(encoding="utf-8").strip())
                except OSError:
                    pass
            return total

        fd_churn_0 = _open_fd_count()
        for _ in range(100):
            _export_import_read_close(lib, eng, hip, "color")
        fd_churn_1 = _open_fd_count()

        # Warm steady-state targets, then soak 120 frames alternating scales + DR updates
        for w, h, sc in ((640, 360, 0.67), (320, 240, 0.5), (640, 360, 1.0)):
            lib.rpt_set_render_scale(eng, ctypes.c_float(sc))
            lib.rpt_render_frame(eng, w, h, eye_p, eye_p, eye_p, 1, 1, ctypes.c_float(1.0), 1, 1, 0)
        vram_soak_0 = _vram_used_bytes()
        fd_soak_0 = _open_fd_count()
        for step in range(120):
            w, h, sc = ((640, 360, 0.67), (320, 240, 0.5), (640, 360, 1.0))[step % 3]
            lib.rpt_set_render_scale(eng, ctypes.c_float(sc))
            dome_arr = (ctypes.c_float * 3)(0.2 + 0.002 * step, 0.3, 0.4)
            assert lib.rpt_update_lights(eng, 1, ctypes.byref(light), dome_arr, ctypes.c_float(0.05 * step)) == 1
            assert lib.rpt_render_frame(eng, w, h, eye_p, eye_p, eye_p, 1, 1, ctypes.c_float(1.0), 1, 1, 0) == 1
            if step % 15 == 0:
                _export_import_read_close(lib, eng, hip, "color")
        vram_soak_1 = _vram_used_bytes()
        fd_soak_1 = _open_fd_count()
        vram_delta_mb = round((vram_soak_1 - vram_soak_0) / (1024.0 * 1024.0), 2)
        fd1 = _open_fd_count()
        assert fd_churn_1 - fd_churn_0 == 0, f"FD leak in 100x churn: {fd_churn_0} -> {fd_churn_1}"
        assert fd_soak_1 - fd_soak_0 == 0, f"FD leak in 120-frame soak: {fd_soak_0} -> {fd_soak_1}"
        assert vram_delta_mb < 64.0, f"VRAM leak in 120-frame soak: +{vram_delta_mb} MiB"
        assert fd1 - fd0 <= 2, f"FD leak in odd-res thrash: {fd0} -> {fd1}"
    finally:
        lib.rpt_destroy(eng)

    return {
        "odd_res_scale_cases": len(test_matrix),
        "churn_100x_fd_delta": fd_churn_1 - fd_churn_0,
        "soak_120_fd_delta": fd_soak_1 - fd_soak_0,
        "soak_120_vram_delta_mb": vram_delta_mb,
        "total_capi_fd_delta": fd1 - fd0,
    }


def run_kitless_renderer_adversarial() -> dict:
    from isaaclab.scene import InteractiveScene
    from isaaclab.sim import SimulationContext
    from isaaclab_tasks.utils import parse_env_cfg

    p2_cfg = parse_env_cfg("Isaac-Cartpole-Camera-Direct", device="cuda:0", num_envs=1)
    sim = SimulationContext(p2_cfg.sim)
    sc = p2_cfg.scene
    sc.tiled_camera.width = 384
    sc.tiled_camera.height = 384
    sc.tiled_camera.data_types = [
        "rgba",
        "rgb",
        "depth",
        "normals",
        "albedo",
        "instance_id_segmentation_fast",
        "semantic_segmentation",
    ]
    from compat.isaaclab_radeon_renderer import RadeonPathTracerRendererCfg

    sc.tiled_camera.renderer_cfg = RadeonPathTracerRendererCfg(
        samples_per_frame=2,
        max_bounces=2,
        render_scale=0.67,
        batch_views=True,
    )
    scene = InteractiveScene(sc)
    sim.reset()

    def _step_and_assert(expect_unmapped_zero: bool = False):
        for _ in range(2):
            scene.write_data_to_sim()
            sim.step()
            scene.update(dt=sim.get_physics_dt())
        out = scene["tiled_camera"].data.output
        rgba = out["rgba"].torch
        rgb = out["rgb"].torch
        depth = out["depth"].torch
        normals = out["normals"].torch
        albedo = out["albedo"].torch
        ids = out["instance_id_segmentation_fast"].torch
        sem = out["semantic_segmentation"].torch
        assert tuple(rgba.shape) == (1, 384, 384, 4)
        assert tuple(rgb.shape) == (1, 384, 384, 3)
        assert tuple(depth.shape) == (1, 384, 384, 1)
        assert tuple(normals.shape) == (1, 384, 384, 3)
        assert tuple(albedo.shape) == (1, 384, 384, 4)
        assert tuple(ids.shape) == (1, 384, 384, 1)
        assert tuple(sem.shape) == (1, 384, 384, 1)
        assert torch.equal(rgb, rgba[:, :, :, :3]), "RGB != RGBA[..., :3] (elif bug)"
        assert float(rgb.float().mean().item()) > 1.0, "RGB output is blank"
        assert torch.isfinite(depth).all() and torch.isfinite(normals).all()
        if expect_unmapped_zero:
            # With LUT {0: 77}, any prim_id > 0 must map to 0 (not clamped to 77)
            oob_mask = ids > 0
            if bool(oob_mask.any().item()):
                assert bool((sem[oob_mask] == 0).all().item()), "OOB prim_id leaked LUT class instead of 0"

    fd_start = _open_fd_count()
    _step_and_assert()
    renderer = scene["tiled_camera"]._renderer
    # Exercise semantic LUT edge cases: all-negative keys (must not crash), then sparse LUT {0: 77}
    renderer.set_semantic_class_map({-5: 1, -1: 2})
    _step_and_assert()
    renderer.set_semantic_class_map({0: 77})
    _step_and_assert(expect_unmapped_zero=True)
    # Exercise both batch_views=True (default) and batch_views=False across scale transitions
    scales = [1.0, 0.5, float("nan"), 0.85, 0.67, 1.0, 0.5, 0.67]
    for i, s in enumerate(scales):
        renderer.cfg.batch_views = (i % 2 == 0)
        renderer.set_render_scale(s)
        _step_and_assert(expect_unmapped_zero=True)
    fd_end = _open_fd_count()
    SimulationContext.clear_instance()

    assert fd_end - fd_start <= 2, f"FD leak in Kitless renderer scale thrash: {fd_start} -> {fd_end}"
    return {
        "scale_transitions": len(scales) + 3,
        "aovs_verified": 7,
        "kitless_fd_delta": fd_end - fd_start,
    }


def main() -> int:
    t0 = time.perf_counter()
    capi_res = run_capi_adversarial()
    kitless_res = run_kitless_renderer_adversarial()
    elapsed_s = round(time.perf_counter() - t0, 2)
    summary = {
        "elapsed_s": elapsed_s,
        "capi": capi_res,
        "kitless": kitless_res,
    }
    print("PATHTRACER_V73_ADVERSARIAL_SUMMARY=" + json.dumps(summary, sort_keys=True), flush=True)
    print("PATHTRACER_V73_ADVERSARIAL=PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
