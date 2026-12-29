# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline unit & static contract tests for v0.10.0 native Vulkan compute 3DGS."""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "compat" / "python"))

import radeon_3dgs  # noqa: E402
from scripts.devtools import code_xray  # noqa: E402

GS_SHADERS = (
    "radeon-pathtracer-gs-project.comp",
    "radeon-pathtracer-gs-prefix.comp",
    "radeon-pathtracer-gs-bin.comp",
    "radeon-pathtracer-gs-raster.comp",
)


def test_3dgs_capi_struct_abi_parity() -> None:
    assert ctypes.sizeof(radeon_3dgs.RptGaussianDesc) == 64
    capi_h = (REPO_ROOT / "plugins" / "hdRadeonPathTracer" / "radeon_pathtracer_capi.h").read_text(encoding="utf-8")
    assert "typedef struct RptGaussianDesc" in capi_h
    assert "rpt_upload_gaussians(" in capi_h
    assert "rpt_get_gaussian_count(" in capi_h
    assert "rpt_update_gaussian_group_transforms(" in capi_h
    assert "rpt_set_gaussian_shadow_catcher(" in capi_h
    assert "#define RPT_ABI_VERSION 5u" in capi_h


def test_3dgs_ply_roundtrip_sh0_and_sh1(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    n = 64
    pos = rng.uniform(-2.0, 2.0, (n, 3)).astype(np.float32)
    op = rng.uniform(0.15, 0.95, n).astype(np.float32)
    q_raw = rng.normal(size=(n, 4)).astype(np.float32)
    q = q_raw / np.linalg.norm(q_raw, axis=-1, keepdims=True)
    sc = rng.uniform(0.01, 0.25, (n, 3)).astype(np.float32)
    col = rng.uniform(0.05, 0.95, (n, 3)).astype(np.float32)
    sh1 = rng.uniform(-0.2, 0.2, (n, 3, 3)).astype(np.float32)

    p_sh1 = tmp_path / "sh1.ply"
    radeon_3dgs.save_3dgs_ply(p_sh1, pos, op, q, sc, col, sh1)
    loaded = radeon_3dgs.load_3dgs_ply(p_sh1, min_opacity=0.0)
    assert loaded["count"] == n
    assert np.allclose(loaded["positions"], pos, atol=1e-5)
    assert np.allclose(loaded["opacities"], op, atol=1e-4)
    assert np.allclose(loaded["quats_xyzw"], q, atol=1e-4)
    assert np.allclose(loaded["scales"], sc, atol=1e-4)
    assert np.allclose(loaded["colors_linear"], col, atol=1e-3)
    assert loaded["sh1_coeffs"] is not None
    assert np.allclose(loaded["sh1_coeffs"], sh1, atol=1e-5)

    p_sh0 = tmp_path / "sh0.ply"
    radeon_3dgs.save_3dgs_ply(p_sh0, pos, op, q, sc, col, None)
    loaded0 = radeon_3dgs.load_3dgs_ply(p_sh0, min_opacity=0.0)
    assert loaded0["count"] == n
    assert loaded0["sh1_coeffs"] is None

    gids = np.arange(n, dtype=np.float32) % 3.0
    arr, sh1_flat = radeon_3dgs.pack_gaussians_to_ctypes(
        loaded["positions"],
        loaded["opacities"],
        loaded["quats_xyzw"],
        loaded["scales"],
        loaded["colors_linear"],
        loaded["sh1_coeffs"],
        group_ids=gids,
    )
    assert len(arr) == n and sh1_flat is not None and sh1_flat.shape == (n * 12,)
    assert np.allclose([arr[i].pad for i in range(n)], gids, atol=1e-6)


def test_3dgs_shaders_header_push_parity_and_lds_budget() -> None:
    hdr = (REPO_ROOT / "shaders" / "include" / "gaussian_splat.glsl").read_text(encoding="utf-8")
    assert "SPDX-License-Identifier: Apache-2.0" in hdr
    hdr_code = "\n".join(line.split("//", 1)[0] for line in hdr.splitlines())
    assert "layout(" not in hdr_code, "gaussian_splat.glsl must contain pure structs/functions only"
    assert "invAcesToneMap(" in hdr and "gsEvalColor(" in hdr and "gsQuatToMat3(" in hdr

    for name in GS_SHADERS:
        p = REPO_ROOT / "shaders" / name
        assert p.is_file(), f"Missing 3DGS shader {name}"
        src = p.read_text(encoding="utf-8")
        assert "SPDX-License-Identifier: Apache-2.0" in src[:300]
        assert "#version 460" in src

    rep = code_xray.analyze_shaders(REPO_ROOT)
    assert rep["ok"] is True, f"Shader mismatch: {rep['mismatches']}"
    assert rep["lds_warnings"] == []
    by_name = {s["name"]: s for s in rep["shaders"]}
    for name, exp_bytes in (
        ("radeon-pathtracer-gs-project.comp", 36),
        ("radeon-pathtracer-gs-prefix.comp", 16),
        ("radeon-pathtracer-gs-bin.comp", 16),
        ("radeon-pathtracer-gs-raster.comp", 80),
    ):
        row = by_name[name]
        assert row["push_constant_bytes"] == exp_bytes
        assert row["cpp_push_bytes"] == exp_bytes
        assert row["push_parity_ok"] is True
        assert row["shared_bytes"] <= 24 * 1024, f"{name} exceeded 24 KB LDS budget: {row['shared_bytes']}"


def test_3dgs_cpp_wiring_and_zero_overhead_invariants() -> None:
    gs_cpp = (REPO_ROOT / "plugins" / "hdRadeonPathTracer" / "pt_gaussian_splat.cpp").read_text(encoding="utf-8")
    rp_cpp = (REPO_ROOT / "plugins" / "hdRadeonPathTracer" / "pt_render_pass.cpp").read_text(encoding="utf-8")
    di_cpp = (REPO_ROOT / "plugins" / "hdRadeonPathTracer" / "pt_device_init.cpp").read_text(encoding="utf-8")
    proj_glsl = (REPO_ROOT / "shaders" / "radeon-pathtracer-gs-project.comp").read_text(encoding="utf-8")
    rast_glsl = (REPO_ROOT / "shaders" / "radeon-pathtracer-gs-raster.comp").read_text(encoding="utf-8")

    assert "std::getenv(" not in gs_cpp
    assert "clearGaussians()" in gs_cpp
    assert "16777216u" in gs_cpp
    assert "viewCamerasBuf_.buffer == VK_NULL_HANDLE" in gs_cpp
    assert "if (gaussianCount_ > 0u && gsReady_ && !useOidn)" in rp_cpp
    assert "recordGaussianSplatPass(" in rp_cpp
    assert "initGaussianSplat(" in di_cpp and "cleanupGaussianSplat(" in di_cpp
    assert "ViewCamerasBuf" in proj_glsl and "uPush.viewIdx" in proj_glsl
    assert "uPush.vpOffX" in rast_glsl and "uPush.atlasWidth" in rast_glsl


def test_3dgs_transform_sh1_invariance_and_filters() -> None:
    rng = np.random.default_rng(7)
    n = 40
    pos = rng.uniform(-1.5, 1.5, (n, 3)).astype(np.float32)
    op = rng.uniform(0.2, 0.95, n).astype(np.float32)
    q_raw = rng.normal(size=(n, 4)).astype(np.float32)
    q = q_raw / np.linalg.norm(q_raw, axis=-1, keepdims=True)
    sc = rng.uniform(0.01, 0.20, (n, 3)).astype(np.float32)
    col = rng.uniform(0.05, 0.8, (n, 3)).astype(np.float32)
    sh1 = rng.uniform(-0.3, 0.3, (n, 3, 3)).astype(np.float32)
    data = {
        "positions": pos,
        "opacities": op,
        "quats_xyzw": q,
        "scales": sc,
        "colors_linear": col,
        "sh1_coeffs": sh1,
        "count": n,
    }

    rot_deg = (37.0, -52.0, 128.0)
    scale = 1.75
    shift = (0.4, -0.8, 1.2)
    R, _ = radeon_3dgs._euler_xyz_to_rotmat_and_quat(rot_deg)
    xf = radeon_3dgs.transform_gaussians(data, pos=shift, rot_deg=rot_deg, scale=scale, exposure_scale=1.5)

    assert np.allclose(xf["positions"], (pos @ R.T) * scale + np.array(shift), atol=1e-5)
    assert np.allclose(xf["scales"], sc * scale, atol=1e-5)
    assert np.allclose(xf["colors_linear"], col * 1.5, atol=1e-5)
    assert np.allclose(np.linalg.norm(xf["quats_xyzw"], axis=-1), 1.0, atol=1e-5)

    # Exact SH1 rotational invariance: eval_sh1(R @ d, sh1_rot) == eval_sh1(d, sh1)
    def _eval_sh1(d_vec: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
        c1 = 0.4886025119029199
        return c1 * (
            -d_vec[:, 1:2] * coeffs[:, 0, :]
            + d_vec[:, 2:3] * coeffs[:, 1, :]
            - d_vec[:, 0:1] * coeffs[:, 2, :]
        )

    d_local = rng.normal(size=(n, 3)).astype(np.float32)
    d_local /= np.linalg.norm(d_local, axis=-1, keepdims=True)
    d_world = (d_local @ R.T).astype(np.float32)
    assert np.allclose(_eval_sh1(d_world, xf["sh1_coeffs"]), _eval_sh1(d_local, sh1), atol=1e-5)

    # Spatial crop, exclude box & max_scale filters
    filtered = radeon_3dgs.transform_gaussians(
        data,
        max_scale=0.15,
        crop_bounds=((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)),
        exclude_boxes=[((-0.2, -0.2, -0.2), (0.2, 0.2, 0.2))],
    )
    fp = filtered["positions"]
    assert np.all(filtered["scales"].max(axis=-1) <= 0.15 + 1e-6)
    assert np.all((fp >= -1.0) & (fp <= 1.0))
    inside_ex = np.all((fp >= -0.2) & (fp <= 0.2), axis=-1)
    assert not np.any(inside_ex)


def test_3dgs_splat_roundtrip_and_colmap_zup_alignment(tmp_path: Path) -> None:
    import json

    rng = np.random.default_rng(99)
    n = 32
    pos = rng.uniform(-1.0, 1.0, (n, 3)).astype(np.float32)
    op = rng.uniform(0.2, 0.95, n).astype(np.float32)
    q_raw = rng.normal(size=(n, 4)).astype(np.float32)
    q = q_raw / np.linalg.norm(q_raw, axis=-1, keepdims=True)
    sc = rng.uniform(0.01, 0.1, (n, 3)).astype(np.float32)
    col = rng.uniform(0.05, 0.95, (n, 3)).astype(np.float32)

    p_splat = tmp_path / "scene.SPLAT"
    radeon_3dgs.save_3dgs_splat(p_splat, pos, op, q, sc, col)
    loaded = radeon_3dgs.load_3dgs_file(p_splat, min_opacity=0.0)
    assert loaded["count"] == n
    assert loaded["sh1_coeffs"] is None
    assert np.allclose(loaded["positions"], pos, atol=1e-5)
    assert np.allclose(loaded["scales"], sc, atol=1e-5)
    assert np.allclose(loaded["opacities"], op, atol=1e-2)
    assert np.allclose(loaded["colors_linear"], col, atol=2e-2)
    # Quaternion sign ambiguity q ~ -q
    dot = np.abs(np.sum(loaded["quats_xyzw"] * q, axis=-1))
    assert np.all(dot > 0.999)

    # Synthetic tilted COLMAP ring looking at (0.3, -0.2, 0.5)
    R_tilt, _ = radeon_3dgs._euler_xyz_to_rotmat_and_quat((35.0, -22.0, 15.0))
    up_true = R_tilt @ np.array([0.0, 0.0, 1.0])
    target = np.array([0.3, -0.2, 0.5])
    cams = []
    for k in range(16):
        ang = 2.0 * np.pi * k / 16.0
        p_local = np.array([2.5 * np.cos(ang), 2.5 * np.sin(ang), 1.0])
        p_w = target + R_tilt @ p_local
        fwd = target - p_w
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, up_true)
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        R_c2w = np.column_stack([right, down, fwd])
        cams.append({"id": k, "position": p_w.tolist(), "rotation": R_c2w.tolist()})
    cam_path = tmp_path / "cameras.json"
    cam_path.write_text(json.dumps(cams), encoding="utf-8")

    euler_deg, center = radeon_3dgs.estimate_colmap_zup_euler_deg(cam_path)
    R_fix, _ = radeon_3dgs._euler_xyz_to_rotmat_and_quat(euler_deg)
    assert np.allclose(R_fix @ up_true, [0.0, 0.0, 1.0], atol=1e-4)
    assert np.allclose(center, target, atol=1e-4)


def test_3dgs_renderer_cfg_defaults_zero_overhead() -> None:
    src = (REPO_ROOT / "compat" / "isaaclab_radeon_renderer.py").read_text(encoding="utf-8")
    assert "gaussian_ply_path: str = \"\"" in src or 'gaussian_ply_path: str = ""' in src
    assert "gaussian_shadow_strength: float = 0.0" in src
    assert "gaussian_ao_strength: float = 0.0" in src
    assert "gaussian_objects: tuple[dict[str, Any], ...] = ()" in src
    assert "self._gaussian_count == 0" in src
    assert "def set_gaussians_from_file(" in src
    assert "def clear_gaussians(" in src
