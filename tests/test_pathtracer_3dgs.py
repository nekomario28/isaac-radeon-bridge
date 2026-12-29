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

    arr, sh1_flat = radeon_3dgs.pack_gaussians_to_ctypes(
        loaded["positions"],
        loaded["opacities"],
        loaded["quats_xyzw"],
        loaded["scales"],
        loaded["colors_linear"],
        loaded["sh1_coeffs"],
    )
    assert len(arr) == n and sh1_flat is not None and sh1_flat.shape == (n * 12,)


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
        ("radeon-pathtracer-gs-project.comp", 32),
        ("radeon-pathtracer-gs-prefix.comp", 16),
        ("radeon-pathtracer-gs-bin.comp", 16),
        ("radeon-pathtracer-gs-raster.comp", 32),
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

    assert "std::getenv(" not in gs_cpp
    assert "clearGaussians()" in gs_cpp
    assert "if (gaussianCount_ > 0u && gsReady_ && !useOidn && activeNumViews_ <= 1u)" in rp_cpp
    assert "recordGaussianSplatPass(" in rp_cpp
    assert "initGaussianSplat(" in di_cpp and "cleanupGaussianSplat(" in di_cpp
