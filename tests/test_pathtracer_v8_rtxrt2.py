# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline deterministic structural & contract guards for Path Tracer v8.0 tracks.

Verifies all 16 SPIR-V shader sources, Vulkan VK_KHR_cooperative_matrix WMMA
and RDNA2 ALU weight-table parity, Wavefront 6-stage indirect dispatch wiring,
Radiance Cache / Post-FX / TAAU / Specular ReSTIR env catalog registration, and
build/packaging script completeness without requiring a live GPU.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "compat" / "python"))

import radeon_config  # noqa: E402

EXPECTED_V8_SHADERS = (
    "radeon-pathtracer.comp",
    "radeon-pathtracer-denoise.comp",
    "radeon-pathtracer-aa.comp",
    "radeon-pathtracer-restir-gi.comp",
    "radeon-pathtracer-restir-spec.comp",
    "radeon-pathtracer-rc-resolve.comp",
    "radeon-pathtracer-post.comp",
    "radeon-pathtracer-taau.comp",
    "radeon-pathtracer-neural-wmma.comp",
    "radeon-pathtracer-neural-alu.comp",
    "radeon-pathtracer-wf-raygen.comp",
    "radeon-pathtracer-wf-intersect.comp",
    "radeon-pathtracer-wf-sort.comp",
    "radeon-pathtracer-wf-shade.comp",
    "radeon-pathtracer-wf-shadow.comp",
    "radeon-pathtracer-wf-resolve.comp",
)


def test_all_16_pathtracer_v8_shaders_exist_and_have_license_header():
    shaders_dir = REPO_ROOT / "shaders"
    for name in EXPECTED_V8_SHADERS:
        p = shaders_dir / name
        assert p.is_file(), f"Missing shader: {p}"
        head = p.read_text(encoding="utf-8")[:300]
        assert "SPDX-License-Identifier: Apache-2.0" in head, f"Missing Apache-2.0 header in {name}"
        assert "#version 460" in p.read_text(encoding="utf-8"), f"Missing #version 460 in {name}"


def test_build_and_packaging_scripts_cover_all_v8_shaders():
    ensure_sh = (REPO_ROOT / "scripts" / "ensure-hd-radeon-pathtracer.sh").read_text(encoding="utf-8")
    cmake_txt = (REPO_ROOT / "plugins" / "hdRadeonPathTracer" / "CMakeLists.txt").read_text(encoding="utf-8")
    docker_build = (REPO_ROOT / "scripts" / "build-ubuntu-pathtracer-docker.sh").read_text(encoding="utf-8")
    pkg_sh = (REPO_ROOT / "scripts" / "package-prebuilt-bundle.sh").read_text(encoding="utf-8")
    dockerfile = (REPO_ROOT / "docker" / "Dockerfile.isaac-radeon-overlay").read_text(encoding="utf-8")

    for name in EXPECTED_V8_SHADERS:
        assert name in ensure_sh, f"{name} missing from ensure-hd-radeon-pathtracer.sh"
        assert f"{name}.spv" in cmake_txt, f"{name}.spv missing from CMakeLists.txt"

    assert "radeon-pathtracer*.comp" in docker_build
    assert "radeon-pathtracer*.comp" in dockerfile
    assert "*.spv" in pkg_sh
    assert "neural_denoise_weights.hpp" in ensure_sh


def test_neural_denoiser_weight_table_exact_816_finite_fp16_values():
    hdr = (REPO_ROOT / "plugins" / "hdRadeonPathTracer" / "neural_denoise_weights.hpp").read_text(encoding="utf-8")
    assert "std::array<float, 816>" in hdr
    floats = re.findall(r"[+-]\d+\.\d+f", hdr)
    assert len(floats) == 816, f"Expected 816 trained FP16 weights, found {len(floats)}"
    vals = [float(x[:-1]) for x in floats]
    assert all(-64.0 < v < 64.0 for v in vals), "Weight magnitude out of safe FP16 range"


def test_wmma_and_alu_neural_shaders_share_4scale_architecture():
    wmma = (REPO_ROOT / "shaders" / "radeon-pathtracer-neural-wmma.comp").read_text(encoding="utf-8")
    alu = (REPO_ROOT / "shaders" / "radeon-pathtracer-neural-alu.comp").read_text(encoding="utf-8")
    assert "GL_KHR_cooperative_matrix" in wmma
    assert "coopMatMulAdd" in wmma
    assert "GL_KHR_cooperative_matrix" not in alu
    for token in ("computeBilateralDisk", "kOff7", "dLogits", "sLogits"):
        assert token in wmma, f"{token} missing in neural-wmma.comp"
        assert token in alu, f"{token} missing in neural-alu.comp"


def test_env_catalog_registers_all_v8_pathtracer_controls():
    cat = radeon_config.ENV_CATALOG
    for key in (
        "ISAAC_RADEON_PT_RADIANCE_CACHE",
        "ISAAC_RADEON_PT_WAVEFRONT",
        "ISAAC_RADEON_PT_RESTIR_SPEC",
        "ISAAC_RADEON_PT_UPSCALER",
        "ISAAC_RADEON_PT_BLOOM",
        "ISAAC_RADEON_PT_BLOOM_THRESHOLD",
        "ISAAC_RADEON_PT_AUTO_EXPOSURE",
        "ISAAC_RADEON_PT_MOTION_BLUR",
    ):
        assert key in cat, f"{key} missing from ENV_CATALOG"
    denoise_choices = set(cat["ISAAC_RADEON_PT_DENOISER"]["choices"])
    assert {"neural", "neural-wmma", "neural-alu"}.issubset(denoise_choices)


def test_engine_wires_coop_matrix_wavefront_restir_spec_and_stats():
    vk_hpp = (REPO_ROOT / "plugins" / "hdRadeonPathTracer" / "radeon_pathtracer_vk.hpp").read_text(encoding="utf-8")
    hydra_cpp = (REPO_ROOT / "plugins" / "hdRadeonPathTracer" / "hdRadeonPathTracer.cpp").read_text(encoding="utf-8")
    for sym in (
        "VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME",
        "vkCmdDispatchIndirect",
        "initWavefront",
        "initRestirSpec",
        "initNeuralDenoiser",
        "radianceCacheActive",
        "neuralWmmaSupported",
    ):
        assert sym in vk_hpp, f"{sym} missing in radeon_pathtracer_vk.hpp"
    for stat_key in (
        'stats["radianceCacheActive"]',
        'stats["taauActive"]',
        'stats["postFxActive"]',
        'stats["wavefrontActive"]',
        'stats["restirSpecActive"]',
        'stats["neuralWmmaSupported"]',
        'stats["neuralDenoiseActive"]',
    ):
        assert stat_key in hydra_cpp, f"{stat_key} missing in hdRadeonPathTracer.cpp"
