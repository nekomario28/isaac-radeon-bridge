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
    "radeon-pathtracer-gbuf-primary.comp",
    "radeon-pathtracer-wmma-rr.comp",
    "radeon-pathtracer-alu-rr.comp",
    "radeon-pathtracer-wf-raygen.comp",
    "radeon-pathtracer-wf-intersect.comp",
    "radeon-pathtracer-wf-sort.comp",
    "radeon-pathtracer-wf-shade.comp",
    "radeon-pathtracer-wf-shadow.comp",
    "radeon-pathtracer-wf-resolve.comp",
    "radeon-pathtracer-gs-project.comp",
    "radeon-pathtracer-gs-prefix.comp",
    "radeon-pathtracer-gs-bin.comp",
    "radeon-pathtracer-gs-raster.comp",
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

    # All build/packaging scripts use single-source glob discovery (no manual 16-file drift)
    assert "radeon-pathtracer*.comp" in ensure_sh
    assert "radeon-pathtracer*.comp" in cmake_txt
    assert "radeon-pathtracer*.comp" in docker_build
    assert "radeon-pathtracer*.comp" in dockerfile
    assert "*.spv" in pkg_sh
    assert "plugins/hdRadeonPathTracer/*.hpp" in ensure_sh or "neural_denoise_weights.hpp" in ensure_sh


def test_neural_denoiser_weight_table_exact_2128_finite_fp16_values():
    for fname in ("neural_denoise_weights.hpp", "rr_denoise_weights.hpp"):
        hdr = (REPO_ROOT / "plugins" / "hdRadeonPathTracer" / fname).read_text(encoding="utf-8")
        assert "std::array<float, 2128>" in hdr
        floats = re.findall(r"[+-]\d+\.\d+f", hdr)
        assert len(floats) == 2128, f"Expected 2128 trained FP16 weights in {fname}, found {len(floats)}"
        vals = [float(x[:-1]) for x in floats]
        assert all(-64.0 < v < 64.0 for v in vals), f"Weight magnitude out of safe FP16 range in {fname}"


def test_wmma_and_alu_neural_shaders_share_4scale_architecture():
    wmma = (REPO_ROOT / "shaders" / "radeon-pathtracer-neural-wmma.comp").read_text(encoding="utf-8")
    alu = (REPO_ROOT / "shaders" / "radeon-pathtracer-neural-alu.comp").read_text(encoding="utf-8")
    assert "GL_KHR_cooperative_matrix" in wmma
    assert "coopMatMulAdd" in wmma
    assert "GL_KHR_cooperative_matrix" not in alu
    for token in ("computeBilateralDisk", "kOff7", "dLogits", "sLogits", "fetchReprojectedHistory", "curNeuralHist"):
        assert token in wmma, f"{token} missing in neural-wmma.comp"
        assert token in alu, f"{token} missing in neural-alu.comp"

    # Phase 1 Ray Reconstruction (1x native G-Buffer + 0.5x trace -> 1-pass WMMA / ALU RR parity)
    gbuf = (REPO_ROOT / "shaders" / "radeon-pathtracer-gbuf-primary.comp").read_text(encoding="utf-8")
    wmma_rr = (REPO_ROOT / "shaders" / "radeon-pathtracer-wmma-rr.comp").read_text(encoding="utf-8")
    alu_rr = (REPO_ROOT / "shaders" / "radeon-pathtracer-alu-rr.comp").read_text(encoding="utf-8")
    assert "rayQueryInitializeEXT" in gbuf and "rrGbufND" in gbuf
    assert "GL_KHR_cooperative_matrix" in wmma_rr and "coopMatMulAdd" in wmma_rr
    assert "GL_KHR_cooperative_matrix" not in alu_rr
    for token in ("gatherHalfScale0", "gatherHalfRing", "fetchFullTemporalHistory", "outLinearHdr", "packFp16Rgba"):
        assert token in wmma_rr, f"{token} missing in wmma-rr.comp"
        assert token in alu_rr, f"{token} missing in alu-rr.comp"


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
        "ISAAC_RADEON_PT_RL_FAST",
    ):
        assert key in cat, f"{key} missing from ENV_CATALOG"
    denoise_choices = set(cat["ISAAC_RADEON_PT_DENOISER"]["choices"])
    assert {"atrous-fast", "neural", "neural-wmma", "neural-alu", "rr", "wmma-rr", "alu-rr"}.issubset(denoise_choices)


def test_engine_wires_coop_matrix_wavefront_restir_spec_and_stats():
    from _pathtracer_src import read_hydra_sources, read_vk_engine_sources

    vk_hpp = read_vk_engine_sources()
    hydra_cpp = read_hydra_sources()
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


def test_hybrid_cascaded_wmma_and_clear_glass_denoising_guards():
    from _pathtracer_src import read_pathtracer_shader_sources, read_vk_engine_sources

    vk_src = read_vk_engine_sources()
    common = (REPO_ROOT / "shaders" / "include" / "denoise_common.glsl").read_text(encoding="utf-8")
    den = (REPO_ROOT / "shaders" / "radeon-pathtracer-denoise.comp").read_text(encoding="utf-8")
    wmma = (REPO_ROOT / "shaders" / "radeon-pathtracer-neural-wmma.comp").read_text(encoding="utf-8")
    alu = (REPO_ROOT / "shaders" / "radeon-pathtracer-neural-alu.comp").read_text(encoding="utf-8")
    spec_res = (REPO_ROOT / "shaders" / "radeon-pathtracer-restir-spec.comp").read_text(encoding="utf-8")
    wf_int = (REPO_ROOT / "shaders" / "radeon-pathtracer-wf-intersect.comp").read_text(encoding="utf-8")
    wf_shd = (REPO_ROOT / "shaders" / "radeon-pathtracer-wf-shade.comp").read_text(encoding="utf-8")
    wf_shw = (REPO_ROOT / "shaders" / "radeon-pathtracer-wf-shadow.comp").read_text(encoding="utf-8")
    post = (REPO_ROOT / "shaders" / "radeon-pathtracer-post.comp").read_text(encoding="utf-8")

    # Hybrid Cascaded Split-NRD pre-filter (step=1,2,4) feeds Vulkan WMMA/ALU neural reconstruction
    assert "const bool neuralPreFilter = useNeural && (denoisePipeline_ != VK_NULL_HANDLE);" in vk_src
    assert "(neuralPreFilter ? 2u : 0u)" in vk_src
    assert "bool prefiltered = ((uPush.flags & 2u) != 0u);" in wmma
    assert "bool prefiltered = ((uPush.flags & 2u) != 0u);" in alu

    # Single-source denoise_common.glsl prevents glass/mirror/chrome drift across denoise/wmma/alu
    assert "float glassChromaWeight(" in common
    assert "float specEffectiveBlend(" in common
    assert "bool isMirrorSurface(" in common
    for src in (den, wmma, alu):
        assert '#include "include/denoise_common.glsl"' in src
        assert "glassChromaWeight(" in src

    # Specular ReSTIR uses normalized Pairwise MIS + direct-preserving indirect delta (zero direct reflection erasure)
    assert "float canonMisW = 0.0;" in spec_res
    assert "vec3 deltaInd = resampledInd - canonInd;" in spec_res

    # Wavefront physical parity: emissive mesh lights (type 7), analytical area-light MIS, Split-Fresnel glass, glass shadow transmittance
    assert "evalAreaLightIntersection(" in wf_int
    assert "else if (ltype == 7)" in wf_shd
    assert "Wavefront Split-Fresnel" in wf_shd
    assert "traceShadowTransmittance(" in wf_shw

    # Exposure-aware bloom prefilter
    assert "vec3 exposedHdr = sanitizeHdr(" in post

    # SHaRC early termination + bounce-1 off-screen seeding + stochastic tangent jitter + primary R2 QMC
    pt_src = read_pathtracer_shader_sources()
    rc_hdr = (REPO_ROOT / "shaders" / "include" / "radiance_cache.glsl").read_text(encoding="utf-8")
    assert "void rcCellSlotTagJittered(" in rc_hdr
    assert "rcQueryJittered(" in pt_src
    assert "bool rcEarlyTerminate = false;" in pt_src
    assert "bool rcB1Valid = false;" in pt_src
    assert "sampleGGX_Aniso_VNDF_U2(" in pt_src
    assert "bool rcWantEarly =" in wf_shd

    # Post-denoise Halton(2,3) camera-wide jitter + 1:1 native DLAA + 0.5x Bayer-quad Ray Reconstruction
    taau_src = (REPO_ROOT / "shaders" / "radeon-pathtracer-taau.comp").read_text(encoding="utf-8")
    assert "const bool useCameraWideJitter = useTaau || rrSubpixel;" in vk_src
    assert "initRayRecon(" in vk_src and "ensureRrTargets(" in vk_src
    assert "if (useCameraWideJitter && !sameSurf)" in pt_src
    assert "bool isNativeDlaa = (uPush.srcWidth == uPush.dstWidth) && (uPush.srcHeight == uPush.dstHeight);" in taau_src

    # Neural denoiser modes never eagerly initialize or fall back to CPU OIDN
    assert 'denoiserMode_ == "neural"' in vk_src

    # Hardware Vulkan per-pass GPU timestamp profiler (zero-overhead when disabled)
    capi_h = (REPO_ROOT / "plugins" / "hdRadeonPathTracer" / "radeon_pathtracer_capi.h").read_text(encoding="utf-8")
    capi_cpp = (REPO_ROOT / "plugins" / "hdRadeonPathTracer" / "radeon_pathtracer_capi.cpp").read_text(encoding="utf-8")
    assert "vkCmdWriteTimestamp(" in vk_src
    assert "tsQueryPool_" in vk_src
    assert "rpt_get_pass_timings_json" in capi_h and "rpt_get_pass_timings_json" in capi_cpp
    assert "rpt_set_profile_enabled" in capi_h and "rpt_set_profile_enabled" in capi_cpp

    # High-FPS fast paths: canonical 3x3 SVGF Atrous, 8x8 (64-lane) WMMA tile, atrous-fast & RL-fast preset
    assert "const float kKernel3[2]" in den
    assert "local_size_x = 64" in wmma
    assert "rlFastEnabled_" in vk_src
    assert 'denoiserMode_ == "atrous-fast"' in vk_src
