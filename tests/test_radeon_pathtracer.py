# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline & static verification tests for the AMD Radeon Hardware Path Tracer v2
(HdRadeonPathTracer: UV textures, tangent-space normal maps, HDRI DomeLight,
zero-BLAS-rebuild incremental TLAS, A-Trous spatial denoiser), SVG architecture
and benchmark visuals, prebuilt bundle integration, and upstream ZLUDA patches."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from _pathtracer_src import read_hydra_sources, read_vk_engine_sources

ROOT = Path(__file__).resolve().parents[1]


def test_pathtracer_pluginfo_schema() -> None:
    plug_path = ROOT / "plugins" / "hdRadeonPathTracer" / "plugInfo.json"
    data = json.loads(plug_path.read_text(encoding="utf-8"))
    plugins = data["Plugins"]
    assert len(plugins) == 1
    p = plugins[0]
    assert p["Name"] == "hdRadeonPathTracer"
    assert p["LibraryPath"] == "./libhdRadeonPathTracer.so"
    types = p["Info"]["Types"]
    assert "HdRadeonRendererPlugin" in types
    assert "HdRendererPlugin" in types["HdRadeonRendererPlugin"]["bases"]
    assert types["HdRadeonRendererPlugin"]["displayName"] == "Radeon Path Tracer"


def test_pathtracer_shader_compiles_with_glslang() -> None:
    shader = ROOT / "shaders" / "radeon-pathtracer.comp"
    text = "\n".join(
        (ROOT / "shaders" / rel).read_text(encoding="utf-8")
        for rel in (
            "radeon-pathtracer.comp",
            "include/pt_common.glsl",
            "include/pt_bsdf.glsl",
            "include/pt_material.glsl",
            "include/common_structs.glsl",
            "include/pbr_ggx.glsl",
            "include/color_math.glsl",
        )
    )
    assert "#extension GL_EXT_ray_query : require" in text
    assert "sampleGGX_VNDF" in text
    assert "F_Dielectric" in text
    assert "traceShadowTransmittance" in text
    assert "acesToneMap" in text
    assert "sampleTex2D" in text
    assert "hdriParams" in text
    assert "gbufNormalDepth" in text
    assert "evalAreaLightIntersection" in text
    assert "misPowerHeuristic" in text
    assert "G1_GGX" in text
    assert "sampleHdriImportance" in text
    assert "EnvCdfBuf" in text
    assert "TriMaterialsBuf" in text
    assert "DisplayColorsBuf" in text
    assert "applyUvXform" in text
    assert "checkCandidateAlpha" in text
    assert "coneAttenuation" in text
    assert "envToWorldMat" in text
    assert "domeEnvX" in text
    assert "tentFilter" in text
    assert "albBright" in text
    assert "bumpFactor" in text
    assert "isThinWalled" in text
    assert "sampleTex2DMip" in text
    assert "packHalf2x16" in text
    assert "OutIdsBuf" in text
    assert "pixelSpread" in text

    denoise_shader = ROOT / "shaders" / "radeon-pathtracer-denoise.comp"
    denoise_text = denoise_shader.read_text(encoding="utf-8")
    assert "stepSize" in denoise_text
    assert "gbufNormalDepth" in denoise_text
    assert "gbufAlbedo" in denoise_text
    assert "acesToneMap" in denoise_text
    assert "packHalf2x16" in denoise_text

    aa_shader = ROOT / "shaders" / "radeon-pathtracer-aa.comp"
    aa_text = aa_shader.read_text(encoding="utf-8")
    assert "sampleSrgbBilinear" in aa_text
    assert "edgeBlend" in aa_text

    restir_gi_shader = ROOT / "shaders" / "radeon-pathtracer-restir-gi.comp"
    restir_gi_text = restir_gi_shader.read_text(encoding="utf-8")
    assert "computeJacobian" in restir_gi_text
    assert "isVisibleOpaque" in restir_gi_text
    assert "mCanonical" in restir_gi_text
    assert "spatialGiReservoirs" in restir_gi_text

    glslang = shutil.which("glslangValidator")
    if glslang is None:
        pytest.skip("glslangValidator not installed on test runner")
    with tempfile.TemporaryDirectory() as tmp:
        for src, min_sz in (
            (shader, 4096),
            (denoise_shader, 2048),
            (aa_shader, 2048),
            (restir_gi_shader, 2048),
        ):
            out_spv = Path(tmp) / f"{src.name}.spv"
            proc = subprocess.run(
                [glslang, "-V", "--target-env", "vulkan1.2", f"-I{ROOT / 'shaders'}", str(src), "-o", str(out_spv)],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, proc.stdout + proc.stderr
            assert out_spv.stat().st_size > min_sz


def test_pathtracer_v2_engine_and_delegate_features() -> None:
    hdr = read_vk_engine_sources()
    assert "0x1002" in hdr  # AMD vendor preference
    assert "0x747e" not in hdr.lower()  # Must support all RDNA2/3/3.5/4 GPUs, not hardcode RX 7800 XT
    assert "VK_KHR_RAY_QUERY_EXTENSION_NAME" in hdr
    assert "VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME" in hdr
    assert "updateTransformsMaterialsLightsFast" in hdr
    assert "uploadTextures" in hdr
    assert "tlasOnlyUpdates" in hdr
    assert "blasBuilds" in hdr
    assert "static_assert(sizeof(GpuMaterialData) == 352)" in hdr
    assert "extraTexIds[4]" in hdr
    assert "extraParams[4]" in hdr
    assert "curGiReservoirsBuf_" in hdr
    assert "spatialGiReservoirsBuf_" in hdr
    assert "prevGiReservoirsBuf_" in hdr
    assert "giSpatialPipeline_" in hdr
    assert "initRestirGiSpatial" in hdr
    assert "ISAAC_RADEON_PT_RESTIR_GI_SPATIAL" in hdr

    cpp = read_hydra_sources()
    assert "hasStageUsdLuxLight" in cpp
    assert "ISAAC_RADEON_PATHTRACER_RESTIR_GI_SPV" in cpp
    assert "appendEmissiveMeshLights" in hdr
    assert "exportAovBufferFd" in hdr
    assert "ISAAC_RADEON_PT_RESTIR_GI" in hdr
    assert "static_assert(sizeof(GpuInstanceData) == 160)" in hdr
    assert "VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME" in hdr
    assert "ensureStagingBuf" in hdr
    assert "prevModelRow0" in hdr
    assert "curReservoirsBuf_" in hdr
    assert "prevReservoirsBuf_" in hdr
    assert "diffAccumBuf_" in hdr
    assert "specAccumBuf_" in hdr
    assert "emitGbufBuf_" in hdr
    assert "gbufSpecAlbedoBuf_" in hdr
    assert "prevFrameWasTemporal_" in hdr
    assert "willRunOidn(" in hdr
    assert "encodeHalfBits(" in hdr
    assert "(static_cast<uint32_t>(exp) << 10u) + ((mant + 0x00001000u) >> 13u)" in hdr
    assert "hasMatchingLayout" in hdr
    assert "ISAAC_RADEON_PT_RESTIR" in hdr
    assert "ISAAC_RADEON_PT_FXAA" in hdr
    assert "initFxaa" in hdr
    assert "coatParams[4]" in hdr
    assert "anisoParams[4]" in hdr
    assert "sssColorWeight[4]" in hdr
    assert "sheenColorRough[4]" in hdr
    assert "static_assert(sizeof(GpuCameraParams) == 480)" in hdr
    assert "static_assert(sizeof(GpuViewCamera) == 272)" in hdr
    assert "VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR" in hdr
    assert "triMaterialsBuf_" in hdr
    assert "displayColorsBuf_" in hdr
    assert "stageHalfBuf_" in hdr
    assert "outIdsBuf_" in hdr
    assert "stageIdsBuf_" in hdr
    assert "VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT" in hdr

    cpp = read_hydra_sources()
    assert "HioImage::OpenForReading" in cpp
    assert "ComputeTriangulatedFaceVaryingPrimvar" in cpp
    assert "computeGeometryHash" in cpp
    assert "radeon-pathtracer-denoise.comp.spv" in cpp
    assert "HdFormatFloat16Vec4" in cpp
    assert "WriteLinearRgba4" in cpp
    assert "WriteHalfRgba4" in cpp
    assert "WriteVec4" in cpp
    assert "WriteInt32" in cpp
    assert "HdAovTokens->cameraDepth" in cpp
    assert "HdAovTokens->normal" in cpp
    assert "HdAovTokens->primId" in cpp
    assert "HdAovTokens->instanceId" in cpp
    assert "GetGeomSubsets" in cpp
    assert "DecodeFaceIndexFromCoarseFaceParam" in cpp
    assert "UsdTransform2d" in cpp
    assert "hdRadeonPathTracerExportAovFd" in cpp
    assert "cylinderLight" in cpp
    assert 'TfToken("portalLight")' in cpp

    oidn = (ROOT / "plugins" / "hdRadeonPathTracer" / "oidn_denoiser.hpp").read_text(encoding="utf-8")
    assert "ISAAC_RADEON_OIDN_BACKEND" in oidn
    assert "oidnGetNumPhysicalDevices" in oidn
    assert "oidnNewDeviceByID" in oidn
    assert "shapingConeAngle" in cpp
    assert "domeOffset" in cpp
    assert "stageUpAxis" in cpp
    assert "HdRenderTagTokens->guide" in cpp
    assert "enable_emission" in cpp
    assert "ORM_texture" in cpp
    assert "diffuse_tint" in cpp
    assert "bump_factor" in cpp
    assert "thin_walled" in cpp
    assert "HdExtComputationUtils::GetComputedPrimvarValues" in cpp
    assert "HdPrimTypeTokens->extComputation" in cpp
    assert "DirtyComputationPrimvarDesc" in cpp
    assert "kelvinToLinearRgb" in cpp
    assert "HdLightTokens->normalize" in cpp
    assert "HdLightTokens->enableColorTemperature" in cpp
    assert "specular_anisotropy" in cpp
    assert "subsurface_scattering_color" in cpp
    assert "coat_roughness" in cpp
    assert "sheen_roughness" in cpp
    assert "!std::filesystem::exists(path)" not in cpp  # Must allow remote https:///omniverse:// ArResolver URIs
    assert "GlExternalInterop" in cpp
    assert "glImportMemoryFdEXT" in cpp
    assert "glBufferStorageMemEXT" in cpp
    assert "GetResource(" in cpp
    assert "SetDrivers(" in cpp
    assert "HgiTokens->renderDriver" in cpp
    assert "ISAAC_RADEON_PT_ZEROCOPY" in cpp
    assert "ISAAC_RADEON_PT_QUALITY" in cpp
    assert "qualityPreset" in cpp
    assert "UploadHalfRgba4ToGpu" in cpp

    glsl = "\n".join(
        (ROOT / "shaders" / rel).read_text(encoding="utf-8")
        for rel in (
            "radeon-pathtracer.comp",
            "include/pt_common.glsl",
            "include/pt_bsdf.glsl",
            "include/pt_material.glsl",
            "include/common_structs.glsl",
            "include/pbr_ggx.glsl",
            "include/color_math.glsl",
        )
    )
    assert "D_GGX_Aniso" in glsl
    assert "G1_GGX_Aniso" in glsl
    assert "sampleGGX_Aniso_VNDF" in glsl
    assert "D_Charlie" in glsl
    assert "sssColorWeight" in glsl
    assert "coatParams" in glsl
    assert "prevModelRow0" in glsl
    assert "evalDirectLightingReSTIR" in glsl
    assert "evalCookTorranceBRDFSplit" in glsl
    assert "computeExpectedPrevZ" in glsl
    assert "diffAccum" in glsl
    assert "specAccum" in glsl
    assert "emitGbuf" in glsl
    assert "gbufSpecAlbedo" in glsl
    assert "virtualPos" in glsl
    assert "specParallax" in glsl
    assert "prevReservoirs" in glsl
    assert "curReservoirs" in glsl
    assert "temporalSeq" in glsl
    denoise_glsl = (ROOT / "shaders" / "radeon-pathtracer-denoise.comp").read_text(encoding="utf-8")
    assert "computeDemodFactor" in denoise_glsl
    assert "dzPlane" in denoise_glsl
    assert "maxSpecFilterStep" in denoise_glsl
    assert "gbufSpecAlbedo" in denoise_glsl
    assert "emitGbuf" in denoise_glsl
    assert (ROOT / "scripts" / "probe-radeon-pathtracer-v5-restir.py").exists()

    ext_py = (
        ROOT
        / "extensions"
        / "isaac.radeon.stage.autoroute"
        / "isaac_radeon_stage_autoroute"
        / "extension.py"
    ).read_text(encoding="utf-8")
    assert "_FsdUsdSkelBridge" in ext_py
    assert "ComputeSkinnedPoints" in ext_py
    assert "_normalize_storm_photometric_lights" in ext_py
    assert "_activate_pathtracer_async" in ext_py

    oidn_hdr = (ROOT / "plugins" / "hdRadeonPathTracer" / "oidn_denoiser.hpp").read_text(encoding="utf-8")
    assert "libOpenImageDenoise.so.2" in oidn_hdr
    assert "selfTestDevice" in oidn_hdr
    assert '"cleanAux", false' in oidn_hdr

    pkg_sh = (ROOT / "scripts" / "package-prebuilt-bundle.sh").read_text(encoding="utf-8")
    assert "libhdRadeonPathTracer.so" in pkg_sh
    assert "radeon-pathtracer-denoise.comp.spv" in pkg_sh

    setup_sh = (ROOT / "scripts" / "setup-radeon-env.sh").read_text(encoding="utf-8")
    assert "--with-pathtracer" in setup_sh
    assert "hd_radeon_pathtracer_built" in setup_sh


def test_launcher_and_env_wire_pathtracer_plugin() -> None:
    env_sh = (ROOT / "scripts" / "radeon-compat-env.sh").read_text(encoding="utf-8")
    assert "PXR_PLUGINPATH_NAME" in env_sh
    assert "libhdRadeonPathTracer.so" in env_sh

    isaac_sh = (ROOT / "isaac-sim.sh").read_text(encoding="utf-8")
    assert "--radeon-pathtracer" in isaac_sh
    assert "HdRadeonRendererPlugin" in isaac_sh
    assert "ensure-hd-radeon-pathtracer.sh" in isaac_sh

    build_sh = ROOT / "scripts" / "ensure-hd-radeon-pathtracer.sh"
    assert build_sh.exists()
    assert build_sh.stat().st_mode & 0o111


def test_showcase_assets_and_readme_links_valid() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "docs/ZLUDA_UPSTREAM_PATCHES.md" in readme
    assert "api-coverage-map.svg" not in readme
    assert "benchmarks-rx7800xt.svg" not in readme

    for png_name in (
        "radeon-pathtracer-studio-rx7800xt.png",
        "radeon-pathtracer-robot-rx7800xt.png",
        "radeon-pathtracer-v2-textured-hdri-rx7800xt.png",
        "radeon-pathtracer-v2-denoised-2spp.png",
        "radeon-pathtracer-v3-turtlebot3-lime-rx7800xt.png",
        "radeon-pathtracer-mdl-advanced-rx7800xt.png",
        "radeon-pathtracer-v5-warehouse-24lights-2spp.png",
        "radeon-pathtracer-v72-materialx-udim-rx7800xt.png",
        "isaaclab-radeon-pathtracer-renderer-rx7800xt.png",
    ):
        png_path = ROOT / "docs" / "assets" / png_name
        assert png_path.exists(), f"Missing {png_path}"
        raw = png_path.read_bytes()
        assert raw[:8] == b"\x89PNG\r\n\x1a\n"
        assert len(raw) > 25_000


def test_zluda_upstream_nine_patch_series_complete() -> None:
    patch_dir = ROOT / "compat" / "zluda-upstream-patches"
    patches = sorted(p.name for p in patch_dir.glob("00*.patch"))
    assert len(patches) == 13
    assert "0012-zluda-guard-graph-auto-free-on-launch-race.patch" in patches
    assert "0013-llvm-zluda-support-cargo-1.100-out-dir-layout.patch" in patches
    assert (patch_dir / "README.md").exists()
    zluda_doc = (ROOT / "docs" / "ZLUDA_UPSTREAM_PATCHES.md").read_text(encoding="utf-8")
    for name in patches:
        assert name in zluda_doc
    assert (ROOT / "tools" / "zluda-vulkan-external-interop-probe.c").exists()
    probe_sh = ROOT / "scripts" / "probe-zluda-vulkan-external-interop.sh"
    assert probe_sh.exists()
    assert probe_sh.stat().st_mode & 0o111
    assert (ROOT / "scripts" / "probe-zluda-physx-tensors.py").exists()
    assert (ROOT / "scripts" / "probe-radeon-pathtracer-aovs.py").exists()
    assert (ROOT / "scripts" / "probe-radeon-pathtracer-mdl-advanced.py").exists()
    assert (ROOT / "scripts" / "probe-radeon-pathtracer-multicam-zerocopy-rl.py").exists()
    assert (ROOT / "scripts" / "probe-physx-mesh-manipulation-rl.py").exists()

    master_dir = ROOT / "compat" / "zluda-upstream-master-prs"
    master_patches = sorted(p.name for p in master_dir.glob("00*.patch"))
    assert len(master_patches) >= 11
    assert "0007-zluda-implement-launch-host-func-and-async-2d-3d-memcpy.patch" in master_patches
    assert "0008-zluda-implement-mipmapped-arrays-and-external-memory-interop.patch" in master_patches
    assert "0009-zluda-implement-external-semaphore-interop.patch" in master_patches
    assert "0010-zluda-implement-graph-mem-alloc-free-and-capture-deps.patch" in master_patches
    assert "0011-zluda-implement-external-event-graph-capture-nodes.patch" in master_patches
    p7 = (master_dir / "0007-zluda-implement-launch-host-func-and-async-2d-3d-memcpy.patch").read_text(encoding="utf-8")
    p8 = (master_dir / "0008-zluda-implement-mipmapped-arrays-and-external-memory-interop.patch").read_text(encoding="utf-8")
    p9 = (master_dir / "0009-zluda-implement-external-semaphore-interop.patch").read_text(encoding="utf-8")
    p10 = (master_dir / "0010-zluda-implement-graph-mem-alloc-free-and-capture-deps.patch").read_text(encoding="utf-8")
    p11 = (master_dir / "0011-zluda-implement-external-event-graph-capture-nodes.patch").read_text(encoding="utf-8")
    assert "launch_host_func_ordered_and_ptsz" in p7
    assert "memcpy_2d_and_3d_async_roundtrip" in p7
    assert "mipmapped_array_create_get_level_copy_and_destroy" in p8
    assert "external_memory_attribute_and_validation" in p8
    assert "dlsym" not in p8
    assert "external_semaphore_validation_and_zero_count" in p9
    assert "dlsym" not in p9
    assert "graph_mem_alloc_free_capture_deps_and_auto_free_replay" in p10
    assert "AUTO_FREE_SYNC_EXECS" in p10
    assert "cuGraphAddMemAllocNode" in p10
    assert "cuStreamUpdateCaptureDependencies_v2" in p10
    assert "dlsym" not in p10
    assert "external_event_graph_capture_fork_join_and_replay" in p11
    assert "add_external_graph_node" in p11
    assert "hipGraphAddEventRecordNode" in p11
    assert "hipGraphAddEventWaitNode" in p11
    assert "dlsym" not in p11
    assert (master_dir / "README.md").exists()


def test_radeon_pathtracer_tensor_bridge_contract() -> None:
    from compat.radeon_pathtracer_tensor_bridge import AOV_SPECS, _CudaArrayView

    assert set(AOV_SPECS.keys()) == {"color", "depth", "normal", "albedo", "ids"}
    assert AOV_SPECS["color"] == ((4,), "<f2", 8)
    assert AOV_SPECS["depth"] == ((), "<f4", 4)
    assert AOV_SPECS["normal"] == ((4,), "<f4", 16)
    assert AOV_SPECS["albedo"] == ((4,), "<f4", 16)
    assert AOV_SPECS["ids"] == ((2,), "<i4", 8)

    view = _CudaArrayView(ptr=0x1000, shape=(240, 320, 4), typestr="<f2", owner=object())
    cai = view.__cuda_array_interface__
    assert cai["shape"] == (240, 320, 4)
    assert cai["typestr"] == "<f2"
    assert cai["data"] == (0x1000, False)
    assert cai["version"] == 3
    assert cai["strides"] is None


def test_isaaclab_radeon_sitecustomize_hooks(monkeypatch) -> None:
    import importlib.util
    import sys
    import types

    for env_key in (
        "ISAAC_RADEON_MJWARP_GRAPH_CONDITIONAL",
        "ISAAC_RADEON_RENDERER",
        "ISAAC_RADEON_PT_SPP",
        "ISAAC_RADEON_PT_BOUNCES",
        "ISAAC_RADEON_PT_DENOISE",
        "ISAAC_RADEON_PT_RENDER_SCALE",
    ):
        monkeypatch.delenv(env_key, raising=False)

    sc_path = ROOT / "compat" / "isaaclab-radeon-site" / "sitecustomize.py"
    spec = importlib.util.spec_from_file_location("_test_isaaclab_sitecustomize", sc_path)
    assert spec is not None and spec.loader is not None
    sc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sc)

    # 1. mujoco_warp put_model hook forces graph_conditional = False
    fake_io = types.SimpleNamespace()

    def _orig_put_model(m):
        return types.SimpleNamespace(opt=types.SimpleNamespace(graph_conditional=True))

    fake_io.put_model = _orig_put_model
    sc._patch_mujoco_warp_io(fake_io)
    out_model = fake_io.put_model("dummy")
    assert out_model.opt.graph_conditional is False

    # 2. backend_utils get_default_renderer_cfg hook falls back to NewtonWarpRendererCfg
    class _FakeNewtonRendererCfg:
        pass

    fake_newton_mod = types.ModuleType("isaaclab_newton.renderers")
    fake_newton_mod.NewtonWarpRendererCfg = _FakeNewtonRendererCfg  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "isaaclab_newton.renderers", fake_newton_mod)
    monkeypatch.setenv("ISAAC_RADEON_CAMERA_FALLBACK", "1")

    fake_bu = types.SimpleNamespace(get_default_renderer_cfg=lambda: "rtx_default")
    sc._patch_backend_utils(fake_bu)
    assert isinstance(fake_bu.get_default_renderer_cfg(), _FakeNewtonRendererCfg)

    monkeypatch.setenv("ISAAC_RADEON_CAMERA_FALLBACK", "0")
    assert fake_bu.get_default_renderer_cfg() == "rtx_default"

    # 3. ISAAC_RADEON_RENDERER=pathtracer routes both backend_utils and MultiBackendRendererCfg
    class _FakeRadeonPtCfg:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    fake_pt_mod = types.ModuleType("compat.isaaclab_radeon_renderer")
    fake_pt_mod.RadeonPathTracerRendererCfg = _FakeRadeonPtCfg  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "compat.isaaclab_radeon_renderer", fake_pt_mod)
    monkeypatch.setenv("ISAAC_RADEON_CAMERA_FALLBACK", "1")
    monkeypatch.setenv("ISAAC_RADEON_RENDERER", "pathtracer")
    monkeypatch.setenv("ISAAC_RADEON_PT_SPP", "4")
    monkeypatch.setenv("ISAAC_RADEON_PT_BOUNCES", "6")
    monkeypatch.setenv("ISAAC_RADEON_PT_DENOISE", "1")

    pt_cfg = fake_bu.get_default_renderer_cfg()
    assert isinstance(pt_cfg, _FakeRadeonPtCfg)
    assert pt_cfg.kwargs == {"samples_per_frame": 4, "max_bounces": 6, "enable_denoise": True}

    class _FakeMultiBackend:
        def __init__(self):
            self.default = "newton_default"

    fake_presets = types.SimpleNamespace(MultiBackendRendererCfg=_FakeMultiBackend)
    sc._patch_task_presets(fake_presets)
    inst = fake_presets.MultiBackendRendererCfg()
    assert isinstance(inst.default, _FakeRadeonPtCfg)

    monkeypatch.setenv("ISAAC_RADEON_RENDERER", "newton")
    inst2 = fake_presets.MultiBackendRendererCfg()
    assert inst2.default == "newton_default"


def test_pathtracer_v72_materialx_udim_pingpong_and_capi() -> None:
    hdr = read_vk_engine_sources()
    assert "uv1Buf_" in hdr
    assert "udimTableBuf_" in hdr
    assert "uploadUdimTable(" in hdr
    assert "updateInstanceTransforms(" in hdr
    assert "std::array<VkDescriptorSet, 2> descriptorSets_" in hdr
    assert "std::array<VkDescriptorSet, 2> giSpatialSets_" in hdr
    assert "std::array<VkDescriptorSet, 4> denoiseSets_" in hdr
    assert "temporalParity_" in hdr

    glsl = "\n".join(
        (ROOT / "shaders" / rel).read_text(encoding="utf-8")
        for rel in (
            "radeon-pathtracer.comp",
            "include/pt_material.glsl",
        )
    )
    assert "Uv1Buf" in glsl
    assert "UdimTableBuf" in glsl
    assert "resolveTexId(" in glsl
    assert "sampleSlotTexMip(" in glsl

    denoise_glsl = (ROOT / "shaders" / "radeon-pathtracer-denoise.comp").read_text(encoding="utf-8")
    assert "hasDiffuseEnergy" in denoise_glsl
    assert "runSpecFilter" in denoise_glsl

    cpp = read_hydra_sources()
    assert "<UDIM>" in cpp
    assert "ND_tiledimage" in cpp
    assert "ND_place2d" in cpp
    assert "ND_texcoord" in cpp
    assert "ND_normalmap" in cpp
    assert "ND_separate" in cpp
    assert "ND_multiply" in cpp
    assert '"st1"' in cpp and '"st_1"' in cpp and "GetPrimvarDescriptors(" in cpp

    oidn = (ROOT / "plugins" / "hdRadeonPathTracer" / "oidn_denoiser.hpp").read_text(encoding="utf-8")
    assert "ISAAC_RADEON_OIDN_QUALITY" in oidn
    assert "maxRunDelta" in oidn

    capi = (ROOT / "plugins" / "hdRadeonPathTracer" / "radeon_pathtracer_capi.cpp").read_text(encoding="utf-8")
    for sym in (
        "rpt_create",
        "rpt_destroy",
        "rpt_upload_textures",
        "rpt_upload_udim_table",
        "rpt_upload_scene",
        "rpt_update_transforms",
        "rpt_reset_accumulation",
        "rpt_render_frame",
        "rpt_export_aov_fd",
        "rpt_get_stats",
    ):
        assert sym in capi

    cmake = (ROOT / "plugins" / "hdRadeonPathTracer" / "CMakeLists.txt").read_text(encoding="utf-8")
    assert "radeon_pathtracer_engine" in cmake
    pkg_sh = (ROOT / "scripts" / "package-prebuilt-bundle.sh").read_text(encoding="utf-8")
    assert "libradeon_pathtracer_engine.so" in pkg_sh
    assert (ROOT / "scripts" / "probe-radeon-pathtracer-v72-materialx-udim-1080p.py").exists()
    assert (ROOT / "scripts" / "probe-isaaclab-radeon-pathtracer-renderer.py").exists()


def test_isaaclab_radeon_renderer_math_and_primitives() -> None:
    import numpy as np

    from compat.isaaclab_radeon_renderer import (
        RptLightDesc,
        RptMaterialDesc,
        RptMeshDesc,
        _build_capsule,
        _build_cone,
        _build_cylinder,
        _build_unit_box,
        _build_unit_plane,
        _build_unit_sphere,
        build_camera_matrices_glsl,
    )

    # Struct definitions match C ABI
    assert RptMeshDesc._fields_[0][0] == "geometry_key"
    assert RptMaterialDesc._fields_[0][0] == "albedo"
    assert RptLightDesc._fields_[0][0] == "pos_dir"

    # Primitive builders emit valid geometry with unit normals and in-bounds triangle indices
    for pos, nrm, uvs, idx in (
        _build_unit_box(),
        _build_unit_plane(),
        _build_unit_sphere(),
        _build_cylinder(0.25, 0.5),
        _build_capsule(0.2, 0.4),
        _build_cone(0.3, 0.6),
    ):
        assert pos.ndim == 2 and pos.shape[1] == 3 and len(pos) >= 4
        assert nrm.shape == pos.shape
        assert uvs.shape == (len(pos), 2)
        assert idx.ndim == 1 and len(idx) % 3 == 0 and int(idx.max()) < len(pos)
        n_lens = np.linalg.norm(nrm, axis=-1)
        assert np.allclose(n_lens, 1.0, atol=1e-4)

    # Camera math: identity world quat (+X forward, +Z up) at (-5, 0, 2) maps center pixel to +X
    w, h = 160, 120
    K = np.array([[100.0, 0.0, 80.0], [0.0, 100.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    inv_v16, inv_p16, vp16 = build_camera_matrices_glsl(
        np.array([-5.0, 0.0, 2.0], dtype=np.float32),
        np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        K,
        w,
        h,
    )
    inv_v = inv_v16.reshape(4, 4).T
    inv_p = inv_p16.reshape(4, 4).T
    vp = vp16.reshape(4, 4).T

    # Unproject center pixel (ndc = 0, 0)
    p_near = inv_p @ np.array([0.0, 0.0, -1.0, 1.0])
    p_mid = inv_p @ np.array([0.0, 0.0, 0.0, 1.0])
    v_dir = (p_mid[:3] / p_mid[3]) - (p_near[:3] / p_near[3])
    v_dir /= np.linalg.norm(v_dir)
    w_dir = inv_v[:3, :3] @ v_dir
    assert np.allclose(w_dir, [1.0, 0.0, 0.0], atol=1e-4), w_dir

    # World point (0, 0, 2) directly 5m in front of camera projects to ndc (0, 0)
    clip = vp @ np.array([0.0, 0.0, 2.0, 1.0])
    ndc = clip[:3] / clip[3]
    assert abs(ndc[0]) < 1e-4 and abs(ndc[1]) < 1e-4 and -1.0 < ndc[2] < 1.0


def test_pathtracer_multiview_atlas_batching_and_tile_isolation() -> None:
    import numpy as np

    from compat.isaaclab_radeon_renderer import (
        build_camera_matrices_glsl,
        build_camera_matrices_glsl_batch,
    )

    hdr = read_vk_engine_sources()
    assert "struct GpuViewCamera" in hdr
    assert "renderMultiViewPass(" in hdr
    assert "viewCamerasBuf_" in hdr
    assert "tileParams[4]" in hdr

    capi = (ROOT / "plugins" / "hdRadeonPathTracer" / "radeon_pathtracer_capi.cpp").read_text(encoding="utf-8")
    assert "rpt_render_batch(" in capi

    pt_glsl = (ROOT / "shaders" / "radeon-pathtracer.comp").read_text(encoding="utf-8")
    assert "ViewCamerasBuf" in pt_glsl
    assert "uCam.tileParams" in pt_glsl

    for shader_name in (
        "radeon-pathtracer-denoise.comp",
        "radeon-pathtracer-restir-gi.comp",
        "radeon-pathtracer-aa.comp",
    ):
        src = (ROOT / "shaders" / shader_name).read_text(encoding="utf-8")
        assert "uint tileW;" in src, shader_name
        assert "uint tileH;" in src, shader_name

    # Vectorized multi-view camera math matches scalar builder bit-closely across heterogeneous views.
    n = 7
    rng = np.random.default_rng(42)
    positions = rng.uniform(-10.0, 10.0, size=(n, 3)).astype(np.float32)
    quats = rng.normal(size=(n, 4)).astype(np.float32)
    quats /= np.linalg.norm(quats, axis=-1, keepdims=True)
    intrinsics = np.stack(
        [
            np.array([[90.0 + i * 5.0, 0.0, 64.0], [0.0, 95.0 + i * 3.0, 64.0], [0.0, 0.0, 1.0]], dtype=np.float32)
            for i in range(n)
        ],
        axis=0,
    )
    iv_b, ip_b, vp_b = build_camera_matrices_glsl_batch(positions, quats, intrinsics, 128, 128, near=0.05, far=200.0)
    assert iv_b.shape == (n, 16) and ip_b.shape == (n, 16) and vp_b.shape == (n, 16)
    for i in range(n):
        iv_s, ip_s, vp_s = build_camera_matrices_glsl(positions[i], quats[i], intrinsics[i], 128, 128, near=0.05, far=200.0)
        assert np.allclose(iv_b[i], iv_s, atol=1e-5)
        assert np.allclose(ip_b[i], ip_s, atol=1e-5)
        assert np.allclose(vp_b[i], vp_s, atol=1e-5)


def test_docker_overlay_workflow_has_concurrency_guard() -> None:
    wf = (ROOT / ".github" / "workflows" / "docker-overlay.yml").read_text(encoding="utf-8")
    assert "concurrency:" in wf
    assert "cancel-in-progress: true" in wf


def test_pathtracer_pointinstancer_thread_safety_and_inplace_tlas() -> None:
    hdr = read_vk_engine_sources()
    assert "rebuildTlasInPlace(" in hdr
    assert "triMatDirty" in hdr
    assert "dcDirty" in hdr
    assert "lastMaterialId" in hdr

    capi = (ROOT / "plugins" / "hdRadeonPathTracer" / "radeon_pathtracer_capi.cpp").read_text(encoding="utf-8")
    assert "seenGeomKeys" in capi

    cpp = read_hydra_sources()
    assert "populatedGeomKeys" in cpp
    assert "ComputeInstanceTransforms(SdfPath const& prototypeId) const" in cpp
    assert "translations.cdata()" in cpp
    assert "VtQuathArray" in cpp
    assert "GetParentId()" in cpp


def test_isaaclab_v31_compat_and_v81_renderer_overrides(tmp_path, monkeypatch) -> None:
    import importlib
    import importlib.util
    import os
    import sys
    import types

    # 1. _engine_env_overrides sets and cleanly restores v8.1 engine env vars (even on exception)
    mod = importlib.import_module("compat.isaaclab_radeon_renderer")
    monkeypatch.setenv("ISAAC_RADEON_PT_DENOISER", "atrous")
    monkeypatch.delenv("ISAAC_RADEON_PT_UPSCALER", raising=False)
    monkeypatch.delenv("ISAAC_RADEON_PT_WAVEFRONT", raising=False)
    monkeypatch.delenv("ISAAC_RADEON_PT_RADIANCE_CACHE", raising=False)
    fake_cfg = types.SimpleNamespace(
        denoiser_mode="neural-wmma",
        upscaler="taau",
        wavefront="1",
        radiance_cache="on",
    )
    with mod._engine_env_overrides(fake_cfg):
        assert os.environ["ISAAC_RADEON_PT_DENOISER"] == "neural-wmma"
        assert os.environ["ISAAC_RADEON_PT_UPSCALER"] == "taau"
        assert os.environ["ISAAC_RADEON_PT_WAVEFRONT"] == "1"
        assert os.environ["ISAAC_RADEON_PT_RADIANCE_CACHE"] == "on"
    assert os.environ["ISAAC_RADEON_PT_DENOISER"] == "atrous"
    assert "ISAAC_RADEON_PT_UPSCALER" not in os.environ
    assert "ISAAC_RADEON_PT_WAVEFRONT" not in os.environ
    assert "ISAAC_RADEON_PT_RADIANCE_CACHE" not in os.environ

    # 2. RadeonPathTracerRenderer.__init__ accepts Isaac Lab v3.1.0's keyword-only `sim=` and stores `_sim`
    src = (ROOT / "compat" / "isaaclab_radeon_renderer.py").read_text(encoding="utf-8")
    assert "def __init__(self, cfg: RadeonPathTracerRendererCfg, *, sim: Any = None) -> None:" in src
    assert "self._sim: Any = sim_ctx" in src
    assert "is_graphable: ClassVar[bool] = False" in src

    # 3. isaac_radeon_lab_frames covers both v3.0.0 (isaaclab_physx) and v3.1.0 (isaaclab_isaacsim)
    frames_mod = importlib.import_module("compat.python.isaac_radeon_lab_frames")
    assert "isaaclab_physx.sim.views.fabric_frame_view" in frames_mod._TARGETS
    assert "isaaclab_isaacsim.sim.views.fabric_frame_view" in frames_mod._TARGETS

    # 4. sitecustomize._patch_task_presets redirects v3.1.0's `newton_optix` on AMD Radeon
    sc_path = ROOT / "compat" / "isaaclab-radeon-site" / "sitecustomize.py"
    spec = importlib.util.spec_from_file_location("_test_isaaclab_sitecustomize_v31", sc_path)
    assert spec is not None and spec.loader is not None
    sc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sc)

    class _FakeNewtonWarpCfg:
        pass

    class _FakeRadeonPtCfg:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    fake_newton_mod = types.ModuleType("isaaclab_newton.renderers")
    fake_newton_mod.NewtonWarpRendererCfg = _FakeNewtonWarpCfg  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "isaaclab_newton.renderers", fake_newton_mod)
    fake_pt_mod = types.ModuleType("compat.isaaclab_radeon_renderer")
    fake_pt_mod.RadeonPathTracerRendererCfg = _FakeRadeonPtCfg  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "compat.isaaclab_radeon_renderer", fake_pt_mod)

    class _FakeMultiBackendV31:
        def __init__(self):
            self.default = "newton_default"
            self.newton_optix = "optix_cfg"

    fake_presets = types.SimpleNamespace(MultiBackendRendererCfg=_FakeMultiBackendV31)
    sc._patch_task_presets(fake_presets)

    monkeypatch.setenv("ISAAC_RADEON_CAMERA_FALLBACK", "1")
    monkeypatch.setenv("ISAAC_RADEON_RENDERER", "pathtracer")
    inst_pt = fake_presets.MultiBackendRendererCfg()
    assert isinstance(inst_pt.default, _FakeRadeonPtCfg)
    assert isinstance(inst_pt.newton_optix, _FakeRadeonPtCfg)

    monkeypatch.setenv("ISAAC_RADEON_RENDERER", "newton")
    inst_nw = fake_presets.MultiBackendRendererCfg()
    assert inst_nw.default == "newton_default"
    assert isinstance(inst_nw.newton_optix, _FakeNewtonWarpCfg)

    monkeypatch.setenv("ISAAC_RADEON_CAMERA_FALLBACK", "0")
    inst_off = fake_presets.MultiBackendRendererCfg()
    assert inst_off.newton_optix == "optix_cfg"

    # 5. sitecustomize._patch_warp_config and _patch_warp_build handle Warp 1.20+ (CUDA 13.4 > Driver 13.0)
    fake_wp_cfg = types.SimpleNamespace(cuda_output=None)
    sc._patch_warp_config(fake_wp_cfg)
    assert fake_wp_cfg.cuda_output == "ptx"

    ptx_file = tmp_path / "kernel.ptx"
    ptx_file.write_text(".version 9.4\n.target sm_88\n", encoding="utf-8")

    orig_calls: list[str] = []

    def _fake_orig_load(path, device):
        orig_calls.append(path)
        return 0xDEADBEEF

    fake_build = types.SimpleNamespace(load_cuda=_fake_orig_load)
    fake_cu_calls: list[tuple[int, bytes]] = []

    class _FakeLibCuda:
        def __init__(self):
            def _ctx_set(ctx):
                return 0

            def _mod_load(mod_ref, ptx_c):
                fake_cu_calls.append((1, ptx_c.value))
                mod_ref._obj.value = 0xCAFEBABE
                return 0

            self.cuCtxSetCurrent = _ctx_set
            self.cuModuleLoadData = _mod_load

    import ctypes as _ct

    monkeypatch.setattr(_ct, "CDLL", lambda name: _FakeLibCuda())
    sc._patch_warp_build(fake_build)

    # Toolkit 13.4 > Driver 13.0 -> bypasses nvPTXCompiler via direct cuModuleLoadData
    dev_newer = types.SimpleNamespace(
        is_cuda=True,
        context=0x1111,
        runtime=types.SimpleNamespace(toolkit_version=13040, driver_version=13000),
    )
    monkeypatch.setenv("ISAAC_RADEON_WARP_PTX_DIRECT", "1")
    assert fake_build.load_cuda(str(ptx_file), dev_newer) == 0xCAFEBABE
    assert len(fake_cu_calls) == 1 and b".version 9.4" in fake_cu_calls[0][1]
    assert orig_calls == []

    # Toolkit <= Driver -> delegates to orig_load_cuda
    dev_same = types.SimpleNamespace(
        is_cuda=True,
        context=0x1111,
        runtime=types.SimpleNamespace(toolkit_version=13000, driver_version=13000),
    )
    assert fake_build.load_cuda(str(ptx_file), dev_same) == 0xDEADBEEF
    assert orig_calls == [str(ptx_file)]

    # Opt-out env -> delegates to orig_load_cuda even when toolkit > driver
    monkeypatch.setenv("ISAAC_RADEON_WARP_PTX_DIRECT", "0")
    assert fake_build.load_cuda(str(ptx_file), dev_newer) == 0xDEADBEEF
    assert len(orig_calls) == 2

