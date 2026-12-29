# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Contract tests for HdRadeonPathTracer v4 upgrades & expanded sensor/Replicator hooks."""

from __future__ import annotations

import importlib
import os
import sys
import unittest
from pathlib import Path

import numpy as np

from _pathtracer_src import read_hydra_sources, read_vk_engine_sources

REPO_ROOT = Path(__file__).resolve().parents[1]
COMPAT_PY = REPO_ROOT / "compat" / "python"
if str(COMPAT_PY) not in sys.path:
    sys.path.insert(0, str(COMPAT_PY))


class TestHdRadeonPathTracerV4Contracts(unittest.TestCase):
    def test_shader_has_svgf_temporal_cdf_dof_and_bindless_textures(self) -> None:
        pt = "\n".join(
            (REPO_ROOT / "shaders" / rel).read_text(encoding="utf-8")
            for rel in (
                "radeon-pathtracer.comp",
                "include/pt_common.glsl",
                "include/pt_bsdf.glsl",
                "include/pt_material.glsl",
            )
        )
        den = (REPO_ROOT / "shaders" / "radeon-pathtracer-denoise.comp").read_text(encoding="utf-8")

        self.assertIn("GL_EXT_nonuniform_qualifier", pt)
        self.assertIn("uniform sampler2D uTextures[1024]", pt)
        self.assertIn("textureLod(uTextures[nonuniformEXT(tid)]", pt)
        self.assertIn("mat4 prevViewProj;", pt)
        self.assertIn("vec4 dofParams;", pt)
        self.assertIn("buffer LightCdfBuf", pt)
        self.assertIn("sampleLightIndexCdf", pt)
        self.assertIn("sampleConcentricDisk", pt)
        self.assertIn("buffer MomentsBuf", pt)
        self.assertIn("buffer PrevDiffAccumBuf", pt)
        self.assertIn("buffer PrevSpecAccumBuf", pt)

        self.assertIn("buffer MomentsBuf", den)
        self.assertIn("diffStd", den)
        self.assertIn("specStd", den)

    def test_vk_engine_and_delegate_have_curves_points_and_portable_rpath(self) -> None:
        vk = read_vk_engine_sources()
        hd = read_hydra_sources()
        cm = (REPO_ROOT / "plugins" / "hdRadeonPathTracer" / "CMakeLists.txt").read_text(encoding="utf-8")

        self.assertIn("static_assert(sizeof(GpuCameraParams) == 480);", vk)
        self.assertIn("shaderSampledImageArrayNonUniformIndexing", vk)
        self.assertIn("VK_FORMAT_R8G8B8A8_SRGB", vk)
        self.assertIn("VK_FORMAT_R16G16B16A16_SFLOAT", vk)
        self.assertIn("buildLightCdfTable", vk)
        self.assertIn("stageDepthBuf_", vk)

        self.assertIn("class HdRadeonBasisCurves final : public HdBasisCurves", hd)
        self.assertIn("class HdRadeonPoints final : public HdPoints", hd)
        self.assertIn("HdPrimTypeTokens->basisCurves", hd)
        self.assertIn("HdPrimTypeTokens->points", hd)
        self.assertIn("HdCamera::Orthographic", hd)
        self.assertIn("GetFStop()", hd)
        self.assertIn("RawDataForFormat", hd)

        self.assertIn("ISAAC_RADEON_PORTABLE_RPATH", cm)

    def test_ubuntu_pathtracer_docker_builder_and_packager_wiring(self) -> None:
        builder = REPO_ROOT / "scripts" / "build-ubuntu-pathtracer-docker.sh"
        packager = REPO_ROOT / "scripts" / "package-prebuilt-bundle.sh"
        self.assertTrue(builder.is_file())
        self.assertTrue(os.access(builder, os.X_OK))
        self.assertIn("--pathtracer-plugin-dir", packager.read_text(encoding="utf-8"))


class TestExpandedSensorAndReplicatorCompat(unittest.TestCase):
    def test_submodule_and_legacy_sensor_imports(self) -> None:
        import isaac_radeon_sensors as irs

        irs.install_official_sensor_aliases()
        cam_sub = importlib.import_module("isaacsim.sensors.camera.camera")
        rtx_sub = importlib.import_module("isaacsim.sensors.rtx.lidar_rtx")
        legacy = importlib.import_module("omni.isaac.sensor")

        self.assertIs(cam_sub.Camera, irs.RadeonCamera)
        self.assertIs(rtx_sub.LidarRtx, irs.RadeonLidar)
        self.assertIs(legacy.Camera, irs.RadeonCamera)
        self.assertIs(legacy.LidarRtx, irs.RadeonLidar)

    def test_radeon_render_product_and_annotator_registry(self) -> None:
        import isaac_radeon_sensors as irs

        cam = irs.RadeonCamera(
            prim_path="/World/TestCam",
            resolution=(32, 24),
            position=[0.0, 0.0, 1.0],
        )
        # Horizontal quad at z = -2.0 m (3.0 m in front of USD camera looking down -Z from z = 1.0)
        v0 = np.array([[-3.0, -3.0, -2.0], [-3.0, -3.0, -2.0]], dtype=np.float32)
        v1 = np.array([[3.0, -3.0, -2.0], [3.0, 3.0, -2.0]], dtype=np.float32)
        v2 = np.array([[3.0, 3.0, -2.0], [-3.0, 3.0, -2.0]], dtype=np.float32)
        cam._override_triangles = (v0, v1, v2)

        rp = irs.RadeonRenderProduct(cam, resolution=(32, 24))
        self.assertEqual(rp.resolution, (32, 24))
        self.assertIn("RadeonRenderProduct_", rp.path)

        ann = irs.RadeonAnnotatorRegistry.get_annotator("distance_to_image_plane")
        ann.attach([rp])
        depth = ann.get_data()
        self.assertEqual(depth.shape, (24, 32))
        self.assertEqual(depth.dtype, np.float32)
        self.assertTrue(np.isfinite(depth[12, 16]))
        self.assertAlmostEqual(float(depth[12, 16]), 3.0, places=2)
        rp.destroy()

    def test_replicator_meta_finder_opt_in(self) -> None:
        import isaac_radeon_sensors as irs

        prev = os.environ.get("ISAAC_RADEON_REPLICATOR_COMPAT")
        saved_mod = sys.modules.pop("omni.replicator.core", None)
        try:
            os.environ["ISAAC_RADEON_REPLICATOR_COMPAT"] = "1"
            if irs._META_FINDER not in sys.meta_path:
                sys.meta_path.insert(0, irs._META_FINDER)
            rep = importlib.import_module("omni.replicator.core")
            self.assertIs(rep.AnnotatorRegistry, irs.RadeonAnnotatorRegistry)
            self.assertEqual(rep.RADEON_REPLICATOR_BACKEND, "HdRadeonPathTracer-Vulkan")
            self.assertTrue(callable(rep.create.render_product))
            self.assertTrue(callable(rep.orchestrator.step))
        finally:
            sys.modules.pop("omni.replicator.core", None)
            if saved_mod is not None:
                sys.modules["omni.replicator.core"] = saved_mod
            if prev is None:
                os.environ.pop("ISAAC_RADEON_REPLICATOR_COMPAT", None)
            else:
                os.environ["ISAAC_RADEON_REPLICATOR_COMPAT"] = prev


if __name__ == "__main__":
    unittest.main()
