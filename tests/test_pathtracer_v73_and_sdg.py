# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline contract tests for HdRadeonPathTracer v7.3, Kitless Renderer v2,
AMD-native Replicator SDG annotator compat layer, multi-gen Radeon auto-tuning,
and CI regression receipt guard.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from compat.radeon_replicator_annotators import (
    BACKEND_ID,
    BBOX_2D_DTYPE,
    BBOX_3D_DTYPE,
    RadeonPrimAnnotation,
    RadeonReplicatorAnnotatorAdapter,
)


def _load_receipt_guard():
    spec = importlib.util.spec_from_file_location(
        "check_regression_receipt", REPO_ROOT / "scripts" / "check-regression-receipt.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


class TestReplicatorAnnotatorAdapter(unittest.TestCase):
    def test_all_eight_annotators_shapes_dtypes_and_backend(self) -> None:
        h, w = 32, 48
        color = np.full((h, w, 4), 0.5, dtype=np.float32)
        nd = np.zeros((h, w, 4), dtype=np.float32)
        nd[..., 2] = 1.0
        nd[..., 3] = 99999.0  # background miss
        ids = np.full((h, w, 2), -1, dtype=np.int32)

        # Prim 0 rectangle at y=[4..14], x=[6..18]
        ids[4:15, 6:19, 0] = 0
        nd[4:15, 6:19, 3] = 3.0
        # Prim 1 rectangle at y=[16..27], x=[24..39]
        ids[16:28, 24:40, 0] = 1
        nd[16:28, 24:40, 3] = 2.0

        adapter = RadeonReplicatorAnnotatorAdapter(
            [
                RadeonPrimAnnotation(0, "/World/CubeA", "cube", 10, (-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)),
                RadeonPrimAnnotation(1, "/World/Robot", "robot", 20, (-0.2, -0.2, 0.0), (0.2, 0.2, 1.0)),
            ]
        )
        out = adapter.get_annotators(color_aov=color, normal_depth_aov=nd, ids_aov=ids)

        self.assertEqual(set(out.keys()), set(RadeonReplicatorAnnotatorAdapter.SUPPORTED_ANNOTATORS))
        self.assertEqual(out["rgb"]["data"].shape, (h, w, 4))
        self.assertEqual(out["rgb"]["data"].dtype, np.uint8)
        self.assertEqual(out["rgb"]["info"]["backend"], BACKEND_ID)

        self.assertEqual(out["distance_to_camera"]["data"].shape, (h, w))
        self.assertAlmostEqual(float(out["distance_to_camera"]["data"][0, 0]), 0.0)
        self.assertAlmostEqual(float(out["distance_to_camera"]["data"][10, 10]), 3.0)
        self.assertLess(
            float(out["distance_to_image_plane"]["data"][10, 10]),
            float(out["distance_to_camera"]["data"][10, 10]) + 1e-6,
        )

        self.assertEqual(out["normals"]["data"].shape, (h, w, 4))
        self.assertEqual(float(out["normals"]["data"][0, 0, 3]), 0.0)
        self.assertEqual(float(out["normals"]["data"][10, 10, 3]), 1.0)

        inst = out["instance_id_segmentation"]
        self.assertEqual(int(inst["data"][0, 0]), 0)
        self.assertEqual(int(inst["data"][10, 10]), 1)
        self.assertEqual(inst["info"]["idToLabels"]["1"], "/World/CubeA")

        sem = out["semantic_segmentation"]
        self.assertEqual(int(sem["data"][10, 10]), 10)
        self.assertEqual(int(sem["data"][20, 30]), 20)
        self.assertEqual(sem["info"]["idToLabels"]["20"]["class"], "robot")

        bb2d = out["bounding_box_2d_tight"]["data"]
        self.assertEqual(bb2d.dtype, BBOX_2D_DTYPE)
        self.assertEqual(len(bb2d), 2)
        self.assertEqual((int(bb2d[0]["x_min"]), int(bb2d[0]["y_min"]), int(bb2d[0]["x_max"]), int(bb2d[0]["y_max"])), (6, 4, 18, 14))
        self.assertAlmostEqual(float(bb2d[0]["occlusionRatio"]), 0.0, places=5)

        bb3d = out["bounding_box_3d"]["data"]
        self.assertEqual(bb3d.dtype, BBOX_3D_DTYPE)
        self.assertEqual(len(bb3d), 2)

    def test_unknown_annotator_raises(self) -> None:
        adapter = RadeonReplicatorAnnotatorAdapter()
        with self.assertRaises(ValueError):
            adapter.get_annotators(annotators=["fake_rtx_annotator"])


class TestRegressionReceiptGuard(unittest.TestCase):
    def test_validate_receipt_pass_and_failure_modes(self) -> None:
        mod = _load_receipt_guard()
        baseline = json.loads((REPO_ROOT / "ci" / "rx7800xt-regression-baseline.json").read_text(encoding="utf-8"))
        good = {
            "status": "PASS",
            "git_sha": "abcdef1",
            "profile": "offline",
            "passed": 4,
            "failed": 0,
            "skipped": 0,
            "total_s": 12,
            "gates": [
                {"name": g, "status": "PASS", "rc": 0, "duration_s": 3, "marker_matched": True}
                for g in ("static-audit", "pytest", "zluda-patches", "doctor-json")
            ],
        }
        ok, errs = mod.validate_receipt(good, expected_sha="abcdef1", expected_profile="offline", baseline=baseline)
        self.assertTrue(ok, errs)

        ok_sha, _ = mod.validate_receipt(good, expected_sha="9999999", baseline=baseline)
        self.assertFalse(ok_sha)

        slow = json.loads(json.dumps(good))
        slow["gates"][0]["duration_s"] = 999
        ok_slow, _ = mod.validate_receipt(slow, baseline=baseline, max_duration_ratio=2.0)
        self.assertFalse(ok_slow)

        missing = json.loads(json.dumps(good))
        missing["gates"] = missing["gates"][:3]
        missing["passed"] = 3
        ok_miss, _ = mod.validate_receipt(missing, baseline=baseline)
        self.assertFalse(ok_miss)

    def test_validate_live_runner_receipt_schema_roundtrip(self) -> None:
        import tempfile

        mod = _load_receipt_guard()
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            receipt_path = td_path / "summary.json"
            res = subprocess.run(
                [
                    "bash",
                    str(REPO_ROOT / "scripts" / "run-radeon-regression-suite.sh"),
                    "--only",
                    "doctor-json",
                    "--check-baseline",
                    "--log-dir",
                    str(td_path / "logs"),
                    "--json-summary",
                    str(receipt_path),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("REGRESSION_RECEIPT_GUARD=", res.stdout)
            self.assertIn("RADEON_REGRESSION_SUITE=PASS", res.stdout)
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            ok, errs = mod.validate_receipt(receipt, expected_sha=receipt["git_sha"], baseline=None)
            self.assertTrue(ok, errs)


class TestMultiGenRadeonAutoTuning(unittest.TestCase):
    def test_tier_based_render_scale_and_user_override(self) -> None:
        def _run_env(dev_id: str, extra_env: str = "") -> dict[str, str]:
            cmd = (
                f'source "{REPO_ROOT}/scripts/common-env.sh"; '
                f'unset ISAAC_RADEON_PT_RENDER_SCALE HSA_OVERRIDE_GFX_VERSION; '
                f'export ISAAC_RADEON_VK_DEVICE="{dev_id}"; {extra_env} '
                'isaac_radeon_apply_rocm_arch_overrides >/dev/null; '
                'printf "TIER=%s\\nARCH=%s\\nGFX=%s\\nSCALE=%s\\n" '
                '"${ISAAC_RADEON_GPU_TIER:-}" "${ISAAC_RADEON_GPU_ARCH:-}" '
                '"${ISAAC_RADEON_GPU_GFX:-}" "${ISAAC_RADEON_PT_RENDER_SCALE:-}"'
            )
            res = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, check=True)
            return dict(line.split("=", 1) for line in res.stdout.strip().splitlines() if "=" in line)

        # Tier 1 RDNA3 discrete (RX 7800 XT) -> native scale (unset = 1.0)
        dgpu = _run_env("1002:747e")
        self.assertEqual((dgpu["TIER"], dgpu["ARCH"], dgpu["GFX"], dgpu["SCALE"]), ("1", "RDNA3", "gfx1101", ""))
        # Tier 1 RDNA4 discrete (RX 9070 XT)
        rdna4 = _run_env("1002:7550")
        self.assertEqual((rdna4["TIER"], rdna4["ARCH"], rdna4["GFX"], rdna4["SCALE"]), ("1", "RDNA4", "gfx1201", ""))
        # Tier 2 RDNA3.5 Strix Halo APU -> auto 0.75 render scale
        apu = _run_env("1002:1586")
        self.assertEqual((apu["TIER"], apu["ARCH"], apu["GFX"], apu["SCALE"]), ("2", "RDNA3.5", "gfx1151", "0.75"))
        # Tier 3 RDNA2 iGPU -> auto 0.50 render scale
        igpu = _run_env("1002:13c0")
        self.assertEqual((igpu["TIER"], igpu["ARCH"], igpu["GFX"], igpu["SCALE"]), ("3", "RDNA2_IGPU", "gfx1036", "0.50"))
        # Explicit user override is never clobbered
        override = _run_env("1002:13c0", 'export ISAAC_RADEON_PT_RENDER_SCALE="1.0";')
        self.assertEqual(override["SCALE"], "1.0")


class TestKitlessV2AndV73Contracts(unittest.TestCase):
    def test_v73_capi_and_kitless_v2_symbols_present(self) -> None:
        capi = (REPO_ROOT / "plugins" / "hdRadeonPathTracer" / "radeon_pathtracer_capi.cpp").read_text(encoding="utf-8")
        for sym in (
            "rpt_update_materials",
            "rpt_update_lights",
            "rpt_update_mesh_vertices",
            "rpt_set_render_scale",
            "rpt_get_stats_v2",
        ):
            self.assertIn(sym, capi)

        py_src = (REPO_ROOT / "compat" / "isaaclab_radeon_renderer.py").read_text(encoding="utf-8")
        for sym in (
            "def randomize_materials(",
            "def randomize_lighting(",
            "def update_mesh_vertices(",
            "def set_render_scale(",
            "def set_semantic_class_map(",
            "def _invalidate_mapped_aovs(",
            "def _resize_aov_hwc(",
            "albedo_tex",
            "normal_tex",
            "roughness_tex",
            "rpt_get_stats_v2",
        ):
            self.assertIn(sym, py_src)

        # Bug #4 guard: RGBA and RGB must both be populated when requested together (never elif).
        self.assertNotIn("elif str(RenderBufferKind.RGB) in outs:", py_src)

        # Bug #1 & #7 guards: Kit Hydra renderScale env/preset sync + scalingActive + depth zero-copy safety.
        hydra_cpp = (REPO_ROOT / "plugins" / "hdRadeonPathTracer" / "hdRadeonPathTracer.cpp").read_text(encoding="utf-8")
        self.assertIn('std::getenv("ISAAC_RADEON_PT_RENDER_SCALE")', hydra_cpp)
        self.assertIn("engine->setRenderScale(renderScale.load());", hydra_cpp)
        self.assertIn("(engine->renderScale() >= 0.999f)", hydra_cpp)

        vk_hpp = (REPO_ROOT / "plugins" / "hdRadeonPathTracer" / "radeon_pathtracer_vk.hpp").read_text(encoding="utf-8")
        self.assertIn("if (!std::isfinite(scale)) return;", vk_hpp)
        self.assertNotIn("(outDepth == nullptr)", vk_hpp)
        self.assertIn("traceMatchesOut", vk_hpp)

        # Bug #6 guard: CI workflow enforces ZLUDA dual-series verification + offline regression receipt guard.
        ci_yml = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        self.assertIn("verify-zluda-upstream-patch-series.sh", ci_yml)
        self.assertIn("run-radeon-regression-suite.sh --offline", ci_yml)
        self.assertIn("check-regression-receipt.py", ci_yml)


class TestTensorBridgeLifetimeAndFdSafety(unittest.TestCase):
    def test_map_aov_closes_exported_fd_on_success_and_failure(self) -> None:
        import ctypes
        import fcntl
        import os
        from unittest import mock

        from compat.radeon_pathtracer_tensor_bridge import RadeonPathTracerTensorBridge

        for import_rc in (0, 1):
            r_fd, w_fd = os.pipe()
            os.close(w_fd)
            try:
                fake_pt = mock.MagicMock()

                def _export_fn(_name, p_fd, p_alloc, p_data, p_w, p_h):
                    p_fd._obj.value = r_fd
                    p_alloc._obj.value = 4096
                    p_data._obj.value = 1024
                    p_w._obj.value = 16
                    p_h._obj.value = 8
                    return 1

                fake_pt.hdRadeonPathTracerExportAovFd.side_effect = _export_fn

                fake_hip = mock.MagicMock()

                def _import_fn(p_ext, _p_desc):
                    p_ext._obj.value = 0x1234 if import_rc == 0 else 0
                    return import_rc

                def _map_fn(p_dev, _ext, _p_desc):
                    p_dev._obj.value = 0x5678
                    return 0

                fake_hip.hipImportExternalMemory.side_effect = _import_fn
                fake_hip.hipExternalMemoryGetMappedBuffer.side_effect = _map_fn

                with (
                    mock.patch("compat.radeon_pathtracer_tensor_bridge._resolve_pathtracer_library", return_value=fake_pt),
                    mock.patch("compat.radeon_pathtracer_tensor_bridge._resolve_hip_library", return_value=fake_hip),
                ):
                    bridge = RadeonPathTracerTensorBridge()
                    if import_rc == 0:
                        handle = bridge.map_aov("color")
                        handle.close()
                    else:
                        with self.assertRaises(RuntimeError):
                            bridge.map_aov("color")

                # Exported POSIX FD must be closed immediately after hipImportExternalMemory (no EMFILE leak).
                with self.assertRaises(OSError):
                    fcntl.fcntl(r_fd, fcntl.F_GETFD)
            finally:
                try:
                    os.close(r_fd)
                except OSError:
                    pass

    def test_capture_multicam_batch_synchronizes_before_closing_handle(self) -> None:
        from unittest import mock

        from compat.radeon_pathtracer_tensor_bridge import RadeonPathTracerTensorBridge

        events: list[str] = []

        class _FakeTensor:
            def data_ptr(self) -> int:
                return 0xBEEF

            def flip(self, _dim: int):
                return self

            def clone(self):
                events.append("clone")
                return self

            shape = (8, 16, 4)
            dtype = "float16"
            device = "cuda:0"

        class _FakeHandle:
            dev_ptr = 0xBEEF

            def as_torch_tensor(self):
                return _FakeTensor()

            def close(self) -> None:
                events.append("close")

        fake_torch = mock.MagicMock()
        fake_torch.cuda.synchronize.side_effect = lambda: events.append("sync")
        fake_torch.stack.side_effect = lambda xs, dim=0: xs[0]

        bridge = object.__new__(RadeonPathTracerTensorBridge)
        bridge._handles = []
        bridge.map_aov = mock.MagicMock(side_effect=lambda _name: _FakeHandle())

        app = mock.MagicMock()
        vp = mock.MagicMock()
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            bridge.capture_multicam_batch(app, vp, ["/World/Cam0"], aovs=("color",), settle_frames=1)

        self.assertIn("sync", events)
        self.assertIn("close", events)
        self.assertLess(events.index("clone"), events.index("sync"))
        self.assertLess(events.index("sync"), events.index("close"))

    def test_replicator_mixed_resolution_and_nonfinite_aovs(self) -> None:
        # Simulate render_scale=0.67: color is full-res (120x160), depth/ids are trace-res (80x107).
        color = np.full((120, 160, 4), 0.25, dtype=np.float32)
        color[0, 0, 0] = np.nan
        color[0, 1, 1] = np.inf
        color[0, 2, 2] = -np.inf

        nd = np.zeros((80, 107, 4), dtype=np.float32)
        nd[:, :, 2] = 1.0
        nd[:, :, 3] = 4.0
        nd[5, 5, 3] = np.nan
        nd[5, 6, 3] = np.inf
        nd[5, 7, 0] = np.nan

        ids = np.full((80, 107, 2), -1, dtype=np.int32)
        # Object in bottom-right quadrant of trace-res image
        ids[40:60, 53:80, 0] = 0

        adapter = RadeonReplicatorAnnotatorAdapter(
            [RadeonPrimAnnotation(0, "/World/Box", "box", 1, (-0.5, -0.5, -0.5), (0.5, 0.5, 0.5))],
            far_clip=100.0,
        )
        out = adapter.get_annotators(
            color_aov=color,
            normal_depth_aov=nd,
            ids_aov=ids,
            annotators=(
                "rgb",
                "distance_to_camera",
                "distance_to_image_plane",
                "normals",
                "instance_id_segmentation",
                "semantic_segmentation",
                "bounding_box_2d_tight",
            ),
        )
        self.assertEqual(out["rgb"]["data"].shape, (120, 160, 4))
        self.assertEqual(out["distance_to_camera"]["data"].shape, (120, 160))
        self.assertEqual(out["distance_to_image_plane"]["data"].shape, (120, 160))
        self.assertEqual(out["normals"]["data"].shape, (120, 160, 4))
        self.assertEqual(out["instance_id_segmentation"]["data"].shape, (120, 160))
        self.assertEqual(out["semantic_segmentation"]["data"].shape, (120, 160))
        self.assertTrue(np.isfinite(out["distance_to_camera"]["data"]).all())
        self.assertTrue(np.isfinite(out["distance_to_image_plane"]["data"]).all())
        self.assertTrue(np.isfinite(out["normals"]["data"]).all())

        # 2D bbox must be aligned to full-res (160x120), NOT trace-res (107x80)
        b2d = out["bounding_box_2d_tight"]["data"]
        self.assertEqual(len(b2d), 1)
        self.assertGreaterEqual(int(b2d[0]["x_min"]), 75)
        self.assertGreaterEqual(int(b2d[0]["x_max"]), 115)
        self.assertGreaterEqual(int(b2d[0]["y_min"]), 58)
        self.assertGreaterEqual(int(b2d[0]["y_max"]), 88)

    def test_wave2_semantic_lut_batch_unpack_and_capi_bounds_guards(self) -> None:
        renderer_py = (REPO_ROOT / "compat/isaaclab_radeon_renderer.py").read_text(encoding="utf-8")
        capi_cpp = (REPO_ROOT / "plugins/hdRadeonPathTracer/radeon_pathtracer_capi.cpp").read_text(encoding="utf-8")
        vk_hpp = (REPO_ROOT / "plugins/hdRadeonPathTracer/radeon_pathtracer_vk.hpp").read_text(encoding="utf-8")

        # Bug #8: semantic LUT filters negative keys and checks upper bound instead of clamping OOB prim_ids to lut[-1]
        self.assertIn("valid = {int(k): int(v) for k, v in (prim_to_class_id or {}).items() if int(k) >= 0}", renderer_py)
        self.assertIn("in_range = (prim_ids >= 0) & (prim_ids < int(lut.shape[0]))", renderer_py)
        self.assertNotIn("prim_ids.long().clamp(0, int(lut.shape[0]) - 1)", renderer_py)

        # Bug #10: batched _unpack_tiles resizes trace-res AOVs and masks non-finite ray_d
        self.assertIn("if int(atlas_t.shape[0]) != ah or int(atlas_t.shape[1]) != aw:", renderer_py)
        self.assertIn("(~torch.isfinite(ray_d))", renderer_py)

        # Bug #11: C ABI fails closed on unready/zero/oversized render and null-index refit
        self.assertIn("!eng->sceneReady() || width == 0u || height == 0u || width > 16384u || height > 16384u", capi_cpp)
        self.assertIn("atlasW64 > 16384u || atlasH64 > 16384u", vk_hpp)
        self.assertIn("entry.indexCount < 3u", vk_hpp)
        self.assertIn("idxPtr ? (entry.indexCount / 3u) : 0u", vk_hpp)

    def test_wave3_common_env_render_scale_not_shadowed_by_hsa_override(self) -> None:
        # Bug #12a: pre-existing HSA_OVERRIDE_GFX_VERSION or ISAAC_RADEON_NO_AUTO_HSA_OVERRIDE=1
        # must NOT skip GPU tier classification or ISAAC_RADEON_PT_RENDER_SCALE auto-tuning.
        cmd = (
            "source scripts/common-env.sh && "
            "export ISAAC_RADEON_VK_DEVICE=1002:1586! && "
            "export HSA_OVERRIDE_GFX_VERSION=11.5.1 && "
            "unset ISAAC_RADEON_PT_RENDER_SCALE && "
            "isaac_radeon_apply_rocm_arch_overrides && "
            "printf '%s|%s|%s|%s' \"$ISAAC_RADEON_GPU_TIER\" \"$ISAAC_RADEON_GPU_ARCH\" "
            "\"$ISAAC_RADEON_PT_RENDER_SCALE\" \"$HSA_OVERRIDE_GFX_VERSION\""
        )
        res = subprocess.run(["bash", "-c", cmd], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
        self.assertEqual(res.stdout.strip(), "2|RDNA3.5|0.75|11.5.1")

        cmd_no_auto = (
            "source scripts/common-env.sh && "
            "export ISAAC_RADEON_VK_DEVICE=1002:13c0! && "
            "export ISAAC_RADEON_NO_AUTO_HSA_OVERRIDE=1 && "
            "unset HSA_OVERRIDE_GFX_VERSION ISAAC_RADEON_PT_RENDER_SCALE && "
            "isaac_radeon_apply_rocm_arch_overrides && "
            "printf '%s|%s|%s|%s' \"$ISAAC_RADEON_GPU_TIER\" \"$ISAAC_RADEON_GPU_ARCH\" "
            "\"$ISAAC_RADEON_PT_RENDER_SCALE\" \"${HSA_OVERRIDE_GFX_VERSION:-unset}\""
        )
        res2 = subprocess.run(["bash", "-c", cmd_no_auto], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
        self.assertEqual(res2.stdout.strip(), "3|RDNA2_IGPU|0.50|unset")

    def test_wave3_sitecustomize_parses_render_scale_and_survives_bad_env(self) -> None:
        # Bug #12b: _make_radeon_pathtracer_cfg must forward ISAAC_RADEON_PT_RENDER_SCALE and ignore malformed env vars.
        import os
        from unittest import mock

        spec = importlib.util.spec_from_file_location(
            "isaaclab_radeon_sitecustomize",
            REPO_ROOT / "compat" / "isaaclab-radeon-site" / "sitecustomize.py",
        )
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        captured: dict[str, object] = {}

        def _fake_cfg(**kwargs: object) -> dict[str, object]:
            captured.clear()
            captured.update(kwargs)
            return dict(kwargs)

        fake_pt = type("FakePT", (), {"RadeonPathTracerRendererCfg": staticmethod(_fake_cfg)})()
        with mock.patch.object(mod.importlib, "import_module", return_value=fake_pt):
            with mock.patch.dict(
                os.environ,
                {
                    "ISAAC_RADEON_PT_SPP": "not_an_int",
                    "ISAAC_RADEON_PT_BOUNCES": "3",
                    "ISAAC_RADEON_PT_RENDER_SCALE": "0.67",
                },
                clear=False,
            ):
                out = mod._make_radeon_pathtracer_cfg()
                self.assertEqual(out["max_bounces"], 3)
                self.assertAlmostEqual(float(out["render_scale"]), 0.67)
                self.assertNotIn("samples_per_frame", out)

            with mock.patch.dict(
                os.environ,
                {"ISAAC_RADEON_PT_RENDER_SCALE": "nan"},
                clear=False,
            ):
                out_nan = mod._make_radeon_pathtracer_cfg()
                self.assertNotIn("render_scale", out_nan)

    def test_wave3_sensors_ownership_bounds_and_native_guards(self) -> None:
        from unittest import mock

        sys.path.insert(0, str(REPO_ROOT / "compat" / "python"))
        from isaac_radeon_sensors import RadeonCamera, RadeonLidar, RadeonReplicatorAnnotator

        # Bug #16: annotator closes owned camera on detach(), does not close caller-owned camera
        ann = RadeonReplicatorAnnotator("rgb")
        ann.attach("/World/AutoCam")
        owned_cam = ann._camera
        self.assertIsNotNone(owned_cam)
        with mock.patch.object(owned_cam, "close") as m_close:
            ann.detach()
            m_close.assert_called_once()

        external_cam = RadeonCamera(prim_path="/World/ExtCam", resolution=(8, 8))
        ann.attach(external_cam)
        with mock.patch.object(external_cam, "close") as m_ext_close:
            ann.detach()
            m_ext_close.assert_not_called()

        # Bug #17: RadeonLidar sanitizes degenerate/NaN range & elevation parameters
        lidar = RadeonLidar(
            prim_path="/World/Lidar",
            min_range=-5.0,
            max_range=-1.0,
            min_elevation_deg=float("nan"),
            max_elevation_deg=float("inf"),
        )
        self.assertGreaterEqual(lidar.min_range, 0.0)
        self.assertGreater(lidar.max_range, lidar.min_range)
        self.assertTrue(np.isfinite(lidar.min_elevation_deg) and np.isfinite(lidar.max_elevation_deg))
        frame = lidar.get_current_frame()
        self.assertEqual(frame["num_points"], 0)

        # Bug #13 & #15: C ABI null/OOB guards and atomic GLEW slot patch
        capi_cpp = (REPO_ROOT / "plugins/hdRadeonPathTracer/radeon_pathtracer_capi.cpp").read_text(encoding="utf-8")
        shim_cpp = (REPO_ROOT / "compat/pxr-storm-shadow-shim.cpp").read_text(encoding="utf-8")
        self.assertIn("if (count > 0u && (!widths || !heights || !is_srgb || !rgba_ptrs)) return 0;", capi_cpp)
        self.assertIn("if (!eng || (count > 0u && !entries)) return 0;", capi_cpp)
        self.assertIn("(mesh_count > 0u && !meshes_in) || (mat_count > 0u && !mats_in)", capi_cpp)
        self.assertIn("if (!eng || (count > 0u && !transforms12)) return 0;", capi_cpp)
        self.assertIn("if (!eng || (light_count > 0u && !lights_in)) return 0;", capi_cpp)
        self.assertIn("__atomic_compare_exchange_n(slot", shim_cpp)


if __name__ == "__main__":
    unittest.main()
