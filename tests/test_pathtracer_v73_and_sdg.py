# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline contract tests for HdRadeonPathTracer v7.3, Kitless Renderer v2,
AMD-native Replicator SDG annotator compat layer, multi-gen Radeon auto-tuning,
and CI regression receipt guard.
"""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

from _pathtracer_src import read_hydra_sources, read_vk_engine_sources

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
        hydra_cpp = read_hydra_sources()
        self.assertIn('isaac_radeon::envFloat("ISAAC_RADEON_PT_RENDER_SCALE"', hydra_cpp)
        self.assertIn("engine->setRenderScale(renderScale.load());", hydra_cpp)
        self.assertIn("(engine->renderScale() >= 0.999f)", hydra_cpp)

        vk_hpp = read_vk_engine_sources()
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
                fake_pt.hdRadeonPathTracerDevicePciBusId.return_value = b"0000:03:00.0"

                fake_hip = mock.MagicMock()

                def _bdf_fn(buf, _size, _dev):
                    ctypes.memmove(buf, b"0000:03:00.0\x00", 13)
                    return 0

                def _name_fn(buf, _size, _dev):
                    ctypes.memmove(buf, b"AMD Radeon RX 7800 XT\x00", 22)
                    return 0

                def _import_fn(p_ext, _p_desc):
                    p_ext._obj.value = 0x1234 if import_rc == 0 else 0
                    return import_rc

                def _map_fn(p_dev, _ext, _p_desc):
                    p_dev._obj.value = 0x5678
                    return 0

                fake_hip.hipDeviceGetPCIBusId.side_effect = _bdf_fn
                fake_hip.hipDeviceGetName.side_effect = _name_fn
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
        vk_hpp = read_vk_engine_sources()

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

    def test_rdna4_rdna35_unified_memory_and_p22_two_process_contracts(self) -> None:
        vk_hpp = read_vk_engine_sources()
        self.assertIn("allocRes == VK_ERROR_OUT_OF_DEVICE_MEMORY && bonus != 0", vk_hpp)
        self.assertIn("vkDestroyBuffer(device_, b.buffer, nullptr);", vk_hpp)

        ros2_sh = (REPO_ROOT / "scripts/verify-ros2-rolling-colcon-docker.sh").read_text(encoding="utf-8")
        self.assertIn("ROS2_ROLLING_TWO_PROCESS_BUFFER_BACKEND_ROUNDTRIP=PASS", ros2_sh)
        self.assertIn("ROS2_ROLLING_P21_RETIRE_LOAN_REJECTION=PASS", ros2_sh)
        self.assertIn("concrete->retire_loan(desc_msg->token)", ros2_sh)

        # Verify RDNA4 + RDNA3.5 (Strix Halo, Strix Point, Krackan Point) classification
        cmd = (
            f"source {REPO_ROOT / 'scripts/common-env.sh'} && "
            "for id in 7550 7551 7552 7590 1586 150e 1114 13c0; do "
            "  printf '%s=%s\\n' \"$id\" \"$(isaac_radeon_classify_pci_device \"$id\")\"; "
            "done"
        )
        res = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, check=True)
        out = res.stdout
        self.assertIn("7550=1|RDNA4|gfx1201|", out)
        self.assertIn("7551=1|RDNA4|gfx1201|", out)
        self.assertIn("7552=1|RDNA4|gfx1201|", out)
        self.assertIn("7590=1|RDNA4|gfx1200|", out)
        self.assertIn("1586=2|RDNA3.5|gfx1151|", out)
        self.assertIn("150e=2|RDNA3.5|gfx1150|", out)
        self.assertIn("1114=2|RDNA3.5|gfx1152|", out)
        self.assertIn("13c0=3|RDNA2_IGPU|gfx1036|", out)

    def test_capi_header_python_ctypes_parity(self) -> None:
        """Canonical C header radeon_pathtracer_capi.h must match Python ctypes bindings in name and arity."""
        import ast
        import re

        header_text = (REPO_ROOT / "plugins/hdRadeonPathTracer/radeon_pathtracer_capi.h").read_text(encoding="utf-8")
        capi_cpp = (REPO_ROOT / "plugins/hdRadeonPathTracer/radeon_pathtracer_capi.cpp").read_text(encoding="utf-8")
        self.assertIn('#include "radeon_pathtracer_capi.h"', capi_cpp)

        # Extract every extern "C" `rpt_*` prototype from the canonical header
        header_sigs: dict[str, int] = {}
        proto_re = re.compile(r"\b(?:void\*?|int|uint32_t|uint64_t|const\s+char\*)\s+(rpt_[a-z0-9_]+)\s*\(([^;]*?)\);", re.S)
        for m in proto_re.finditer(header_text):
            fn_name = m.group(1)
            params_raw = " ".join(m.group(2).split())
            if not params_raw or params_raw == "void":
                header_sigs[fn_name] = 0
            else:
                header_sigs[fn_name] = len([p for p in params_raw.split(",") if p.strip()])
        self.assertGreaterEqual(len(header_sigs), 18, f"expected >= 18 rpt_* prototypes, found {len(header_sigs)}")
        for required in ("rpt_abi_version", "rpt_struct_sizes", "rpt_aov_generation", "rpt_upload_scene", "rpt_get_stats_v2"):
            self.assertIn(required, header_sigs)

        # Parse Python `_load_engine_library()` AST to extract every `lib.rpt_*.argtypes = [...]` list length
        renderer_src = (REPO_ROOT / "compat/isaaclab_radeon_renderer.py").read_text(encoding="utf-8")
        tree = ast.parse(renderer_src)
        py_arities: dict[str, int] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                tgt = node.targets[0]
                if (
                    isinstance(tgt, ast.Attribute)
                    and tgt.attr == "argtypes"
                    and isinstance(tgt.value, ast.Attribute)
                    and tgt.value.attr.startswith("rpt_")
                    and isinstance(node.value, ast.List)
                ):
                    py_arities[tgt.value.attr] = len(node.value.elts)

        self.assertEqual(set(py_arities.keys()), set(header_sigs.keys()))
        for fn_name, expected_argc in header_sigs.items():
            self.assertEqual(
                py_arities[fn_name],
                expected_argc,
                f"C/Python ABI arity mismatch on {fn_name}: C header={expected_argc}, Python ctypes={py_arities[fn_name]}",
            )

    def test_single_authority_hip_importer_and_aov_generation_contracts(self) -> None:
        """hipImportExternalMemory must live in ONE canonical Python authority and close FDs unconditionally."""
        import fcntl
        import os
        from unittest import mock

        from compat.radeon_pathtracer_tensor_bridge import import_external_memory_aov_fd

        # Enforce single-authority HIP importer across compat/ and scripts/
        callers: list[str] = []
        for root_dir in (REPO_ROOT / "compat", REPO_ROOT / "scripts"):
            for py_path in sorted(root_dir.rglob("*.py")):
                if "hipImportExternalMemory" in py_path.read_text(encoding="utf-8"):
                    callers.append(str(py_path.relative_to(REPO_ROOT)))
        self.assertEqual(callers, ["compat/radeon_pathtracer_tensor_bridge.py"])

        # Enforce monotonic C++ renderTargetGen_ exposure on both C ABI and Hydra paths
        hydra_cpp = read_hydra_sources()
        renderer_py = (REPO_ROOT / "compat/isaaclab_radeon_renderer.py").read_text(encoding="utf-8")
        self.assertIn("hdRadeonPathTracerAovGeneration", hydra_cpp)
        self.assertIn("rpt_aov_generation", renderer_py)
        self.assertIn("rpt_struct_sizes", renderer_py)

        # Success path: FD closed, generation recorded, context manager closes HIP handles
        r_fd, w_fd = os.pipe()
        os.close(w_fd)
        fake_hip = mock.MagicMock()

        def _ok_imp(out_ext, _hdesc):
            out_ext._obj.value = 0x1111
            return 0

        def _ok_map(out_ptr, _ext, _bdesc):
            out_ptr._obj.value = 0x2222
            return 0

        fake_hip.hipImportExternalMemory.side_effect = _ok_imp
        fake_hip.hipExternalMemoryGetMappedBuffer.side_effect = _ok_map

        with import_external_memory_aov_fd(
            fake_hip,
            aov_name="color",
            fd=r_fd,
            alloc_bytes=4096,
            data_bytes=2048,
            width=16,
            height=16,
            generation=42,
        ) as handle:
            with self.assertRaises(OSError):
                fcntl.fcntl(r_fd, fcntl.F_GETFD)
            self.assertEqual(handle.generation, 42)
            self.assertFalse(handle._closed)
        self.assertTrue(handle._closed)
        fake_hip.hipFree.assert_called_once()
        fake_hip.hipDestroyExternalMemory.assert_called_once()

        # Partial failure path: hipExternalMemoryGetMappedBuffer failure cleans up ext_mem & closes FD
        r_fd2, w_fd2 = os.pipe()
        os.close(w_fd2)
        fake_hip2 = mock.MagicMock()
        fake_hip2.hipImportExternalMemory.side_effect = _ok_imp
        fake_hip2.hipExternalMemoryGetMappedBuffer.return_value = 99
        with self.assertRaises(RuntimeError):
            import_external_memory_aov_fd(
                fake_hip2,
                aov_name="depth",
                fd=r_fd2,
                alloc_bytes=4096,
                data_bytes=2048,
                width=16,
                height=16,
                generation=7,
            )
        with self.assertRaises(OSError):
            fcntl.fcntl(r_fd2, fcntl.F_GETFD)
        fake_hip2.hipDestroyExternalMemory.assert_called_once()

    def test_centralized_radeon_config_and_jsonl_decision_trace(self) -> None:
        """radeon_config must sanitize malformed/non-finite inputs and emit opt-in JSONL traces."""
        import json
        import os
        import tempfile
        from unittest import mock

        from compat.python.radeon_config import (
            load_pathtracer_env_overrides,
            parse_env_bool,
            parse_env_choice,
            parse_env_float,
            parse_env_int,
            trace_event,
        )

        with tempfile.TemporaryDirectory() as td:
            trace_path = Path(td) / "trace.jsonl"
            with mock.patch.dict(os.environ, {"ISAAC_RADEON_TRACE_LOG": str(trace_path)}, clear=False):
                env = {
                    "ISAAC_RADEON_PT_SPP": "999",
                    "ISAAC_RADEON_PT_BOUNCES": "garbage",
                    "ISAAC_RADEON_PT_DENOISE": "false",
                    "ISAAC_RADEON_PT_RENDER_SCALE": "nan",
                }
                overrides = load_pathtracer_env_overrides(env)
                self.assertEqual(overrides["samples_per_frame"], 64)
                self.assertNotIn("max_bounces", overrides)
                self.assertIs(overrides["enable_denoise"], False)
                self.assertNotIn("render_scale", overrides)

                self.assertEqual(parse_env_choice("MODE", "auto", ("auto", "cpu", "hip"), env={"MODE": "bad"}), "auto")
                self.assertIs(parse_env_bool("FLAG", True, env={"FLAG": "maybe"}), True)
                self.assertEqual(parse_env_int("N", 5, min_value=1, max_value=10, env={"N": "-3"}), 1)
                self.assertAlmostEqual(
                    float(parse_env_float("S", 1.0, min_value=0.5, max_value=1.0, env={"S": "0.2"}) or 0.0), 0.5
                )
                trace_event("TEST", "marker", ok=True)

            lines = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            actions = {entry["action"] for entry in lines}
            self.assertIn("env_clamped_int", actions)
            self.assertIn("env_invalid_int", actions)
            self.assertIn("env_nonfinite_float", actions)
            self.assertIn("env_invalid_choice", actions)
            self.assertIn("env_invalid_bool", actions)
            self.assertIn("marker", actions)

            # Opt-in guarantee: when ISAAC_RADEON_TRACE_LOG and ISAAC_RADEON_COMPAT_TRACE are unset, no file is created
            absent_path = Path(td) / "should_not_exist.jsonl"
            with mock.patch.dict(
                os.environ,
                {"ISAAC_RADEON_TRACE_LOG": "", "ISAAC_RADEON_COMPAT_TRACE": ""},
                clear=False,
            ):
                trace_event("TEST", "noop")
            self.assertFalse(absent_path.exists())

            # Legacy alias ISAAC_RADEON_COMPAT_TRACE works when ISAAC_RADEON_TRACE_LOG is unset
            legacy_path = Path(td) / "legacy-trace.jsonl"
            with mock.patch.dict(
                os.environ,
                {"ISAAC_RADEON_TRACE_LOG": "", "ISAAC_RADEON_COMPAT_TRACE": str(legacy_path)},
                clear=False,
            ):
                trace_event("TEST", "legacy_alias_ok")
            legacy_lines = [json.loads(line) for line in legacy_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(legacy_lines), 1)
            self.assertEqual(legacy_lines[0]["action"], "legacy_alias_ok")

    def test_vulkan_hip_pci_bdf_coherence_unified_trace_and_docker_heredoc(self) -> None:
        """Fail-closed Vulkan<->HIP PCI BDF coherence gate, unified C/C++/Py trace, ENV_CATALOG, and Docker heredoc."""
        import ctypes
        import json
        import os
        import tempfile
        from unittest import mock

        from compat.python.radeon_config import ENV_CATALOG
        from compat.radeon_pathtracer_tensor_bridge import (
            RadeonPathTracerTensorBridge,
            verify_vulkan_hip_device_coherence,
        )

        # 1. ENV_CATALOG must document canonical keys
        for key in (
            "ISAAC_RADEON_TRACE_LOG",
            "ISAAC_RADEON_COMPAT_TRACE",
            "ISAAC_RADEON_PT_RENDER_SCALE",
            "ISAAC_RADEON_OIDN_BACKEND",
            "ISAAC_RADEON_DISABLE_ROCM_TORCH",
        ):
            self.assertIn(key, ENV_CATALOG)

        # 2. Verify fail-closed PCI BDF coherence across match, mismatch, missing, and malformed inputs
        def _make_fake_hip(bdf: bytes | None, rc: int = 0, name: bytes = b"AMD Radeon Graphics"):
            fake_hip = mock.MagicMock()

            def _get_bdf(buf, _size, _dev):
                if rc == 0 and bdf is not None:
                    raw = bdf + b"\x00"
                    ctypes.memmove(buf, raw, len(raw))
                return rc

            def _get_name(buf, _size, _dev):
                raw = name + b"\x00"
                ctypes.memmove(buf, raw, len(raw))
                return 0

            fake_hip.hipDeviceGetPCIBusId.side_effect = _get_bdf
            fake_hip.hipDeviceGetName.side_effect = _get_name
            return fake_hip

        with tempfile.TemporaryDirectory() as td:
            trace_path = Path(td) / "bdf-trace.jsonl"
            with mock.patch.dict(os.environ, {"ISAAC_RADEON_TRACE_LOG": str(trace_path)}, clear=False):
                # Matching RX 7800 XT BDF succeeds (case-insensitive normalization)
                hip_7800 = _make_fake_hip(b"0000:03:00.0", name=b"AMD Radeon RX 7800 XT")
                vk_b, hip_b = verify_vulkan_hip_device_coherence(
                    hip_7800, "0000:03:00.0", hip_device=0, vk_device_name="AMD Radeon RX 7800 XT"
                )
                self.assertEqual((vk_b, hip_b), ("0000:03:00.0", "0000:03:00.0"))

                # Cross-GPU mismatch (RX 7800 XT Vulkan vs RDNA2 APU HIP) must fail closed
                hip_apu = _make_fake_hip(b"0000:73:00.0", name=b"AMD Radeon Graphics")
                with self.assertRaises(RuntimeError) as ctx:
                    verify_vulkan_hip_device_coherence(
                        hip_apu, "0000:03:00.0", hip_device=0, vk_device_name="AMD Radeon RX 7800 XT"
                    )
                self.assertIn("0000:03:00.0", str(ctx.exception))
                self.assertIn("0000:73:00.0", str(ctx.exception))

                # Missing / malformed Vulkan or HIP BDF must fail closed
                with self.assertRaises(RuntimeError):
                    verify_vulkan_hip_device_coherence(hip_7800, "", hip_device=0)
                with self.assertRaises(RuntimeError):
                    verify_vulkan_hip_device_coherence(hip_7800, "not-a-bdf", hip_device=0)
                with self.assertRaises(RuntimeError):
                    verify_vulkan_hip_device_coherence(_make_fake_hip(None, rc=101), "0000:03:00.0", hip_device=0)
                with self.assertRaises(RuntimeError):
                    verify_vulkan_hip_device_coherence(_make_fake_hip(b"bad:bdf"), "0000:03:00.0", hip_device=0)

                # RadeonPathTracerTensorBridge.map_aov must reject mismatch BEFORE calling export FD
                fake_pt = mock.MagicMock()
                fake_pt.hdRadeonPathTracerDevicePciBusId.return_value = b"0000:03:00.0"
                with (
                    mock.patch("compat.radeon_pathtracer_tensor_bridge._resolve_pathtracer_library", return_value=fake_pt),
                    mock.patch("compat.radeon_pathtracer_tensor_bridge._resolve_hip_library", return_value=hip_apu),
                ):
                    bridge = RadeonPathTracerTensorBridge()
                    with self.assertRaises(RuntimeError):
                        bridge.map_aov("color")
                    fake_pt.hdRadeonPathTracerExportAovFd.assert_not_called()

            events = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            actions = {ev["action"] for ev in events}
            self.assertIn("device_bdf_verified", actions)
            self.assertIn("device_bdf_mismatch", actions)
            self.assertIn("device_bdf_missing", actions)
            self.assertIn("device_bdf_malformed", actions)

        # 3. Structural wiring guards: unified C/C++ headers, ABI v5, PCI BDF exports, and quoted Docker heredoc
        capi_h = (REPO_ROOT / "plugins/hdRadeonPathTracer/radeon_pathtracer_capi.h").read_text(encoding="utf-8")
        self.assertIn("#define RPT_ABI_VERSION 5u", capi_h)
        self.assertIn("rpt_set_camera_distortion", capi_h)
        self.assertIn("rpt_set_camera_clip_range", capi_h)
        self.assertIn("rpt_device_pci_bus_id", capi_h)

        vk_hpp = read_vk_engine_sources()
        self.assertIn('#include "radeon_env.hpp"', vk_hpp)
        self.assertIn("VK_EXT_PCI_BUS_INFO_EXTENSION_NAME", vk_hpp)
        self.assertIn("isaac_radeon_trace_event", vk_hpp)

        oidn_hpp = (REPO_ROOT / "plugins/hdRadeonPathTracer/oidn_denoiser.hpp").read_text(encoding="utf-8")
        self.assertIn('#include "radeon_trace.h"', oidn_hpp)
        self.assertIn("hip_selftest_failed", oidn_hpp)

        hydra_cpp = read_hydra_sources()
        self.assertIn("hdRadeonPathTracerDevicePciBusId", hydra_cpp)
        self.assertIn("isaac_radeon::envFloat", hydra_cpp)

        shim_c = (REPO_ROOT / "compat/zluda-radv-uuid-shim.c").read_text(encoding="utf-8")
        self.assertIn('#include "radeon_trace.h"', shim_c)
        self.assertIn("isaac_radeon_trace_event", shim_c)

        ros2_sh = (REPO_ROOT / "scripts/verify-ros2-rolling-colcon-docker.sh").read_text(encoding="utf-8")
        self.assertIn("<<'DOCKER_EOF'", ros2_sh)
        self.assertNotIn("bash -lc '", ros2_sh)

    def test_shader_nan_sanitization_upscale_tile_clamp_and_restir_gi_moments(self) -> None:
        color_hdr = (REPO_ROOT / "shaders" / "include" / "color_math.glsl").read_text(encoding="utf-8")
        self.assertIn("vec3 sanitizeHdr(vec3 x)", color_hdr)
        self.assertIn("x = sanitizeHdr(x);", color_hdr)
        for shader_name in (
            "radeon-pathtracer.comp",
            "radeon-pathtracer-denoise.comp",
            "radeon-pathtracer-aa.comp",
            "radeon-pathtracer-restir-gi.comp",
        ):
            src = (REPO_ROOT / "shaders" / shader_name).read_text(encoding="utf-8")
            uses_shared_color = (
                '#include "include/color_math.glsl"' in src
                or '#include "include/pt_common.glsl"' in src
            )
            has_inline_guard = ("vec3 sanitizeRadiance(vec3 x)" in src) and ("x = sanitizeRadiance(x);" in src)
            self.assertTrue(
                uses_shared_color or has_inline_guard,
                f"missing NaN/Inf guard (inline or include/color_math.glsl) in {shader_name}",
            )

        aa_src = (REPO_ROOT / "shaders/radeon-pathtracer-aa.comp").read_text(encoding="utf-8")
        self.assertIn("uint srcTw = (uPush.tileW > 0u) ? uPush.tileW : uPush.width;", aa_src)
        self.assertIn("if (uPush.enableAa == 0u)", aa_src)

        rgi_src = (REPO_ROOT / "shaders/radeon-pathtracer-restir-gi.comp").read_text(encoding="utf-8")
        self.assertIn("float oldVar = max(mom.y - mom.x * mom.x, 0.0);", rgi_src)
        self.assertIn("float newM1 = max(mom.x + dl, 0.0);", rgi_src)
        self.assertNotIn("float newM1 = max(mom.x + alphaD * dl, 0.0);", rgi_src)

    def test_oidn_scaled_checkpoint_stability_and_cpp_env_hygiene(self) -> None:
        vk_hpp = read_vk_engine_sources()
        oidn_hpp = (REPO_ROOT / "plugins/hdRadeonPathTracer/oidn_denoiser.hpp").read_text(encoding="utf-8")
        hydra_cpp = read_hydra_sources()
        env_hpp = (REPO_ROOT / "compat/radeon_env.hpp").read_text(encoding="utf-8")

        # OIDN must run at traceW x traceH (never thrash ensureRenderTargets) and never run into a void without CPU color output
        self.assertIn("const bool hasCpuColorDst =", vk_hpp)
        self.assertIn("oidnOutScratch_.resize(nTracePix * 4u);", vk_hpp)
        self.assertIn("sampleLinearBilinear(linearSrc, x, y, rgb);", vk_hpp)
        self.assertIn("auto sanitizeTexel =", vk_hpp)
        self.assertNotIn("std::getenv(", vk_hpp)

        # All C++ enum env vars must go through typed isaac_radeon::envChoice
        self.assertIn("inline std::string envChoice(", env_hpp)
        self.assertIn("isaac_radeon::envChoice(", vk_hpp)
        self.assertIn("isaac_radeon::envChoice(", oidn_hpp)
        self.assertIn("isaac_radeon::envChoice(", hydra_cpp)
        self.assertNotIn("std::getenv(", oidn_hpp)

    def test_physx_gpu_vs_cpu_parity_evaluator_contracts(self) -> None:
        import importlib.util

        probe_path = REPO_ROOT / "scripts/probe-physx-gpu-vs-cpu-parity.py"
        spec = importlib.util.spec_from_file_location("probe_physx_parity", probe_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # Passing 1-to-1 parity across all 5 physics scenarios + determinism repeat
        ball_cpu = {
            "positions": [[0.025 * i, 0.0, max(0.25, 2.0 - 0.03 * i)] for i in range(90)],
            "freefall_analytic_err_m": 0.005,
            "bounce_apex_z": 0.92,
        }
        ball_gpu = {
            "positions": [[0.025 * i + 0.002, 0.0, max(0.25, 2.0 - 0.03 * i) + 0.001] for i in range(90)],
            "freefall_analytic_err_m": 0.006,
            "bounce_apex_z": 0.915,
        }
        self.assertTrue(mod.evaluate_scenario_parity("ballistics_and_bounce", ball_gpu, ball_cpu)["passed"])

        # Fail-closed when GPU diverges from CPU or contains NaN
        ball_bad = dict(ball_gpu, bounce_apex_z=0.40)
        self.assertFalse(mod.evaluate_scenario_parity("ballistics_and_bounce", ball_bad, ball_cpu)["passed"])
        ball_nan = dict(ball_gpu, bounce_apex_z=float("nan"))
        self.assertFalse(mod.evaluate_scenario_parity("ballistics_and_bounce", ball_nan, ball_cpu)["passed"])

        # Friction sliding parity & fail-closed divergence
        slide_cpu = {
            "positions": [[1.14 * (i / 119.0), 0.0, 0.25] for i in range(120)],
            "analytic_stop_x_m": 1.1468,
            "final_speed_mps": 0.001,
        }
        self.assertTrue(mod.evaluate_scenario_parity("friction_sliding", slide_cpu, slide_cpu)["passed"])
        slide_bad = dict(slide_cpu, positions=[[2.0 * (i / 119.0), 0.0, 0.25] for i in range(120)])
        self.assertFalse(mod.evaluate_scenario_parity("friction_sliding", slide_bad, slide_cpu)["passed"])

        # Stacked boxes contact force parity & collapse rejection
        stack_ok = {
            "final_box_positions": [[0.0, 0.0, 0.2 + 0.4 * i] for i in range(4)],
            "bottom_contact_force_n": 39.2,
            "expected_stack_weight_n": 39.24,
        }
        self.assertTrue(mod.evaluate_scenario_parity("stacked_boxes_and_contacts", stack_ok, stack_ok)["passed"])
        stack_bad_force = dict(stack_ok, bottom_contact_force_n=10.0)
        self.assertFalse(mod.evaluate_scenario_parity("stacked_boxes_and_contacts", stack_bad_force, stack_ok)["passed"])

        # Articulation drive & GPU determinism repeat
        art_ok = {
            "target_q0_rad": 0.75,
            "dof_positions": [[0.75 * (i / 119.0), 0.2 * math.sin(i * 0.05)] for i in range(120)],
            "dof_velocities": [[0.0, 0.01] for _ in range(120)],
        }
        self.assertTrue(mod.evaluate_scenario_parity("articulation_drive_and_pendulum", art_ok, art_ok)["passed"])
        self.assertTrue(mod.evaluate_gpu_determinism(art_ok, art_ok)["passed"])
        art_nondet = dict(art_ok, dof_positions=[[0.75 * (i / 119.0) + 0.01, 0.0] for i in range(120)])
        self.assertFalse(mod.evaluate_gpu_determinism(art_ok, art_nondet)["passed"])

    def test_warehouse_mdl_bindless_blas_and_newton_compat_invariants(self) -> None:
        hydra_cpp = read_hydra_sources()
        vk_hpp = read_vk_engine_sources()
        shader_src = "\n".join(
            (REPO_ROOT / "shaders" / rel).read_text(encoding="utf-8")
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
        cmake_src = (REPO_ROOT / "plugins/hdRadeonPathTracer/CMakeLists.txt").read_text(encoding="utf-8")
        ubuntu_sh = (REPO_ROOT / "scripts/build-ubuntu-pathtracer-docker.sh").read_text(encoding="utf-8")
        newton_kit = (REPO_ROOT / "compat/apps/isaacsim.exp.full.newton.kit").read_text(encoding="utf-8")
        autoroute_py = (
            REPO_ROOT / "extensions/isaac.radeon.stage.autoroute/isaac_radeon_stage_autoroute/extension.py"
        ).read_text(encoding="utf-8")

        # 1) Bindless texture capacity must stay synchronized across Vulkan engine and ray-query shader (1024)
        self.assertIn("static constexpr uint32_t kMaxTextures = 1024u;", vk_hpp)
        self.assertIn("uniform sampler2D uTextures[1024];", shader_src)

        # 2) Per-triangle material ID resolution must honor instance bit 8 (never alias global triMatIds across BLASes)
        self.assertIn("uint resolveTriMaterialId(uint instIdx, uint indexOffset, uint primIdx)", shader_src)
        self.assertIn("(instances[instIdx].flags & 8u) == 0u", shader_src)

        # 3) Direct UsdUtilsStageCache MDL extraction + .mdl preset / UE4 / inline let{texture_2d} parsing
        self.assertIn("UsdUtilsStageCache::Get().GetAllStages()", hydra_cpp)
        self.assertIn("ComputeSurfaceSource(kMdlRenderContext)", hydra_cpp)
        self.assertIn("parseMdlDefaultsFromText(", hydra_cpp)
        self.assertIn('src.find("texture_2d(", pos)', hydra_cpp)
        self.assertIn('"Text" || k == "TextureSelection"', hydra_cpp)

        # 4) GetMaterialRenderContexts must NOT advertise "mdl" (which makes UsdImaging drop outputs:surface to void)
        rc_idx = hydra_cpp.index("GetMaterialRenderContexts() const override")
        rc_body = hydra_cpp[rc_idx : rc_idx + 260]
        self.assertIn("mtlx", rc_body)
        self.assertNotIn('TfToken("mdl")', rc_body)

        # 5) Content-hash BLAS deduplication & Omniverse photometric UsdLux normalization
        self.assertIn("computeGeometryHash(", hydra_cpp)
        self.assertIn("p > 200.0f", hydra_cpp)
        self.assertIn("p / 1000.0f", hydra_cpp)

        # 6) USD link libraries must stay aligned between CMakeLists.txt and Ubuntu Docker build script
        for lib in ("usd_ar", "usd_sdr", "usd_usd", "usd_usdShade", "usd_usdUtils"):
            self.assertIn(lib, cmake_src)
            self.assertIn(f"-l{lib}", ubuntu_sh)

        # 7) Newton kit + autoroute compat: disable CUDA 12.4+ conditional graph capture & avoid per-frame stage.Traverse()
        self.assertIn('exts."isaacsim.physics.newton".capture_graph_physics_step = false', newton_kit)
        self.assertIn("def _apply_newton_radeon_compat()", autoroute_py)
        self.assertIn("cfg.use_cuda_graph = False", autoroute_py)
        self.assertIn("class _NewtonFabricToUsdBridge:", autoroute_py)
        self.assertIn("self._newton_usd_bridge.sync(stage)", autoroute_py)
        self.assertIn("self._newton_usd_bridge.restore(", autoroute_py)
        # _on_update must check HdStormRendererPlugin before calling stage.Traverse()
        upd_idx = autoroute_py.index("def _on_update(")
        upd_body = autoroute_py[upd_idx : upd_idx + 1100]
        self.assertLess(upd_body.index("HdStormRendererPlugin"), upd_body.index("stage.Traverse()"))

        # 8) Stage-switch texture reclamation must run from every Rprim/Material/Light Finalize path
        self.assertIn("void maybeReclaimTexturesOnEmptySceneLocked()", hydra_cpp)
        self.assertGreaterEqual(hydra_cpp.count("param->maybeReclaimTexturesOnEmptySceneLocked();"), 5)

    def test_newton_fabric_to_usd_bridge_behavior_and_session_restore(self) -> None:
        import os
        import types
        from unittest import mock

        # Load extension module in isolation using lightweight omni/carb/pxr fakes.
        fake_omni = types.ModuleType("omni")
        fake_omni_ext = types.ModuleType("omni.ext")
        fake_omni_ext.IExt = object
        fake_omni_kit = types.ModuleType("omni.kit")
        fake_omni_kit_app = types.ModuleType("omni.kit.app")
        fake_omni_tl = types.ModuleType("omni.timeline")
        fake_omni_usd = types.ModuleType("omni.usd")
        fake_omni.ext = fake_omni_ext
        fake_omni.kit = fake_omni_kit
        fake_omni_kit.app = fake_omni_kit_app
        fake_omni.timeline = fake_omni_tl
        fake_omni.usd = fake_omni_usd
        fake_carb = types.ModuleType("carb")
        fake_carb_settings = types.ModuleType("carb.settings")
        fsd_state = {"val": False}

        class _FakeSettings:
            def get(self, key: str):
                if key == "/app/useFabricSceneDelegate":
                    return fsd_state["val"]
                return None

            def set(self, _k: str, _v: object) -> None:
                pass

        fake_carb_settings.get_settings = lambda: _FakeSettings()
        fake_carb.settings = fake_carb_settings
        fake_carb.log_info = lambda *_a, **_kw: None
        fake_carb.log_warn = lambda *_a, **_kw: None

        # Minimal row-vector 4x4 matrix math matching pxr.Gf conventions (t in row 3).
        class _Vec3d(tuple):
            def __new__(cls, x=0.0, y=0.0, z=0.0):
                return super().__new__(cls, (float(x), float(y), float(z)))

        class _Quatd:
            def __init__(self, real: float, i: float, j: float, k: float) -> None:
                self.r, self.i, self.j, self.k = float(real), float(i), float(j), float(k)

        class _Rotation:
            def __init__(self, q: _Quatd) -> None:
                self.q = q

        class _Matrix4d:
            def __init__(self, *args) -> None:
                if len(args) == 1 and isinstance(args[0], (int, float)):
                    v = float(args[0])
                    self.m = [[v if r == c else 0.0 for c in range(4)] for r in range(4)]
                elif len(args) == 1 and isinstance(args[0], list):
                    self.m = [list(row) for row in args[0]]
                elif len(args) == 2 and isinstance(args[0], _Rotation):
                    q = args[0].q
                    t = args[1]
                    w, x, y, z = q.r, q.i, q.j, q.k
                    self.m = [
                        [1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w), 0.0],
                        [2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w), 0.0],
                        [2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y), 0.0],
                        [t[0], t[1], t[2], 1.0],
                    ]
                else:
                    self.m = [[1.0 if r == c else 0.0 for c in range(4)] for r in range(4)]

            def SetScale(self, s: _Vec3d) -> None:
                self.m = [
                    [s[0], 0.0, 0.0, 0.0],
                    [0.0, s[1], 0.0, 0.0],
                    [0.0, 0.0, s[2], 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ]

            def GetInverse(self) -> "_Matrix4d":
                # Pure rigid-body inverse suffices for test (R^T and -t * R^T)
                rT = [[self.m[c][r] for c in range(3)] for r in range(3)]
                tx, ty, tz = self.m[3][0], self.m[3][1], self.m[3][2]
                it = [
                    -(tx * rT[0][c] + ty * rT[1][c] + tz * rT[2][c])
                    for c in range(3)
                ]
                return _Matrix4d([
                    [rT[0][0], rT[0][1], rT[0][2], 0.0],
                    [rT[1][0], rT[1][1], rT[1][2], 0.0],
                    [rT[2][0], rT[2][1], rT[2][2], 0.0],
                    [it[0], it[1], it[2], 1.0],
                ])

            def __mul__(self, other: "_Matrix4d") -> "_Matrix4d":
                out = [[0.0] * 4 for _ in range(4)]
                for r in range(4):
                    for c in range(4):
                        out[r][c] = sum(self.m[r][k] * other.m[k][c] for k in range(4))
                return _Matrix4d(out)

        class _Transform:
            def __init__(self, mat: _Matrix4d) -> None:
                self._mat = mat

            def GetScale(self) -> _Vec3d:
                return _Vec3d(self._mat.m[0][0], self._mat.m[1][1], self._mat.m[2][2])

        class _PrimSpec:
            def __init__(self, name: str, parent=None) -> None:
                self.name = name
                self.nameParent = parent
                self.properties: dict[str, object] = {}
                self.nameChildren: dict[str, "_PrimSpec"] = {}

        class _SessionLayer:
            def __init__(self) -> None:
                self.root = _PrimSpec("")

            def ensure_prim(self, path: str) -> _PrimSpec:
                cur = self.root
                for seg in [p for p in path.split("/") if p]:
                    if seg not in cur.nameChildren:
                        cur.nameChildren[seg] = _PrimSpec(seg, cur)
                    cur = cur.nameChildren[seg]
                return cur

            def GetPrimAtPath(self, path: str):
                cur = self.root
                for seg in [p for p in path.split("/") if p]:
                    cur = cur.nameChildren.get(seg)
                    if cur is None:
                        return None
                return cur

        class _Attr:
            def __init__(self, prim, name: str) -> None:
                self._prim = prim
                self._name = name

            def IsValid(self) -> bool:
                return True

            def Set(self, val) -> None:
                if self._prim._stage._edit_layer is self._prim._stage._sess:
                    ps = self._prim._stage._sess.ensure_prim(self._prim._path)
                    ps.properties[self._name] = val
                else:
                    self._prim._authored[self._name] = val

        class _Prim:
            def __init__(self, stage, path: str, local_m: _Matrix4d, world_m: _Matrix4d, parent=None) -> None:
                self._stage = stage
                self._path = path
                self._local_m = local_m
                self._world_m = world_m
                self._parent = parent
                self._authored: dict[str, object] = {}

            def IsValid(self) -> bool:
                return True

            def IsA(self, _cls) -> bool:
                return True

            def GetPath(self) -> str:
                return self._path

            def GetParent(self):
                return self._parent

            def CreateAttribute(self, name: str, _vtype, _custom: bool):
                return _Attr(self, name)

            def GetAttribute(self, name: str):
                return _Attr(self, name)

        class _Stage:
            def __init__(self) -> None:
                self._sess = _SessionLayer()
                self._edit_layer = None
                self._prims: dict[str, _Prim] = {}

            def GetSessionLayer(self):
                return self._sess

            def GetPrimAtPath(self, path: str):
                return self._prims.get(path)

        class _EditContext:
            def __init__(self, stage: _Stage, layer) -> None:
                self._stage = stage
                self._layer = layer
                self._prev = None

            def __enter__(self):
                self._prev = self._stage._edit_layer
                self._stage._edit_layer = self._layer

            def __exit__(self, *_exc):
                self._stage._edit_layer = self._prev

        class _Xformable:
            def __init__(self, prim: _Prim) -> None:
                self._prim = prim

            def GetLocalTransformation(self, _tc):
                return self._prim._local_m

        class _XformCache:
            def __init__(self, _tc) -> None:
                pass

            def GetLocalToWorldTransform(self, prim: _Prim):
                return prim._world_m

        fake_pxr = types.ModuleType("pxr")
        fake_gf = types.SimpleNamespace(Vec3d=_Vec3d, Quatd=_Quatd, Rotation=_Rotation, Matrix4d=_Matrix4d, Transform=_Transform)
        fake_sdf = types.SimpleNamespace(ValueTypeNames=types.SimpleNamespace(TokenArray="TokenArray", Matrix4d="Matrix4d"))
        fake_usd = types.SimpleNamespace(TimeCode=types.SimpleNamespace(Default=lambda: 0.0), EditContext=_EditContext)
        fake_usdgeom = types.SimpleNamespace(Xformable=_Xformable, XformCache=_XformCache)
        fake_pxr.Gf = fake_gf
        fake_pxr.Sdf = fake_sdf
        fake_pxr.Usd = fake_usd
        fake_pxr.UsdGeom = fake_usdgeom

        fake_pkg = types.ModuleType("isaac_radeon_stage_autoroute")
        fake_router_mod = types.ModuleType("isaac_radeon_stage_autoroute.ros2_og_router")
        fake_router_mod.RadeonOgSensorRouter = object

        ext_path = REPO_ROOT / "extensions/isaac.radeon.stage.autoroute/isaac_radeon_stage_autoroute/extension.py"
        with mock.patch.dict(
            sys.modules,
            {
                "omni": fake_omni,
                "omni.ext": fake_omni_ext,
                "omni.kit": fake_omni_kit,
                "omni.kit.app": fake_omni_kit_app,
                "omni.timeline": fake_omni_tl,
                "omni.usd": fake_omni_usd,
                "carb": fake_carb,
                "carb.settings": fake_carb_settings,
                "pxr": fake_pxr,
                "isaac_radeon_stage_autoroute": fake_pkg,
                "isaac_radeon_stage_autoroute.ros2_og_router": fake_router_mod,
            },
        ):
            spec = importlib.util.spec_from_file_location("isaac_radeon_stage_autoroute.extension", ext_path)
            assert spec and spec.loader
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)

            stage = _Stage()
            world_p = _Prim(stage, "/World", _Matrix4d(1.0), _Matrix4d(_Rotation(_Quatd(1, 0, 0, 0)), _Vec3d(10, 0, 0)))
            cube_local = _Matrix4d(1.0)
            cube_local.SetScale(_Vec3d(2.0, 2.0, 2.0))
            cube_p = _Prim(stage, "/World/DropCube", cube_local, cube_local, parent=world_p)
            stage._prims["/World"] = world_p
            stage._prims["/World/DropCube"] = cube_p

            class _FakeBodyQ:
                def __init__(self, rows) -> None:
                    self._rows = rows

                def numpy(self):
                    return self._rows

            ns = types.SimpleNamespace(
                initialized=True,
                playing=True,
                simulation_step_count=1,
                model=types.SimpleNamespace(body_label=["/World/DropCube"]),
                state_0=types.SimpleNamespace(body_q=_FakeBodyQ([[10.5, 1.0, 0.2, 0.0, 0.0, 0.0, 1.0]])),
            )

            bridge = mod._NewtonFabricToUsdBridge()
            # 1) Sync writes scaled local transform relative to parent (/World at x=10 -> local x=0.5) into Session Layer only
            self.assertTrue(bridge.sync(stage, newton_stage=ns))
            pspec = stage.GetSessionLayer().GetPrimAtPath("/World/DropCube")
            self.assertIsNotNone(pspec)
            self.assertEqual(pspec.properties["xformOpOrder"], ["xformOp:transform"])
            mat = pspec.properties["xformOp:transform"]
            self.assertAlmostEqual(mat.m[0][0], 2.0, places=5)
            self.assertAlmostEqual(mat.m[3][0], 0.5, places=5)
            self.assertAlmostEqual(mat.m[3][1], 1.0, places=5)
            self.assertAlmostEqual(mat.m[3][2], 0.2, places=5)
            self.assertEqual(cube_p._authored, {})

            # 2) Same step_count is a fast no-op
            self.assertFalse(bridge.sync(stage, newton_stage=ns))

            # 3) FSD enabled or env opt-out skips sync cleanly
            ns.simulation_step_count = 2
            fsd_state["val"] = True
            self.assertFalse(bridge.sync(stage, newton_stage=ns))
            fsd_state["val"] = False
            with mock.patch.dict(os.environ, {"ISAAC_RADEON_DISABLE_NEWTON_USD_SYNC": "1"}):
                self.assertFalse(bridge.sync(stage, newton_stage=ns))

            # 4) restore() removes Session-Layer overrides and prunes empty Session-Layer prim specs cleanly
            self.assertEqual(bridge.restore(stage), 1)
            self.assertIsNone(stage.GetSessionLayer().GetPrimAtPath("/World/DropCube"))

    def test_v0714_abi_v5_shader_and_launcher_parity_contracts(self) -> None:
        """Pin C ABI v5, GPU OpenCV distortion/clipping/spot-focus/leftHanded shader, and launcher parity."""
        capi_h = (REPO_ROOT / "plugins/hdRadeonPathTracer/radeon_pathtracer_capi.h").read_text(encoding="utf-8")
        capi_cpp = (REPO_ROOT / "plugins/hdRadeonPathTracer/radeon_pathtracer_capi.cpp").read_text(encoding="utf-8")
        shader = "\n".join(
            (REPO_ROOT / "shaders" / rel).read_text(encoding="utf-8")
            for rel in (
                "radeon-pathtracer.comp",
                "include/pt_common.glsl",
                "include/pt_bsdf.glsl",
                "include/pt_material.glsl",
            )
        )
        renderer = (REPO_ROOT / "compat/isaaclab_radeon_renderer.py").read_text(encoding="utf-8")
        env_sh = (REPO_ROOT / "scripts/radeon-compat-env.sh").read_text(encoding="utf-8")
        dockerfile = (REPO_ROOT / "docker/Dockerfile.isaac-radeon-overlay").read_text(encoding="utf-8")

        self.assertIn("#define RPT_ABI_VERSION 5u", capi_h)
        for token in (
            "rpt_set_camera_distortion",
            "rpt_set_camera_clip_range",
            "max_fov_rad",
            "near_clip",
            "far_clip",
        ):
            self.assertIn(token, capi_h)
        self.assertIn("rpt_set_camera_distortion", capi_cpp)
        self.assertIn("rpt_set_camera_clip_range", capi_cpp)
        self.assertIn("rpt_set_camera_distortion", renderer)
        self.assertIn("rpt_set_camera_clip_range", renderer)
        # Shader OpenCV Pinhole (model=1) & Fisheye (model=2), clip range, spot focus
        self.assertIn("int lensModel = int(uCam.lensMeta.x + 0.5);", shader)
        self.assertIn("if (lensModel == 2)", shader)
        self.assertIn("uCam.clipRange.x", shader)
        self.assertIn("float coneAttenuation(float cosOffAxis, float halfAngleRad, float softness, float focus)", shader)

        # Default Replicator + Sensor compat in both host env script and Docker overlay
        self.assertIn("ISAAC_RADEON_REPLICATOR_COMPAT", env_sh)
        self.assertIn("ISAAC_RADEON_REPLICATOR_COMPAT=1", dockerfile)

        # Launcher parity across fabric & streaming launchers
        for launcher_name in ("isaac-sim.fabric.sh", "isaac-sim.streaming.sh"):
            src = (REPO_ROOT / launcher_name).read_text(encoding="utf-8")
            self.assertIn("--radeon-pathtracer", src, f"{launcher_name} missing --radeon-pathtracer")
            self.assertIn("ensure-hd-radeon-pathtracer.sh", src, f"{launcher_name} missing auto-build hook")

    def test_v0714_experimental_rtx_overlay_replicator_and_ros2_router(self) -> None:
        """Verify experimental RTX overlay exports, BasicWriter disk output, RenderProduct USD prim, and ROS2 OG specs."""
        import tempfile
        import types
        import numpy as np

        sys.path.insert(0, str(REPO_ROOT / "compat" / "python"))
        import isaac_radeon_rtx_sdg as sdg
        import isaac_radeon_sensors as sens

        # 1. patch_loaded_experimental_rtx_module preserves upstream symbols & exports registry APIs
        fake_mod = types.ModuleType("isaacsim.sensors.experimental.rtx")
        fake_mod.UPSTREAM_SENTINEL = "preserved"
        sdg.patch_loaded_experimental_rtx_module(fake_mod)
        self.assertEqual(fake_mod.UPSTREAM_SENTINEL, "preserved")
        for sym in (
            "RtxCamera",
            "CameraSensor",
            "TiledCameraSensor",
            "Lidar",
            "LidarSensor",
            "register_writer_spec",
            "unregister_writer_spec",
            "register_annotator_spec",
            "unregister_annotator_spec",
            "SUPPORTED_LIDAR_CONFIGS",
        ):
            self.assertTrue(hasattr(fake_mod, sym), f"missing experimental RTX export: {sym}")

        # Registry roundtrip works cleanly
        fake_mod.register_writer_spec("test_custom_writer", {"node": "dummy"})
        self.assertIn("test_custom_writer", sdg.WRITER_SPEC)
        fake_mod.unregister_writer_spec("test_custom_writer")
        self.assertNotIn("test_custom_writer", sdg.WRITER_SPEC)

        # 2. RadeonBasicWriter + RadeonDiskBackend writes non-empty RGB PNG + JSON + NPY
        with tempfile.TemporaryDirectory() as td:
            cam = sens.RadeonCamera("/World/TestCam", resolution=(16, 12))
            v0 = np.array([[-1.0, -1.0, -2.0]], dtype=np.float32)
            v1 = np.array([[1.0, -1.0, -2.0]], dtype=np.float32)
            v2 = np.array([[0.0, 1.0, -2.0]], dtype=np.float32)
            cam._override_triangles = (v0, v1, v2)
            rp = sens.RadeonRenderProduct(cam, resolution=(16, 12))
            writer = sdg.RadeonBasicWriter()
            writer.initialize(
                output_dir=td,
                rgb=True,
                distance_to_image_plane=True,
                bounding_box_2d_tight=True,
                bounding_box_2d_loose=True,
                bounding_box_3d=True,
                motion_vectors=True,
            )
            writer.attach([rp])
            writer.write()
            files = {p.name for p in Path(td).iterdir()}
            self.assertIn("rgb_0000.png", files)
            self.assertIn("distance_to_image_plane_0000.npy", files)
            self.assertIn("bounding_box_2d_tight_0000.npy", files)
            self.assertIn("bounding_box_2d_loose_0000.npy", files)
            self.assertIn("bounding_box_3d_0000.npy", files)
            self.assertIn("motion_vectors_0000.npy", files)
            self.assertGreater((Path(td) / "rgb_0000.png").stat().st_size, 64)
            writer.detach()

        # 3. RadeonReplicatorAnnotator honors default device & explicit override
        ann = sens.RadeonAnnotatorRegistry.get_annotator("rgb", device="cpu")
        self.assertEqual(ann._default_device, "cpu")
        self.assertTrue(hasattr(sens.RadeonRenderProduct, "_ensure_usd_render_product"))

        # 4. ROS 2 OG router supports PointCloud2, extra camera AOVs, and SDGPipeline gate step
        router_src = (
            REPO_ROOT / "extensions/isaac.radeon.stage.autoroute/isaac_radeon_stage_autoroute/ros2_og_router.py"
        ).read_text(encoding="utf-8")
        for token in (
            "ROS2RtxLidarHelper",
            "distance_to_camera_topic",
            "normals_topic",
            "semantic_topic",
            "instance_id_topic",
            "LdrColorSD",
            "DistanceToImagePlaneSD",
            "PostProcessDispatch",
            "equidistant",
            "rational_polynomial",
        ):
            self.assertIn(token, router_src)

        # 5. Newton zero-extent Box collider Session-Layer auto-sanitization present in extension.py
        ext_src = (
            REPO_ROOT / "extensions/isaac.radeon.stage.autoroute/isaac_radeon_stage_autoroute/extension.py"
        ).read_text(encoding="utf-8")
        self.assertIn("def _sanitize_newton_zero_extent_colliders", ext_src)
        self.assertIn("stage.GetSessionLayer()", ext_src)

    def test_pathtracer_v0714_grain_and_upscale_aa_guards(self) -> None:
        pt_src = "\n".join(
            (REPO_ROOT / "shaders" / rel).read_text(encoding="utf-8")
            for rel in (
                "radeon-pathtracer.comp",
                "include/pt_common.glsl",
                "include/pt_bsdf.glsl",
                "include/pt_material.glsl",
            )
        )
        den_src = (
            (REPO_ROOT / "shaders/radeon-pathtracer-denoise.comp").read_text(encoding="utf-8")
            + "\n"
            + (REPO_ROOT / "shaders/include/denoise_common.glsl").read_text(encoding="utf-8")
        )
        aa_src = (REPO_ROOT / "shaders/radeon-pathtracer-aa.comp").read_text(encoding="utf-8")
        vk_src = read_vk_engine_sources()

        # 1. Macro-blended G-buffer normal prevents high-frequency bump maps from shattering SVGF/temporal reprojection
        self.assertIn("vec3 Nmacro = Nface;", pt_src)
        self.assertIn("normalize(mix(Nmacro, Nface, 0.28))", pt_src)
        # 2. Glossy dielectric specular bounce floor cuts low-SPP floor reflection variance without extra rays
        self.assertIn("float minDielectricSpec = mix(0.32, 0.15, smoothstep(0.10, 0.55, effRough));", pt_src)
        # 3. SVGF sentinel specular hit-distance guard + mirror/clear-glass-preserving smoothstep blend
        self.assertIn("if (hitDist0 < 500.0 && sHitDist < 500.0)", den_src)
        self.assertIn("smoothstep(0.022, 0.055, rough)", den_src)
        self.assertIn("if (rough < 0.025) return 0.0;", den_src)
        # 4. Contrast- & noise-gated RCAS + full scaled-frame FXAA edge search
        self.assertIn("float edgeGate = smoothstep(0.035, 0.10, localContrast);", aa_src)
        self.assertIn("const float kUpSteps[10]", aa_src)
        # 5. Keep full 5-pass blend=1.0 SVGF through 64 SPP for classic A-Trous (avoid premature raw noise re-injection)
        self.assertIn("((nextAccumSamples < 64u) ? 5 : ((nextAccumSamples < 128u) ? 4 : 3))", vk_src)
        self.assertIn("const float blend = (nextAccumSamples < 64u)", vk_src)

        # 6. Outdoor DistantLight-only scenes in kitless renderer must preserve sky dome tint (matching HdRadeonPathTracer)
        usd_extract_src = (REPO_ROOT / "compat/radeon_renderer/usd_extract.py").read_text(encoding="utf-8")
        self.assertIn("if lights and not has_dome and not has_distant:", usd_extract_src)

        # 7. RadeonCamera.initialize() must never overwrite existing non-Camera prims (e.g. Xform/OmniLidar) or clobber their pose
        sens_src = (REPO_ROOT / "compat/python/isaac_radeon_sensors.py").read_text(encoding="utf-8")
        self.assertIn("existed_any = bool(existing and existing.IsValid())", sens_src)
        self.assertIn("if existed_any and not self._explicit_pose:", sens_src)

    def test_pathtracer_v0715_degrain_and_convergence_fixes(self) -> None:
        """Regression contract for v0.7.15 SVGF/ReSTIR/RCAS/scene-sync/OIDN de-graining fixes."""
        pt_src = "\n".join(
            (REPO_ROOT / "shaders" / rel).read_text(encoding="utf-8")
            for rel in (
                "radeon-pathtracer.comp",
                "include/pt_common.glsl",
                "include/pt_bsdf.glsl",
                "include/pt_material.glsl",
                "include/pbr_ggx.glsl",
            )
        )
        den_src = (
            (REPO_ROOT / "shaders/radeon-pathtracer-denoise.comp").read_text(encoding="utf-8")
            + "\n"
            + (REPO_ROOT / "shaders/include/denoise_common.glsl").read_text(encoding="utf-8")
        )
        gi_src = (REPO_ROOT / "shaders/radeon-pathtracer-restir-gi.comp").read_text(encoding="utf-8")
        aa_src = (REPO_ROOT / "shaders/radeon-pathtracer-aa.comp").read_text(encoding="utf-8")
        vk_src = read_vk_engine_sources()
        cpp_src = read_hydra_sources()

        # 1. SVGF Pass-0 fixes: variance read from moments (never histLen), exact scalar-luma variance,
        #    projective 1/z tangent-plane depth for oblique floors, Pass-0 neighbor firefly clamp, frosted glass support.
        self.assertIn("diffVar0 = max(mom.y - mom.x * mom.x, 0.0) / diffHistLen;", den_src)
        self.assertIn("specVar0 = max(mom.w - mom.z * mom.z, 0.0) / specHistLen;", den_src)
        self.assertIn("max(sMom.y - sMom.x * sMom.x, 0.0) / max(dTap.a, 1.0)", den_src)
        self.assertIn("max(sMom.w - sMom.z * sMom.z, 0.0) / max(sTap.a, 1.0)", den_src)
        self.assertIn("float invZ0 = 1.0 / max(z0, 1e-3);", den_src)
        self.assertIn("float invZExp = invZ0 + dInvZdx * float(ox) + dInvZdy * float(oy);", den_src)
        self.assertIn("if (dx == 0 && dy == 0) continue;", den_src)
        self.assertIn("vec3 dCol = (isFirstPass && hasDiffNbClamp) ? min(dTap.rgb, hiDiffNb) : dTap.rgb;", den_src)
        self.assertIn("vec3 sCol = (isFirstPass && hasSpecNbClamp) ? min(sTap.rgb, hiSpecNb) : sTap.rgb;", den_src)
        self.assertIn("if (rough < 0.04) return 4.0;", den_src)
        self.assertIn("glassChromaWeight(", den_src)

        # 2. Path tracer core fixes: camera-center Euclidean depth, metallic demod floor 0.28 + 48.0 clamp,
        #    full-avalanche hashU32 RNG, bounce-1 ReSTIR-DI emissive mesh dedup, unbiased ReSTIR-GI P_elig normalization.
        self.assertIn("primaryCamDist = isOrtho ? tHit : length(hitPos - vInvView[3].xyz);", pt_src)
        self.assertIn("mix(vec3(1.0), max(albedo, vec3(0.28)), metallic);", pt_src)
        self.assertIn("if (dsLum > 48.0) dirSpecDemod *= (48.0 / dsLum);", pt_src)
        self.assertIn("uint hashU32(uint v)", pt_src)
        self.assertIn("else if (bounce == 1u && prevUsedRestir && sceneHasMeshLights && !prevWasDelta)", pt_src)
        self.assertIn("float giProbActive = 1.0 - pow(clamp(1.0 - diffProb, 0.0, 0.999), float(spp));", pt_src)

        # 3. ReSTIR-GI spatial anti-blotch radius & M-feedback + full-avalanche RNG
        self.assertIn("uint hashU32(uint v)", gi_src)
        self.assertIn("float radiusPx = (pc.frameIdx > 4u) ? 10.0 : 16.0;", gi_src)
        self.assertIn("float finalM = min(mSelf + 0.25 * neighborMSum, 10.0);", gi_src)

        # 4. Contrast-gated RCAS eliminates flat-surface grain amplification while keeping edge sharpness
        self.assertIn("float localContrast = srgbLuma(mx4 - mn4);", aa_src)
        self.assertIn("float edgeGate = smoothstep(0.035, 0.10, localContrast);", aa_src)

        # 5. Scene-sync no-op early-out, direct renderPass moving-camera auto-reset, and 64+ SPP converged-only auto OIDN
        self.assertIn("bool anyTransformChanged = false;", vk_src)
        self.assertIn("if (vpDiff > 1e-5f) {", vk_src)
        self.assertIn("const bool isOidnCheckpoint = (isConvergedFrame && nextAccumSamples >= 64u) ||", vk_src)

        # 6. Hydra MDL float()/int()/bool() default parser, float-tolerance camera compare, and production/cinematic presets
        self.assertIn('val.rfind("float(", 0) == 0 || val.rfind("int(", 0) == 0', cpp_src)
        self.assertIn("auto mat4Close = [](const GfMatrix4d& a, const GfMatrix4d& b)", cpp_src)
        self.assertIn('p == "production"', cpp_src)
        self.assertIn('p == "cinematic"', cpp_src)

    def test_generic_uv_primvar_discovery_and_scale_safe_auto_uv(self) -> None:
        cpp_src = read_hydra_sources()
        vk_src = read_vk_engine_sources()
        sdg_src = (REPO_ROOT / "compat/python/isaac_radeon_rtx_sdg.py").read_text(encoding="utf-8")

        # 1. Generic Hydra primvar discovery (st_0/st_1/textureCoordinate role + indexed expansion + exact interpolation)
        self.assertIn("sceneDelegate->GetPrimvarDescriptors(id, interp)", cpp_src)
        self.assertIn("HdPrimvarRoleTokens->textureCoordinate", cpp_src)
        self.assertIn("sceneDelegate->GetIndexedPrimvar(id, tok, &indices)", cpp_src)
        for token in ('"st_0"', '"uv_0"', '"primvars:st_0"', '"texcoord_0"', '"st_1"', '"uv_1"', '"primvars:st_1"'):
            self.assertIn(token, cpp_src)
        self.assertIn("_rawUvsInterp == HdInterpolationFaceVarying && uvMatchesFvi", cpp_src)
        self.assertIn("_rawUvs1Interp == HdInterpolationFaceVarying && uv1MatchesFvi", cpp_src)
        self.assertIn('s == "st_1"', cpp_src)

        # 2. Scale-safe bbox-normalized computeAutoUv prevents cm/mm-scale over-tiling
        self.assertIn("autoUvScale = 1.0f / maxExt;", vk_src)
        self.assertIn("const float lx = px - cx;", vk_src)
        self.assertIn("u = lx * scale + 0.5f;", vk_src)

        # 3. Kitless SDG loader mirrors st_0 / uv_0 / textureCoordinate discovery
        self.assertIn('"primvars:st_0"', sdg_src)
        self.assertIn('pv.GetRoleName() == "textureCoordinate"', sdg_src)
        self.assertIn("pv.ComputeFlattened()", sdg_src)


if __name__ == "__main__":
    unittest.main()
