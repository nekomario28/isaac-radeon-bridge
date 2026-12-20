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
            "albedo_tex",
            "normal_tex",
            "roughness_tex",
            "rpt_get_stats_v2",
        ):
            self.assertIn(sym, py_src)


if __name__ == "__main__":
    unittest.main()
