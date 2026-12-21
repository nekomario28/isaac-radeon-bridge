# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline unit tests for scripts/bench-telemetry.py (zero GPU required)."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_bench_telemetry():
    spec = importlib.util.spec_from_file_location("bench_telemetry", REPO_ROOT / "scripts" / "bench-telemetry.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_fake_drm(root: Path) -> tuple[Path, Path]:
    igpu = root / "card0" / "device"
    dgpu = root / "card1" / "device"
    igpu.mkdir(parents=True)
    dgpu.mkdir(parents=True)
    (igpu / "vendor").write_text("0x1002\n", encoding="utf-8")
    (igpu / "device").write_text("0x13c0\n", encoding="utf-8")
    (igpu / "gpu_busy_percent").write_text("5\n", encoding="utf-8")
    (igpu / "mem_info_vram_used").write_text(str(64 * 1024 * 1024) + "\n", encoding="utf-8")
    (igpu / "mem_info_vram_total").write_text(str(512 * 1024 * 1024) + "\n", encoding="utf-8")

    (dgpu / "vendor").write_text("0x1002\n", encoding="utf-8")
    (dgpu / "device").write_text("0x747e\n", encoding="utf-8")
    (dgpu / "gpu_busy_percent").write_text("87\n", encoding="utf-8")
    (dgpu / "mem_info_vram_used").write_text(str(2048 * 1024 * 1024) + "\n", encoding="utf-8")
    (dgpu / "mem_info_vram_total").write_text(str(16368 * 1024 * 1024) + "\n", encoding="utf-8")
    (dgpu / "pp_dpm_sclk").write_text("0: 500Mhz\n1: 2124Mhz *\n", encoding="utf-8")
    hm = dgpu / "hwmon" / "hwmon2"
    hm.mkdir(parents=True)
    (hm / "temp1_input").write_text("64000\n", encoding="utf-8")
    (hm / "power1_average").write_text("215500000\n", encoding="utf-8")
    return igpu, dgpu


class TestBenchTelemetry(unittest.TestCase):
    def test_detect_selects_dgpu_by_vram_and_honors_explicit_pci_id(self) -> None:
        mod = _load_bench_telemetry()
        with tempfile.TemporaryDirectory() as td:
            igpu, dgpu = _make_fake_drm(Path(td))
            picked = mod.detect_radeon_drm_device(drm_root=Path(td), preferred_pci_id="")
            self.assertEqual(picked, dgpu)
            picked_igpu = mod.detect_radeon_drm_device(drm_root=Path(td), preferred_pci_id="1002:13c0!")
            self.assertEqual(picked_igpu, igpu)

    def test_sample_and_summarize_metrics(self) -> None:
        mod = _load_bench_telemetry()
        with tempfile.TemporaryDirectory() as td:
            _, dgpu = _make_fake_drm(Path(td))
            s0 = mod.sample_device(dgpu)
            self.assertEqual(s0["busy_pct"], 87)
            self.assertAlmostEqual(s0["vram_used_mib"], 2048.0, places=2)
            self.assertEqual(s0["sclk_mhz"], 2124)
            self.assertAlmostEqual(s0["temp_c"], 64.0, places=1)
            self.assertAlmostEqual(s0["power_w"], 215.5, places=1)

            baseline = {"vram_used_mib": 1024.0, "vram_total_mib": 16368.0}
            samples = [
                {"busy_pct": 40, "cpu_busy_pct": 25.0, "vram_used_mib": 1536.0, "vram_total_mib": 16368.0, "sclk_mhz": 1800, "temp_c": 58.0, "power_w": 150.0},
                {"busy_pct": 90, "cpu_busy_pct": 55.0, "vram_used_mib": 2560.0, "vram_total_mib": 16368.0, "sclk_mhz": 2124, "temp_c": 65.0, "power_w": 220.0},
                {"busy_pct": 80, "cpu_busy_pct": 40.0, "vram_used_mib": 2048.0, "vram_total_mib": 16368.0, "sclk_mhz": 2000, "temp_c": 62.0, "power_w": 190.0},
            ]
            summary = mod.summarize_samples(samples, baseline)
            self.assertEqual(summary["sample_count"], 3)
            self.assertAlmostEqual(summary["cpu_busy_mean_pct"], 40.0, places=1)
            self.assertEqual(summary["cpu_busy_max_pct"], 55.0)
            self.assertAlmostEqual(summary["gpu_busy_mean_pct"], 70.0, places=1)
            self.assertEqual(summary["gpu_busy_max_pct"], 90.0)
            self.assertAlmostEqual(summary["vram_baseline_mib"], 1024.0, places=2)
            self.assertAlmostEqual(summary["vram_peak_mib"], 2560.0, places=2)
            self.assertAlmostEqual(summary["vram_delta_peak_mib"], 1536.0, places=2)
            self.assertEqual(summary["sclk_max_mhz"], 2124)
            self.assertAlmostEqual(summary["gpu_temp_max_c"], 65.0, places=1)

    def test_cli_roundtrip_and_exit_code_propagation(self) -> None:
        mod = _load_bench_telemetry()
        with tempfile.TemporaryDirectory() as td:
            drm = Path(td) / "drm"
            _make_fake_drm(drm)
            out_json = Path(td) / "receipt.json"
            rc = mod.main(
                [
                    "--drm-root",
                    str(drm),
                    "--interval-ms",
                    "20",
                    "--json-out",
                    str(out_json),
                    "--",
                    sys.executable,
                    "-c",
                    "import time; time.sleep(0.05)",
                ]
            )
            self.assertEqual(rc, 0)
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(data["returncode"], 0)
            self.assertEqual(data["pci_device"], "0x747e")
            self.assertGreaterEqual(data["telemetry"]["sample_count"], 1)

            rc_fail = mod.main(
                [
                    "--drm-root",
                    str(drm),
                    "--interval-ms",
                    "20",
                    "--",
                    sys.executable,
                    "-c",
                    "raise SystemExit(7)",
                ]
            )
            self.assertEqual(rc_fail, 7)


if __name__ == "__main__":
    unittest.main()
