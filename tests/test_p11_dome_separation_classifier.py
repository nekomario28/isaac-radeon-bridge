#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
CLASSIFIER = ROOT / "scripts" / "classify-p11-dome-separation.py"
PREFIX = "P11_DOME_SEPARATION="


def receipt(*, illumination: bool, background: bool) -> dict:
    return {
        "claim_scope": "P11_DOME_SEPARATED_LDR_CONTROL",
        "app_ready": True,
        "renderer_is_pxr": True,
        "storm_selected": True,
        "file_backed_dome_control": True,
        "camera_selected": True,
        "illumination_measurement_complete": True,
        "camera_background_measurement_complete": True,
        "dome_illumination_observed": illumination,
        "dome_camera_background_observed": background,
        "hdr_dynamic_range_proven": False,
        "real_hdri_asset_proven": False,
        "evidence_complete": True,
    }


class DomeSeparationClassifierTests(unittest.TestCase):
    def classify(self, payload: dict):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dome.log"
            path.write_text(PREFIX + json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(CLASSIFIER), str(path)],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            return proc, json.loads(proc.stdout)

    def test_both_observed_passes(self):
        proc, out = self.classify(receipt(illumination=True, background=True))
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(out["illumination_result"], "OBSERVED")
        self.assertEqual(out["camera_background_result"], "OBSERVED")

    def test_negative_renderer_behavior_is_valid_evidence(self):
        proc, out = self.classify(receipt(illumination=False, background=False))
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(out["classification"], "PASS_P11_DOME_SEPARATION_EVIDENCE")
        self.assertEqual(out["illumination_result"], "NOT_OBSERVED")
        self.assertEqual(out["camera_background_result"], "NOT_OBSERVED")

    def test_incomplete_measurement_fails(self):
        payload = receipt(illumination=True, background=False)
        payload["camera_background_measurement_complete"] = False
        payload["evidence_complete"] = False
        proc, out = self.classify(payload)
        self.assertEqual(proc.returncode, 2)
        self.assertFalse(out["measurement_evidence_complete"])

    def test_hdr_overclaim_fails(self):
        payload = receipt(illumination=True, background=True)
        payload["hdr_dynamic_range_proven"] = True
        proc, out = self.classify(payload)
        self.assertEqual(proc.returncode, 2)
        self.assertFalse(out["no_hdr_overclaim"])

    def test_capture_error_fails(self):
        payload = receipt(illumination=True, background=True)
        payload["capture_error"] = "synthetic"
        proc, out = self.classify(payload)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("synthetic", out["error"])


if __name__ == "__main__":
    unittest.main()
