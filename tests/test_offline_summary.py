import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/summarize-offline-audit.py"


class OfflineSummaryTests(unittest.TestCase):
    def run_summary(self, unresolved):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "native-deps.json").write_text(json.dumps({
                "strong_unresolved_sonames": unresolved,
            }))
            (d / "usd-runtime.json").write_text(json.dumps({
                "complete_core_count": 1,
                "storm_vulkan_candidate_count": 1,
            }))
            (d / "native-sensor-backend.json").write_text(json.dumps({
                "direct_binding_candidate": True,
                "native_backend_looks_cuda_free": False,
                "summary": {
                    "binding_cuda_hardlink_count": 0,
                    "backend_cuda_hardlink_count": 1,
                },
            }))
            (d / "provider-sdk.txt").write_text("PROVIDER_SDK_HEADERS=PASS\n")
            cp = subprocess.run(
                [sys.executable, str(SCRIPT), str(d)],
                capture_output=True, text=True, check=True,
            )
            return json.loads(cp.stdout)

    def test_nvidia_only_missing_is_not_host_blocker(self):
        out = self.run_summary(["libcuda.so.1", "libnvoptix.so.1"])
        self.assertEqual(out["status"], "COMPLETE")
        self.assertEqual(out["host_abi_unresolved_sonames"], [])
        self.assertEqual(out["expected_nvidia_unresolved_sonames"], ["libcuda.so.1", "libnvoptix.so.1"])

    def test_libxml2_is_host_blocker(self):
        out = self.run_summary(["libcuda.so.1", "libxml2.so.2"])
        self.assertEqual(out["status"], "COMPLETE_WITH_BLOCKERS")
        self.assertEqual(out["host_abi_unresolved_sonames"], ["libxml2.so.2"])


if __name__ == "__main__":
    unittest.main()
