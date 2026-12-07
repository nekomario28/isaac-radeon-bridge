import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASSIFIER = ROOT / "scripts/classify-live-imu-probe.py"

def classify(text):
    with tempfile.NamedTemporaryFile("w", delete=False) as f:
        f.write(text)
        path = f.name
    cp = subprocess.run([sys.executable, str(CLASSIFIER), path], check=True, capture_output=True, text=True)
    Path(path).unlink(missing_ok=True)
    return json.loads(cp.stdout)

class LiveImuClassifierTests(unittest.TestCase):
    def test_pass(self):
        out = classify(
            'PROFILE=cpu-provider-imu-live\n'
            'CPU_PROVIDER_IMU_LIVE_PROBE={"official_imu_live_ready":true}\n'
            'RUNNER_EXIT_CODE=0\n'
        )
        self.assertEqual(out["classification"], "PASS_CPU_PROVIDER_OFFICIAL_IMU_LIVE")

    def test_block(self):
        out = classify(
            'PROFILE=cpu-provider-imu-live\n'
            'CPU_PROVIDER_IMU_LIVE_PROBE={"official_imu_live_ready":false}\n'
            'RUNNER_EXIT_CODE=16\n'
        )
        self.assertEqual(out["classification"], "BLOCK_CPU_PROVIDER_OFFICIAL_IMU_LIVE")

if __name__ == "__main__":
    unittest.main()
