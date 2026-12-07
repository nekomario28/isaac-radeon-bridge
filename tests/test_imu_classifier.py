import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASSIFIER = ROOT / "scripts/classify-imu-probe.py"


def classify(text):
    with tempfile.NamedTemporaryFile("w", delete=False) as f:
        f.write(text)
        path = f.name
    cp = subprocess.run(
        [sys.executable, str(CLASSIFIER), path],
        check=True,
        capture_output=True,
        text=True,
    )
    Path(path).unlink(missing_ok=True)
    return json.loads(cp.stdout)


class ImuClassifierTests(unittest.TestCase):
    def test_pass(self):
        out = classify(
            'PROFILE=cpu-provider-imu\n'
            'CPU_PROVIDER_IMU_PROBE={"official_imu_static_ready":true,'
            '"valid_readings":true,"time_positive":true,'
            '"static_no_gravity_ok":true,"gravity_z_ok":true,'
            '"angular_velocity_zero_ok":true,"orientation_identity_ok":true}\n'
            'RUNNER_EXIT_CODE=0\n'
        )
        self.assertEqual(out["classification"], "PASS_CPU_PROVIDER_OFFICIAL_IMU_STATIC")

    def test_failure(self):
        out = classify(
            'PROFILE=cpu-provider-imu\n'
            'CPU_PROVIDER_IMU_PROBE={"official_imu_static_ready":false,'
            '"valid_readings":false}\nRUNNER_EXIT_CODE=15\n'
        )
        self.assertEqual(out["classification"], "BLOCK_CPU_PROVIDER_OFFICIAL_IMU_STATIC")

    def test_missing_marker(self):
        out = classify('PROFILE=cpu-provider-imu\nRUNNER_EXIT_CODE=0\n')
        self.assertEqual(out["classification"], "BLOCK_IMU_PROBE_MARKER_MISSING")

    def test_nonzero_runner_blocks_marker_pass(self):
        out = classify(
            'CPU_PROVIDER_IMU_PROBE={"official_imu_static_ready":true,'
            '"valid_readings":true,"time_positive":true,'
            '"static_no_gravity_ok":true,"gravity_z_ok":true,'
            '"angular_velocity_zero_ok":true,"orientation_identity_ok":true}\n'
            'RUNNER_EXIT_CODE=124\n'
        )
        self.assertEqual(out["classification"], "BLOCK_RUNNER_NONZERO_AFTER_PASS_MARKER")


if __name__ == "__main__":
    unittest.main()
