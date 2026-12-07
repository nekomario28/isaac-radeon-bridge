import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASSIFIER = ROOT / "scripts/classify-first-failure.py"

def classify(line):
    with tempfile.NamedTemporaryFile("w", delete=False) as f:
        f.write(line + "\n")
        path = f.name
    cp = subprocess.run(
        [sys.executable, str(CLASSIFIER), path],
        check=True,
        capture_output=True,
        text=True,
    )
    Path(path).unlink(missing_ok=True)
    return json.loads(cp.stdout)

class ClassifierTests(unittest.TestCase):
    def test_core_pass(self):
        out = classify(
            'PXR_CORE_PROBE={"app_ready":true,"renderer_is_pxr":true,'
            '"storm_selected":true,"multitick_off":true,'
            '"extension_enumeration_error":null,"unexpected_nvidia_extensions":[],"storm_plug_discovered":true,"storm_plug_loaded":true}'
        )
        self.assertEqual(out["classification"], "PASS_PXR_CORE_CLEAN")

    def test_core_explicit_failure_does_not_fall_through(self):
        out = classify(
            'PXR_CORE_PROBE={"app_ready":true,"renderer_is_pxr":true,'
            '"storm_selected":true,"multitick_off":true,'
            '"extension_enumeration_error":"boom","unexpected_nvidia_extensions":[]}'
        )
        self.assertEqual(out["classification"], "BLOCK_PXR_CORE_PROBE")

    def test_viewport_pass_and_fail(self):
        passed = classify(
            'PXR_VIEWPORT_PROBE={"app_ready":true,"renderer_is_pxr":true,'
            '"storm_selected":true,"multitick_off":true,'
            '"scene_authored":true,"frame_cube_ok":true,"capture_png_valid":true,"capture_non_uniform":true,"capture_has_authored_red":true,"capture_bytes":1000}'
        )
        failed = classify(
            'PXR_VIEWPORT_PROBE={"app_ready":true,"renderer_is_pxr":true,'
            '"storm_selected":true,"multitick_off":true,'
            '"capture_png_valid":false,"capture_bytes":0}'
        )
        self.assertEqual(passed["classification"], "PASS_PXR_VIEWPORT_CAPTURE")
        self.assertEqual(failed["classification"], "BLOCK_PXR_VIEWPORT_CAPTURE")

    def test_physx_pass_and_fail(self):
        passed = classify(
            'LOWLEVEL_PHYSX_PROBE={"app_ready":true,"attached_stage":true,"scene_query":true,'
            '"raycast_hit":true,"expected_distance_about_4m":true}'
        )
        failed = classify(
            'LOWLEVEL_PHYSX_PROBE={"app_ready":true,"attached_stage":true,"scene_query":true,'
            '"raycast_hit":false,"expected_distance_about_4m":false}'
        )
        self.assertEqual(passed["classification"], "PASS_LOWLEVEL_PHYSX_RAYCAST")
        self.assertEqual(failed["classification"], "BLOCK_LOWLEVEL_PHYSX_RAYCAST")

    def test_expected_marker_missing_beats_app_ready_fallback(self):
        out = classify("PROFILE=storm-core\n[1.0s] app ready\nRUNNER_EXIT_CODE=0")
        self.assertEqual(out["classification"], "BLOCK_PROBE_MARKER_MISSING")

    def test_sensory_fallback_only(self):
        out = classify(
            'PROFILE=sensory-base\n'
            'SENSORY_PROBE_JSON={"app_ready":true,"fallback_ready":true,'
            '"highlevel_physics_ready":false}\nRUNNER_EXIT_CODE=0'
        )
        self.assertEqual(out["classification"], "PASS_SENSORY_FALLBACK_ONLY")

    def test_base_structured_pass_with_cuda_residual(self):
        out = classify(
            'PROFILE=isaac-base-compat\n'
            'Warning: libcuda.so.1: cannot open shared object file: No such file or directory\n'
            'BASE_COMPAT_PROBE={"app_ready":true,"renderer_is_pxr":true,'
            '"storm_selected":true,"multitick_off":true,'
            '"extension_enumeration_error":null}\nRUNNER_EXIT_CODE=0'
        )
        self.assertEqual(out["classification"], "PASS_BASE_PXR_WITH_RESIDUALS")

    def test_nonzero_runner_blocks_pass_marker(self):
        out = classify(
            'PROFILE=physx-minimal\n'
            'LOWLEVEL_PHYSX_PROBE={"app_ready":true,"attached_stage":true,"scene_query":true,'
            '"raycast_hit":true,"expected_distance_about_4m":true}\n'
            'RUNNER_EXIT_CODE=124'
        )
        self.assertEqual(out["classification"], "BLOCK_RUNNER_NONZERO_AFTER_PASS_MARKER")

    def test_precache_pass(self):
        out = classify('PROFILE=precache-storm-core\nRUNNER_EXIT_CODE=0')
        self.assertEqual(out["classification"], "PASS_PRECACHE")

    def test_failed_marker_keeps_specific_class_even_with_nonzero_runner(self):
        out = classify(
            'PROFILE=storm-window\n'
            'PXR_VIEWPORT_PROBE={"app_ready":true,"renderer_is_pxr":true,'
            '"storm_selected":true,"multitick_off":true,'
            '"scene_authored":true,"frame_cube_ok":true,'
            '"capture_png_valid":false,"capture_non_uniform":false,'
            '"capture_has_authored_red":false,"capture_bytes":0}\n'
            'RUNNER_EXIT_CODE=3'
        )
        self.assertEqual(out["classification"], "BLOCK_PXR_VIEWPORT_CAPTURE")

    def test_precache_failure_is_specific(self):
        out = classify('PROFILE=precache-storm-core\nRUNNER_EXIT_CODE=124')
        self.assertEqual(out["classification"], "BLOCK_PRECACHE")

    def test_native_sensor_binding_pass(self):
        out = classify(
            'PROFILE=native-sensor-binding\n'
            'NATIVE_SENSOR_BINDING_PROBE={"direct_native_sensor_ready":true,'
            '"all_interfaces_acquired":true}\nRUNNER_EXIT_CODE=0'
        )
        self.assertEqual(out["classification"], "PASS_NATIVE_SENSOR_INTERFACE_LOAD")

    def test_native_sensor_binding_specific_failure(self):
        out = classify(
            'PROFILE=native-sensor-binding\n'
            'NATIVE_SENSOR_BINDING_PROBE={"direct_native_sensor_ready":false,'
            '"all_interfaces_acquired":false}\nRUNNER_EXIT_CODE=6'
        )
        self.assertEqual(out["classification"], "BLOCK_NATIVE_SENSOR_INTERFACE_LOAD")

    def test_cpu_provider_import_pass(self):
        out = classify(
            'PROFILE=cpu-provider-import\n'
            'CPU_PRIMDATA_PROVIDER_PROBE={"provider_import_ready":true,'
            '"reader_acquired":true,"xform_prim_symbol":true}\nRUNNER_EXIT_CODE=0'
        )
        self.assertEqual(out["classification"], "PASS_CPU_PRIMDATA_PROVIDER_IMPORT")

    def test_cpu_provider_import_failure(self):
        out = classify(
            'PROFILE=cpu-provider-import\n'
            'CPU_PRIMDATA_PROVIDER_PROBE={"provider_import_ready":false,'
            '"reader_acquired":false,"xform_prim_symbol":false}\nRUNNER_EXIT_CODE=7'
        )
        self.assertEqual(out["classification"], "BLOCK_CPU_PRIMDATA_PROVIDER_IMPORT")

    def test_cpu_provider_official_raycast_pass(self):
        out = classify(
            'PROFILE=cpu-provider-raycast\n'
            'CPU_PROVIDER_RAYCAST_PROBE={"official_raycast_ready":true,'
            '"reading_valid":true,"depth_about_4m":true}\nRUNNER_EXIT_CODE=0'
        )
        self.assertEqual(out["classification"], "PASS_CPU_PROVIDER_OFFICIAL_RAYCAST")

    def test_cpu_provider_official_raycast_failure(self):
        out = classify(
            'PROFILE=cpu-provider-raycast\n'
            'CPU_PROVIDER_RAYCAST_PROBE={"official_raycast_ready":false,'
            '"reading_valid":false,"depth_about_4m":false}\nRUNNER_EXIT_CODE=8'
        )
        self.assertEqual(out["classification"], "BLOCK_CPU_PROVIDER_OFFICIAL_RAYCAST")

    def test_cpu_provider_import_pass_marker_nonzero_blocks(self):
        out = classify(
            'PROFILE=cpu-provider-import\n'
            'CPU_PRIMDATA_PROVIDER_PROBE={"provider_import_ready":true,'
            '"reader_acquired":true,"xform_prim_symbol":true}\nRUNNER_EXIT_CODE=7'
        )
        self.assertEqual(out["classification"], "BLOCK_RUNNER_NONZERO_AFTER_PASS_MARKER")

    def test_cpu_provider_raycast_pass_marker_nonzero_blocks(self):
        out = classify(
            'PROFILE=cpu-provider-raycast\n'
            'CPU_PROVIDER_RAYCAST_PROBE={"official_raycast_ready":true,'
            '"reading_valid":true,"depth_about_4m":true}\nRUNNER_EXIT_CODE=7'
        )
        self.assertEqual(out["classification"], "BLOCK_RUNNER_NONZERO_AFTER_PASS_MARKER")

    def test_native_sensor_interface_pass_marker_nonzero_blocks(self):
        out = classify(
            'PROFILE=native-sensor-binding\n'
            'NATIVE_SENSOR_BINDING_PROBE={"direct_native_sensor_ready":true,'
            '"all_interfaces_acquired":true}\nRUNNER_EXIT_CODE=6'
        )
        self.assertEqual(out["classification"], "BLOCK_RUNNER_NONZERO_AFTER_PASS_MARKER")

    def test_provider_physx_coexist_pass(self):
        out = classify(
            'PROFILE=cpu-provider-physx-coexist\n'
            'CPU_PROVIDER_PHYSX_COEXIST_PROBE={"coexist_ready":true}\n'
            'RUNNER_EXIT_CODE=0'
        )
        self.assertEqual(out["classification"], "PASS_CPU_PROVIDER_PHYSX_COEXIST")

    def test_provider_physx_coexist_nonzero_blocks(self):
        out = classify(
            'PROFILE=cpu-provider-physx-coexist\n'
            'CPU_PROVIDER_PHYSX_COEXIST_PROBE={"coexist_ready":true}\n'
            'RUNNER_EXIT_CODE=9'
        )
        self.assertEqual(out["classification"], "BLOCK_RUNNER_NONZERO_AFTER_PASS_MARKER")

if __name__ == "__main__":
    unittest.main()
