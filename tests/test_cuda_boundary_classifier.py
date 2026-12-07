import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASSIFIER = ROOT / "scripts/classify-cuda-boundary.py"


def classify(text):
    with tempfile.NamedTemporaryFile("w", delete=False) as f:
        f.write(text)
        if not text.endswith("\n"):
            f.write("\n")
        path = f.name
    cp = subprocess.run(
        [sys.executable, str(CLASSIFIER), path],
        check=True,
        capture_output=True,
        text=True,
    )
    Path(path).unlink(missing_ok=True)
    return json.loads(cp.stdout)


class CudaBoundaryClassifierTests(unittest.TestCase):
    def test_no_cuda_evidence_does_not_open_lane(self):
        out = classify(
            'PXR_CORE_PROBE={"app_ready":true,"renderer_is_pxr":true,'
            '"storm_selected":true,"multitick_off":true,'
            '"extension_enumeration_error":null,"unexpected_nvidia_extensions":[],'
            '"storm_plug_discovered":true,"storm_plug_loaded":true}'
        )
        self.assertEqual(out["cuda_boundary"]["classification"], "not-observed")

    def test_native_route_makes_current_cuda_residual_avoidable(self):
        out = classify(
            'PROFILE=isaac-base-compat\n'
            'Warning: libcuda.so.1: cannot open shared object file: No such file or directory\n'
            'BASE_COMPAT_PROBE={"app_ready":true,"renderer_is_pxr":true,'
            '"storm_selected":true,"multitick_off":true,'
            '"extension_enumeration_error":null}\nRUNNER_EXIT_CODE=0\n'
        )
        cuda = out["cuda_boundary"]
        self.assertEqual(cuda["classification"], "cuda-avoidable")
        self.assertTrue(cuda["native_route_passed"])
        self.assertTrue(cuda["native_alternative_proven"])

    def test_cuda_library_is_substitution_candidate_not_kernel_proof(self):
        out = classify('cuDNN error: cudnnCreate failed\n')
        cuda = out["cuda_boundary"]
        self.assertEqual(cuda["classification"], "cuda-library-substitutable")
        self.assertEqual(cuda["library_families"], ["dnn"])
        self.assertTrue(cuda["semantic_oracle_required"])

    def test_generic_kernel_trampoline_is_observation_not_compatibility(self):
        out = classify(
            'imb-cuda-shim: generic symbol=cuLaunchKernel args=0x1,0x2,0x3,0x4\n'
        )
        cuda = out["cuda_boundary"]
        self.assertEqual(cuda["classification"], "cuda-required")
        self.assertIn("kernel-launch", cuda["kernel_boundary_evidence"])
        self.assertTrue(cuda["diagnostic_generic_success_not_compatibility"])
        self.assertTrue(cuda["kernel_boundary_not_backend_execution_proof"])
        self.assertIn("cuLaunchKernel", cuda["diagnostic_generic_symbols"])
        self.assertIn("cuLaunchKernel", cuda["called_driver_symbols"])

    def test_missing_libcuda_alone_does_not_prove_cuda_semantics(self):
        out = classify('libcuda.so.1: cannot open shared object file: No such file or directory\n')
        cuda = out["cuda_boundary"]
        self.assertEqual(cuda["classification"], "unknown")
        self.assertIn("libcuda-load-failure", cuda["hard_link_evidence"])

    def test_kernel_evidence_outranks_unrelated_native_pass(self):
        out = classify(
            'PROFILE=isaac-base-compat\n'
            'imb-cuda-shim: generic symbol=cuLaunchKernel args=0x1,0x2,0x3,0x4\n'
            'BASE_COMPAT_PROBE={"app_ready":true,"renderer_is_pxr":true,'
            '"storm_selected":true,"multitick_off":true,'
            '"extension_enumeration_error":null}\nRUNNER_EXIT_CODE=0\n'
        )
        cuda = out["cuda_boundary"]
        self.assertEqual(cuda["classification"], "cuda-required")
        self.assertTrue(cuda["native_route_passed"])
        self.assertFalse(cuda["native_alternative_proven"])

    def test_library_evidence_outranks_unrelated_native_pass(self):
        out = classify(
            'PROFILE=isaac-base-compat\n'
            'cuDNN error: cudnnCreate failed\n'
            'BASE_COMPAT_PROBE={"app_ready":true,"renderer_is_pxr":true,'
            '"storm_selected":true,"multitick_off":true,'
            '"extension_enumeration_error":null}\nRUNNER_EXIT_CODE=0\n'
        )
        cuda = out["cuda_boundary"]
        self.assertEqual(cuda["classification"], "cuda-library-substitutable")
        self.assertTrue(cuda["native_route_passed"])
        self.assertFalse(cuda["native_alternative_proven"])

    def test_resolved_only_kernel_symbol_does_not_open_kernel_lane(self):
        out = classify(
            'imb-cuda-shim: cuGetProcAddress symbol=cuLaunchKernel version=12080 flags=0\n'
        )
        cuda = out["cuda_boundary"]
        self.assertEqual(cuda["classification"], "unknown")
        self.assertIn("cuLaunchKernel", cuda["resolved_driver_symbols"])
        self.assertIn("cuLaunchKernel", cuda["resolved_only_driver_symbols"])
        self.assertNotIn("cuLaunchKernel", cuda["called_driver_symbols"])
        self.assertNotIn("kernel-launch", cuda["kernel_boundary_evidence"])
        self.assertTrue(cuda["resolution_only_not_semantic_evidence"])
        self.assertFalse(cuda["kernel_boundary_not_backend_execution_proof"])

    def test_resolved_then_typed_kernel_call_opens_boundary_not_execution_claim(self):
        out = classify(
            'imb-cuda-shim: cuGetProcAddress symbol=cuLaunchKernel version=12080 flags=0\n'
            'imb-cuda-shim: cuLaunchKernel\n'
        )
        cuda = out["cuda_boundary"]
        self.assertEqual(cuda["classification"], "cuda-required")
        self.assertIn("cuLaunchKernel", cuda["resolved_driver_symbols"])
        self.assertIn("cuLaunchKernel", cuda["called_driver_symbols"])
        self.assertNotIn("cuLaunchKernel", cuda["resolved_only_driver_symbols"])
        self.assertIn("kernel-launch", cuda["kernel_boundary_evidence"])
        self.assertTrue(cuda["typed_trace_presence_not_semantic_implementation"])
        self.assertTrue(cuda["kernel_boundary_not_backend_execution_proof"])

    def test_typed_trace_with_details_is_counted_as_call(self):
        out = classify(
            'imb-cuda-shim: cuGetProcAddress symbol=cuDeviceGetCount version=12080 flags=0\n'
            'imb-cuda-shim: cuDeviceGetCount -> 1\n'
        )
        cuda = out["cuda_boundary"]
        self.assertEqual(cuda["classification"], "unknown")
        self.assertIn("cuDeviceGetCount", cuda["resolved_driver_symbols"])
        self.assertIn("cuDeviceGetCount", cuda["called_driver_symbols"])
        self.assertNotIn("cuDeviceGetCount", cuda["resolved_only_driver_symbols"])
        self.assertIn("cuDeviceGetCount", cuda["typed_trace_symbols"])


if __name__ == "__main__":
    unittest.main()
