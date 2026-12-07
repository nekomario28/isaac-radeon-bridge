#!/usr/bin/env python3
"""Classify an observed CUDA boundary without changing the primary failure classifier.

This is deliberately conservative. It answers only what the current log proves about the
current failing/working boundary; it does not claim that an entire Isaac workflow requires or
avoids CUDA.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

if len(sys.argv) != 2:
    raise SystemExit("usage: classify-cuda-boundary.py <kit.log>")

log_path = Path(sys.argv[1])
if not log_path.exists():
    raise SystemExit(f"log does not exist: {log_path}")

root = Path(__file__).resolve().parent
base_classifier = root / "classify-first-failure.py"
cp = subprocess.run(
    [sys.executable, str(base_classifier), str(log_path)],
    check=True,
    capture_output=True,
    text=True,
)
base = json.loads(cp.stdout)
text = log_path.read_text(errors="replace")
lower = text.lower()


def has(pattern):
    return re.search(pattern, lower, re.M) is not None


# IsaacMetalBridge intentionally lets libcudart resolve a broad Driver API table before the
# runtime decides which functions it actually calls. A resolved name is therefore discovery
# evidence only. Remove resolver trace lines from semantic pattern matching so a line such as
# `cuGetProcAddress symbol=cuLaunchKernel` cannot masquerade as an actual kernel boundary.
resolver_line = re.compile(
    r"^\s*imb-cuda-shim:\s*cuGetProcAddress(?:_v2)?\s+symbol=",
    re.I,
)
semantic_text = "\n".join(
    line for line in text.splitlines()
    if resolver_line.search(line) is None
)
semantic_lower = semantic_text.lower()


def has_semantic(pattern):
    return re.search(pattern, semantic_lower, re.M) is not None


library_patterns = {
    "blas": r"\b(?:cublas|cublaslt|libcublas)\b",
    "fft": r"\b(?:cufft|libcufft)\b",
    "sparse": r"\b(?:cusparse|libcusparse)\b",
    "solver": r"\b(?:cusolver|libcusolver)\b",
    "dnn": r"\b(?:cudnn|libcudnn)\b",
    "collective": r"\b(?:nccl|libnccl)\b",
}
library_families = sorted(name for name, pattern in library_patterns.items() if has(pattern))

resolved_driver_symbols = sorted(set(re.findall(
    r"^\s*imb-cuda-shim:\s*cuGetProcAddress(?:_v2)?\s+symbol=(cu[A-Za-z_][A-Za-z0-9_]*)\b",
    text,
    re.M,
)))
generic_symbols = sorted(set(re.findall(
    r"imb-cuda-shim:\s*generic symbol=([A-Za-z_][A-Za-z0-9_]*)",
    text,
)))
# A typed trace may include details (`-> 1`, arguments, etc.), so capture the function token at
# the start of every direct trace line rather than requiring the line to end after the name.
typed_trace_symbols = sorted(set(re.findall(
    r"^\s*imb-cuda-shim:\s*(cu[A-Za-z_][A-Za-z0-9_]*)\b",
    text,
    re.M,
)))
called_driver_symbols = sorted(set(generic_symbols) | set(typed_trace_symbols))
resolved_only_driver_symbols = sorted(
    set(resolved_driver_symbols) - set(called_driver_symbols)
)

kernel_patterns = {
    "cuda-registration": r"__cudaregister(?:fatbinary|function|var)",
    "module-load": r"\bcumoduleloaddata(?:ex)?\b|\bcumoduleload\b",
    "kernel-launch": r"\bculaunchkernel\b|\bcudalaunchkernel\b",
    "ptx": r"(?:^|[^a-z0-9_])ptx(?:[^a-z0-9_]|$)",
    "fatbin": r"(?:fatbinary|fatbin|\.nv_fatbin)",
}
kernel_boundary_evidence = sorted(
    name for name, pattern in kernel_patterns.items() if has_semantic(pattern)
)
kernel_trace_symbols = {
    "cuLaunchKernel",
    "cuModuleLoad",
    "cuModuleLoadData",
    "cuModuleLoadDataEx",
}
kernel_symbol_observed = any(
    symbol in generic_symbols or symbol in typed_trace_symbols
    for symbol in kernel_trace_symbols
)
kernel_boundary_observed = bool(kernel_boundary_evidence or kernel_symbol_observed)

hard_link_evidence = []
if has(r"libcuda\.so(?:\.1)?[^\n]*(?:not found|no such file|cannot open|failed)"):
    hard_link_evidence.append("libcuda-load-failure")
if has(r"cuda error 35|failed to query cuda device count"):
    hard_link_evidence.append("cuda-driver-discovery-failure")
if has(r"experimental\.primdata[^\n]*libcuda|libisaacsim\.core\.experimental\.primdata[^\n]*libcuda"):
    hard_link_evidence.append("isaac-primdata-hard-link")

native_pass_classes = {
    "PASS_PXR_CORE_CLEAN",
    "PASS_PXR_VIEWPORT_CAPTURE",
    "PASS_LOWLEVEL_PHYSX_RAYCAST",
    "PASS_SENSORY_HIGHLEVEL_AND_FALLBACK",
    "PASS_SENSORY_FALLBACK_ONLY",
    "PASS_BASE_PXR_CLEAN",
    "PASS_BASE_PXR_WITH_RESIDUALS",
    "PASS_APP_READY_CLEAN",
    "PASS_APP_READY_NVIDIA_RESIDUALS",
    "PASS_CPU_PRIMDATA_PROVIDER_IMPORT",
    "PASS_CPU_PROVIDER_OFFICIAL_RAYCAST",
    "PASS_CPU_PROVIDER_PHYSX_COEXIST",
}
base_classification = base.get("classification")
native_route_passed = base_classification in native_pass_classes
cuda_observed = bool(
    library_families
    or resolved_driver_symbols
    or generic_symbols
    or typed_trace_symbols
    or kernel_boundary_evidence
    or hard_link_evidence
    or (base.get("residuals") or {}).get("cuda_driver_errors", 0)
    or (base.get("residuals") or {}).get("experimental_primdata_cuda_block", 0)
)

# Evidence precedence is intentional. A native gate passing does not erase a separately observed
# CUDA kernel or library boundary in the same log. Only a startup/hard-link/resolution residual is
# classified as avoidable from the native gate alone. Symbol resolution by itself never opens a
# kernel lane, even if the resolved target is named cuLaunchKernel.
if not cuda_observed:
    route = "not-observed"
    confidence = "no-cuda-evidence-in-log"
    next_action = "keep the existing native capability route; do not open a CUDA compatibility lane"
elif kernel_boundary_observed:
    route = "cuda-required"
    confidence = "cuda-kernel-boundary-observed-native-alternatives-not-yet-proven"
    next_action = (
        "capture the exact module/entry/arguments and semantic oracle, then re-run the CPU -> Vulkan -> "
        "HIP/ROCm substitution gate before introducing any bounded PTX/registration compatibility layer"
    )
elif library_families:
    route = "cuda-library-substitutable"
    confidence = "library-boundary-observed-substitution-not-yet-proven"
    next_action = (
        "test the smallest ROCm library substitution for the observed family against a semantic fixture; "
        "do not claim substitution from API-name similarity alone"
    )
elif native_route_passed:
    route = "cuda-avoidable"
    confidence = "native-route-proven-for-current-gate"
    next_action = (
        "keep the proven CPU/Vulkan path authoritative and isolate the CUDA residual; "
        "do not add a shim merely to silence it"
    )
else:
    route = "unknown"
    confidence = "cuda-startup-hard-link-or-resolution-only"
    next_action = (
        "inventory the exact hard-linked component and actual called symbols; symbol resolution or a missing "
        "libcuda alone does not prove that CUDA semantics are required"
    )

native_alternative_proven = route == "cuda-avoidable"
result = {
    "base_classification": base_classification,
    "cuda_boundary": {
        "classification": route,
        "scope": "current-observed-boundary",
        "confidence": confidence,
        "native_route_passed": native_route_passed,
        "native_alternative_proven": native_alternative_proven,
        "library_families": library_families,
        "kernel_boundary_evidence": kernel_boundary_evidence,
        "hard_link_evidence": hard_link_evidence,
        "resolved_driver_symbols": resolved_driver_symbols,
        "called_driver_symbols": called_driver_symbols,
        "resolved_only_driver_symbols": resolved_only_driver_symbols,
        "typed_trace_symbols": typed_trace_symbols,
        "diagnostic_generic_symbols": generic_symbols,
        "resolution_only_not_semantic_evidence": bool(resolved_only_driver_symbols),
        "typed_trace_presence_not_semantic_implementation": bool(typed_trace_symbols),
        "kernel_boundary_not_backend_execution_proof": kernel_boundary_observed,
        "diagnostic_generic_success_not_compatibility": bool(generic_symbols),
        "semantic_oracle_required": route in {"cuda-library-substitutable", "cuda-required"},
        "next_action": next_action,
    },
}

print(json.dumps(result, indent=2, ensure_ascii=False))
