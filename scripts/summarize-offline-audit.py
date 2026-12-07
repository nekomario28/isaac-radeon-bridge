#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path

NVIDIA_SONAME_PREFIXES = (
    "libcuda.so",
    "libcudart.so",
    "libnvrtc.so",
    "libnvJitLink.so",
    "libnvvm.so",
    "libcupti.so",
    "libcublas",
    "libcurand.so",
    "libcufft.so",
    "libcusparse.so",
    "libcusolver.so",
    "libnpp",
    "libnvjpeg.so",
    "libcudnn",
    "libnccl.so",
    "libnvidia-ml.so",
    "libnvcuvid.so",
    "libnvidia-encode.so",
    "libnvidia-opticalflow.so",
    "libnvoptix.so",
)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def parse_kv(path: Path):
    out = {}
    if not path.exists():
        return out
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "=" not in raw:
            continue
        key, value = raw.split("=", 1)
        out[key.strip()] = value.strip()
    return out


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: summarize-offline-audit.py <offline-audit-dir>")

    d = Path(sys.argv[1]).expanduser().resolve()
    native = load_json(d / "native-deps.json")
    usd = load_json(d / "usd-runtime.json")
    sensor = load_json(d / "native-sensor-backend.json")
    provider = parse_kv(d / "provider-sdk.txt")

    unresolved = list(native.get("strong_unresolved_sonames", []))
    nvidia_unresolved = sorted(
        name for name in unresolved
        if name.startswith(NVIDIA_SONAME_PREFIXES)
    )
    host_abi_unresolved = sorted(
        name for name in unresolved
        if name not in nvidia_unresolved
    )

    usd_core_ready = int(usd.get("complete_core_count", 0)) >= 1
    storm_vulkan_present = int(usd.get("storm_vulkan_candidate_count", 0)) >= 1
    provider_sdk_ready = provider.get("PROVIDER_SDK_HEADERS") == "PASS"
    sensor_summary = sensor.get("summary", {})

    blockers = []
    if not usd_core_ready:
        blockers.append("no complete Isaac OpenUSD runtime")
    if not storm_vulkan_present:
        blockers.append("no hdStorm + HgiVulkan runtime candidate")
    if host_abi_unresolved:
        blockers.append("unresolved non-NVIDIA host ABI SONAMEs")

    status = "COMPLETE_WITH_BLOCKERS" if blockers else "COMPLETE"
    out = {
        "audit_completed": True,
        "status": status,
        "blockers": blockers,
        "usd_core_ready": usd_core_ready,
        "storm_vulkan_present": storm_vulkan_present,
        "host_abi_unresolved_sonames": host_abi_unresolved,
        "expected_nvidia_unresolved_sonames": nvidia_unresolved,
        "provider_sdk_ready": provider_sdk_ready,
        "provider_sdk": provider,
        "native_sensor": {
            "direct_binding_candidate": bool(sensor.get("direct_binding_candidate")),
            "native_backend_looks_cuda_free": bool(sensor.get("native_backend_looks_cuda_free")),
            "binding_cuda_hardlink_count": int(sensor_summary.get("binding_cuda_hardlink_count", 0)),
            "backend_cuda_hardlink_count": int(sensor_summary.get("backend_cuda_hardlink_count", 0)),
        },
        "note": (
            "COMPLETE means the audit completed and no non-NVIDIA host/critical USD blocker was found. "
            "It does not mean RTX/CUDA functionality is available, nor that every optional Isaac plugin loads."
        ),
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
