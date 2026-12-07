#!/usr/bin/env python3
"""Audit ZLUDA CUDA Driver API device identity and capability attributes.

Exercises cuInit, cuDriverGetVersion, cuDeviceGet*, and key cuDeviceGetAttribute
IDs (including capability-honesty checks such as MEMORY_POOLS_SUPPORTED=115,
COOPERATIVE_LAUNCH=95, MANAGED_MEMORY=83, and compute capability) without
requiring an Isaac Sim installation.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

# CUDA Driver API CUdevice_attribute constants (cuda.h)
AUDITED_ATTRIBUTES: dict[str, int] = {
    "MAX_THREADS_PER_BLOCK": 1,
    "MAX_BLOCK_DIM_X": 2,
    "MAX_BLOCK_DIM_Y": 3,
    "MAX_BLOCK_DIM_Z": 4,
    "MAX_GRID_DIM_X": 5,
    "MAX_GRID_DIM_Y": 6,
    "MAX_GRID_DIM_Z": 7,
    "MAX_SHARED_MEMORY_PER_BLOCK": 8,
    "TOTAL_CONSTANT_MEMORY": 9,
    "WARP_SIZE": 10,
    "MAX_REGISTERS_PER_BLOCK": 12,
    "MULTIPROCESSOR_COUNT": 16,
    "CAN_MAP_HOST_MEMORY": 19,
    "CONCURRENT_KERNELS": 31,
    "PCI_BUS_ID": 33,
    "PCI_DEVICE_ID": 34,
    "TCC_DRIVER": 35,
    "ASYNC_ENGINE_COUNT": 40,
    "UNIFIED_ADDRESSING": 41,
    "PCI_DOMAIN_ID": 50,
    "COMPUTE_CAPABILITY_MAJOR": 75,
    "COMPUTE_CAPABILITY_MINOR": 76,
    "MANAGED_MEMORY": 83,
    "COOPERATIVE_LAUNCH": 95,
    "MAX_SHARED_MEMORY_PER_BLOCK_OPTIN": 97,
    "VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED": 102,
    "HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED": 103,
    "MEMORY_POOLS_SUPPORTED": 115,
}


class CuUuid(ctypes.Structure):
    _fields_ = [("bytes", ctypes.c_ubyte * 16)]


def format_uuid(raw: bytes) -> str:
    h = raw.hex()
    return f"{h[0:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}"


def classify_capability_boundary(report: dict[str, Any]) -> dict[str, Any]:
    """Summarize explicit capability boundaries without fabricating capabilities."""
    attrs = report.get("attributes", {})
    cc_major = attrs.get("COMPUTE_CAPABILITY_MAJOR", {}).get("value")
    cc_minor = attrs.get("COMPUTE_CAPABILITY_MINOR", {}).get("value")
    advertised_sm = (
        int(cc_major) * 10 + int(cc_minor)
        if isinstance(cc_major, int) and isinstance(cc_minor, int)
        else None
    )

    mempools = attrs.get("MEMORY_POOLS_SUPPORTED", {})
    posix_fd = attrs.get("HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED", {})
    vmm = attrs.get("VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED", {})
    coop = attrs.get("COOPERATIVE_LAUNCH", {})

    expected_uuid = report.get("expected_uuid")
    observed_uuid = report.get("device_uuid")
    uuid_matches = (
        expected_uuid.lower() == observed_uuid.lower()
        if isinstance(expected_uuid, str) and isinstance(observed_uuid, str)
        else None
    )

    return {
        "advertised_sm": advertised_sm,
        "mempools_honestly_disabled": mempools.get("rc") == 0 and mempools.get("value") == 0,
        "vmm_supported": vmm.get("rc") == 0 and vmm.get("value") == 1,
        "posix_fd_handle_supported": posix_fd.get("rc") == 0 and posix_fd.get("value") == 1,
        "cooperative_launch_supported": coop.get("rc") == 0 and coop.get("value") == 1,
        "uuid_matches_expected": uuid_matches,
    }


def probe_zluda_attributes(
    zluda_dir: Path,
    device_ordinal: int = 0,
    expected_uuid: str | None = None,
) -> dict[str, Any]:
    cuda_path = zluda_dir / "libcuda.so.1"
    cuda = ctypes.CDLL(str(cuda_path), mode=ctypes.RTLD_GLOBAL)
    res_t = ctypes.c_int

    cuda.cuInit.argtypes = [ctypes.c_uint]
    cuda.cuInit.restype = res_t
    cuda.cuDriverGetVersion.argtypes = [ctypes.POINTER(ctypes.c_int)]
    cuda.cuDriverGetVersion.restype = res_t
    cuda.cuDeviceGetCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
    cuda.cuDeviceGetCount.restype = res_t
    cuda.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    cuda.cuDeviceGet.restype = res_t
    cuda.cuDeviceGetName.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    cuda.cuDeviceGetName.restype = res_t
    cuda.cuDeviceTotalMem_v2.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.c_int]
    cuda.cuDeviceTotalMem_v2.restype = res_t
    cuda.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
    cuda.cuDeviceGetAttribute.restype = res_t
    cuda.cuDeviceGetUuid.argtypes = [ctypes.POINTER(CuUuid), ctypes.c_int]
    cuda.cuDeviceGetUuid.restype = res_t

    init_rc = int(cuda.cuInit(0))
    driver_ver = ctypes.c_int(-1)
    driver_ver_rc = int(cuda.cuDriverGetVersion(ctypes.byref(driver_ver))) if init_rc == 0 else -1
    count = ctypes.c_int(0)
    count_rc = int(cuda.cuDeviceGetCount(ctypes.byref(count))) if init_rc == 0 else -1
    dev = ctypes.c_int(-1)
    dev_rc = int(cuda.cuDeviceGet(ctypes.byref(dev), device_ordinal)) if count_rc == 0 and count.value > device_ordinal else -1

    report: dict[str, Any] = {
        "zluda_dir": str(zluda_dir),
        "provider": "cuda-zluda-hip",
        "cuda_init": init_rc,
        "driver_version_rc": driver_ver_rc,
        "driver_version": driver_ver.value if driver_ver_rc == 0 else None,
        "device_count_rc": count_rc,
        "device_count": count.value if count_rc == 0 else None,
        "device_get_rc": dev_rc,
        "device_name": None,
        "total_mem_bytes": None,
        "device_uuid": None,
        "expected_uuid": expected_uuid,
        "pci_bus_id": None,
        "attributes": {},
    }

    if dev_rc == 0:
        name_buf = ctypes.create_string_buffer(256)
        if cuda.cuDeviceGetName(name_buf, len(name_buf), dev.value) == 0:
            report["device_name"] = name_buf.value.decode("utf-8", errors="replace")

        total_mem = ctypes.c_size_t(0)
        if cuda.cuDeviceTotalMem_v2(ctypes.byref(total_mem), dev.value) == 0:
            report["total_mem_bytes"] = int(total_mem.value)

        uuid_val = CuUuid()
        if cuda.cuDeviceGetUuid(ctypes.byref(uuid_val), dev.value) == 0:
            report["device_uuid"] = format_uuid(bytes(uuid_val.bytes))

        attrs: dict[str, dict[str, int | None]] = {}
        for attr_name, attr_id in AUDITED_ATTRIBUTES.items():
            val = ctypes.c_int(0)
            rc = int(cuda.cuDeviceGetAttribute(ctypes.byref(val), attr_id, dev.value))
            attrs[attr_name] = {"id": attr_id, "rc": rc, "value": val.value if rc == 0 else None}
        report["attributes"] = attrs

        dom = attrs["PCI_DOMAIN_ID"]
        bus = attrs["PCI_BUS_ID"]
        dev_id = attrs["PCI_DEVICE_ID"]
        if dom["rc"] == 0 and bus["rc"] == 0 and dev_id["rc"] == 0:
            report["pci_bus_id"] = (
                f"{dom['value']:04x}:{bus['value']:02x}:{dev_id['value']:02x}.0"
            )

    report["summary"] = classify_capability_boundary(report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit ZLUDA CUDA device attributes and UUID/PCI identity."
    )
    parser.add_argument(
        "--zluda-dir",
        type=Path,
        default=Path(
            os.environ.get(
                "ISAAC_RADEON_ZLUDA_DIR", ROOT / "_deps/zluda-v7-preview.3/zluda"
            )
        ),
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument(
        "--expected-uuid",
        default=os.environ.get("ISAAC_RADEON_VULKAN_DEVICE_UUID"),
    )
    args = parser.parse_args(argv)

    report = probe_zluda_attributes(
        args.zluda_dir,
        device_ordinal=args.device,
        expected_uuid=args.expected_uuid,
    )
    print("RADEON_ZLUDA_ATTRIBUTE_AUDIT=" + json.dumps(report, sort_keys=True))
    ok = report["cuda_init"] == 0 and report["device_get_rc"] == 0
    if ok and args.expected_uuid:
        ok = report["summary"]["uuid_matches_expected"] is True
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
