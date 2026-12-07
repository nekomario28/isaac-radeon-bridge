#!/usr/bin/env python3
"""Static CUDA fatbin / PTX / cubin inspector for Isaac GPU libraries.

Fatbin header and entry layout follows the standard NVIDIA CUDA fatbin
container format:
  - fatbin header: magic 0xBA55ED50 (u32), version (u16), header_size (u16),
                   payload_size (u64)
  - entry header:  kind (u16: 1=PTX, 2=CUBIN), version (u16), header_size (u32),
                   padded_size (u64), ..., sm (u32 @ +28), ..., flags (u32 @ +40),
                   ..., uncompressed_size (u64 @ +48)

Supports inspecting either:
  1. The live PhysX CUDA module table exported by libPhysXGpu_64.so
     (PxGpuGetCudaModuleTableSize / PxGpuGetCudaModuleTable), without invoking
     CUDA/ZLUDA or touching GPU hardware; or
  2. Any raw fatbin / ELF binary file by scanning for fatbin containers.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import struct
import sys
from collections import Counter
from pathlib import Path
from typing import Any

FATBIN_MAGIC = 0xBA55ED50
FATBIN_WRAPPER_MAGIC = 0x466243B1
FATBIN_HEADER_SIZE = 16
ENTRY_MIN_HEADER_SIZE = 56
MAX_PAYLOAD_BYTES = 128 << 20

KIND_NAMES = {
    1: "ptx",
    2: "cubin",
    4: "ltoir",
}

FLAG_ZLIB = 0x0010
FLAG_LZ4 = 0x2000
FLAG_ZSTD = 0x8000


def _decode_compression(flags: int) -> str:
    if flags & FLAG_ZSTD:
        return "zstd"
    if flags & FLAG_LZ4:
        return "lz4"
    if flags & FLAG_ZLIB:
        return "zlib"
    return "none"


def parse_fatbin_bytes(data: bytes | memoryview, max_sm: int | None = None) -> dict[str, Any]:
    """Parse one NVIDIA fatbin container starting at offset 0 of `data`."""
    view = memoryview(data)
    if len(view) < FATBIN_HEADER_SIZE:
        return {"valid": False, "error": "truncated_header", "entries": []}

    magic, version, header_size, payload_size = struct.unpack_from("<IHHQ", view, 0)
    if magic != FATBIN_MAGIC:
        return {
            "valid": False,
            "error": f"bad_magic:0x{magic:08x}",
            "entries": [],
        }
    total_size = header_size + payload_size
    if header_size < FATBIN_HEADER_SIZE or payload_size > MAX_PAYLOAD_BYTES:
        return {"valid": False, "error": "invalid_header_bounds", "entries": []}
    if total_size > len(view):
        return {"valid": False, "error": "truncated_payload", "entries": []}

    entries: list[dict[str, Any]] = []
    pos = header_size
    while pos + ENTRY_MIN_HEADER_SIZE <= total_size:
        kind, ent_ver, ent_hdr_size, padded_size = struct.unpack_from("<HHIQ", view, pos)
        if ent_hdr_size < ENTRY_MIN_HEADER_SIZE or padded_size > MAX_PAYLOAD_BYTES:
            return {
                "valid": False,
                "error": f"invalid_entry_bounds@{pos}",
                "entries": entries,
            }
        if pos + ent_hdr_size + padded_size > total_size:
            return {
                "valid": False,
                "error": f"truncated_entry@{pos}",
                "entries": entries,
            }
        sm = struct.unpack_from("<I", view, pos + 28)[0]
        flags = struct.unpack_from("<I", view, pos + 40)[0]
        uncompressed_size = struct.unpack_from("<Q", view, pos + 48)[0]
        entries.append(
            {
                "kind": KIND_NAMES.get(kind, f"unknown_{kind}"),
                "kind_id": kind,
                "version": ent_ver,
                "sm": sm,
                "flags": flags,
                "compression": _decode_compression(flags),
                "padded_size": padded_size,
                "uncompressed_size": uncompressed_size,
            }
        )
        pos += ent_hdr_size + padded_size

    if pos != total_size:
        return {
            "valid": False,
            "error": f"trailing_bytes:{total_size - pos}",
            "entries": entries,
        }

    ptx_sms = sorted({e["sm"] for e in entries if e["kind"] == "ptx"})
    cubin_sms = sorted({e["sm"] for e in entries if e["kind"] == "cubin"})
    selected_ptx_sm: int | None = None
    if max_sm is not None:
        eligible = [sm for sm in ptx_sms if sm <= max_sm]
        if eligible:
            selected_ptx_sm = max(eligible)

    return {
        "valid": True,
        "version": version,
        "total_size": total_size,
        "entry_count": len(entries),
        "ptx_sms": ptx_sms,
        "cubin_sms": cubin_sms,
        "has_ptx": bool(ptx_sms),
        "selected_ptx_sm": selected_ptx_sm,
        "entries": entries,
    }


def _read_fatbin_from_address(addr: int) -> bytes:
    """Copy a single fatbin (or fatbin-wrapper) container from process memory."""
    magic = ctypes.c_uint32.from_address(addr).value
    if magic == FATBIN_WRAPPER_MAGIC:
        # __fatBinC_Wrapper_t: { uint32_t magic; uint32_t version; const void *data; void *unused; }
        ptr = ctypes.c_void_p.from_address(addr + 8).value
        if not ptr:
            return b""
        addr = ptr
        magic = ctypes.c_uint32.from_address(addr).value
    if magic != FATBIN_MAGIC:
        return ctypes.string_at(addr, FATBIN_HEADER_SIZE)
    header = ctypes.string_at(addr, FATBIN_HEADER_SIZE)
    _, _, header_size, payload_size = struct.unpack("<IHHQ", header)
    if header_size < FATBIN_HEADER_SIZE or payload_size > MAX_PAYLOAD_BYTES:
        return header
    return ctypes.string_at(addr, header_size + payload_size)


def default_physx_gpu() -> Path:
    candidates = sorted(
        (Path.home() / ".local/share/ov/data/exts/v2").glob(
            "omni.physx.gpu-*/bin/libPhysXGpu_64.so"
        )
    )
    if len(candidates) != 1:
        raise RuntimeError(
            "expected exactly one installed libPhysXGpu_64.so; pass --physx-gpu explicitly"
        )
    return candidates[0]


def inspect_physx_gpu_table(physx_path: Path, max_sm: int) -> dict[str, Any]:
    physx = ctypes.CDLL(str(physx_path))
    physx.PxGpuGetCudaModuleTableSize.restype = ctypes.c_uint
    physx.PxGpuGetCudaModuleTable.restype = ctypes.POINTER(ctypes.c_void_p)

    total = int(physx.PxGpuGetCudaModuleTableSize())
    table = physx.PxGpuGetCudaModuleTable()

    modules: list[dict[str, Any]] = []
    ptx_sm_counts: Counter[int] = Counter()
    cubin_sm_counts: Counter[int] = Counter()
    compression_counts: Counter[str] = Counter()
    missing_ptx: list[int] = []
    exceeds_max_sm_only: list[dict[str, Any]] = []
    invalid_modules: list[dict[str, Any]] = []

    for index in range(total):
        ptr = table[index]
        if not ptr:
            invalid_modules.append({"index": index, "error": "null_pointer"})
            continue
        blob = _read_fatbin_from_address(ptr)
        parsed = parse_fatbin_bytes(blob, max_sm=max_sm)
        parsed["index"] = index
        modules.append(parsed)
        if not parsed["valid"]:
            invalid_modules.append({"index": index, "error": parsed.get("error")})
            continue
        for e in parsed["entries"]:
            compression_counts[e["compression"]] += 1
        for sm in parsed["ptx_sms"]:
            ptx_sm_counts[sm] += 1
        for sm in parsed["cubin_sms"]:
            cubin_sm_counts[sm] += 1
        if not parsed["has_ptx"]:
            missing_ptx.append(index)
        elif parsed["selected_ptx_sm"] is None:
            exceeds_max_sm_only.append(
                {"index": index, "ptx_sms": parsed["ptx_sms"], "cubin_sms": parsed["cubin_sms"]}
            )

    return {
        "source": str(physx_path),
        "mode": "physx_cuda_module_table",
        "evidence_kind": "static-fatbin-container-inspection",
        "max_sm": max_sm,
        "total_modules": total,
        "valid_modules": sum(1 for m in modules if m["valid"]),
        "invalid_modules": invalid_modules,
        "modules_with_ptx": sum(1 for m in modules if m.get("has_ptx")),
        "modules_without_ptx": missing_ptx,
        "modules_with_eligible_ptx": sum(
            1 for m in modules if m.get("selected_ptx_sm") is not None
        ),
        "modules_exceeding_max_sm_only": exceeds_max_sm_only,
        "ptx_sm_histogram": {str(k): v for k, v in sorted(ptx_sm_counts.items())},
        "cubin_sm_histogram": {str(k): v for k, v in sorted(cubin_sm_counts.items())},
        "compression_histogram": dict(sorted(compression_counts.items())),
    }


def inspect_binary_file(path: Path, max_sm: int) -> dict[str, Any]:
    raw = path.read_bytes()
    magic_bytes = struct.pack("<I", FATBIN_MAGIC)
    containers: list[dict[str, Any]] = []
    ptx_sm_counts: Counter[int] = Counter()
    cubin_sm_counts: Counter[int] = Counter()
    compression_counts: Counter[str] = Counter()

    pos = 0
    while True:
        idx = raw.find(magic_bytes, pos)
        if idx < 0:
            break
        parsed = parse_fatbin_bytes(memoryview(raw)[idx:], max_sm=max_sm)
        if parsed["valid"]:
            parsed["offset"] = idx
            containers.append(parsed)
            for e in parsed["entries"]:
                compression_counts[e["compression"]] += 1
            for sm in parsed["ptx_sms"]:
                ptx_sm_counts[sm] += 1
            for sm in parsed["cubin_sms"]:
                cubin_sm_counts[sm] += 1
            pos = idx + parsed["total_size"]
        else:
            pos = idx + 4

    return {
        "source": str(path),
        "mode": "file_scan",
        "evidence_kind": "static-fatbin-container-inspection",
        "max_sm": max_sm,
        "total_modules": len(containers),
        "valid_modules": len(containers),
        "modules_with_ptx": sum(1 for c in containers if c["has_ptx"]),
        "modules_with_eligible_ptx": sum(
            1 for c in containers if c["selected_ptx_sm"] is not None
        ),
        "ptx_sm_histogram": {str(k): v for k, v in sorted(ptx_sm_counts.items())},
        "cubin_sm_histogram": {str(k): v for k, v in sorted(cubin_sm_counts.items())},
        "compression_histogram": dict(sorted(compression_counts.items())),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect NVIDIA fatbin/PTX/cubin containers statically without invoking CUDA."
    )
    parser.add_argument(
        "--physx-gpu",
        type=Path,
        help="Path to libPhysXGpu_64.so (defaults to installed omni.physx.gpu extension).",
    )
    parser.add_argument(
        "--file",
        type=Path,
        help="Inspect raw fatbin containers embedded in an arbitrary binary file.",
    )
    parser.add_argument(
        "--use-module-table",
        action="store_true",
        help="dlopen libPhysXGpu_64.so and walk PxGpuGetCudaModuleTable (requires libcuda symbols loaded).",
    )
    parser.add_argument(
        "--max-sm",
        type=int,
        default=88,
        help="Target maximum SM version (default: 88 for ZLUDA v7-preview.3).",
    )
    args = parser.parse_args(argv)

    if args.file is not None:
        report = inspect_binary_file(args.file, max_sm=args.max_sm)
    else:
        physx_path = args.physx_gpu or default_physx_gpu()
        if args.use_module_table:
            report = inspect_physx_gpu_table(physx_path, max_sm=args.max_sm)
        else:
            report = inspect_binary_file(physx_path, max_sm=args.max_sm)

    print("RADEON_CUDA_FATBIN_INSPECT=" + json.dumps(report, sort_keys=True))
    return 0 if report["valid_modules"] == report["total_modules"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
