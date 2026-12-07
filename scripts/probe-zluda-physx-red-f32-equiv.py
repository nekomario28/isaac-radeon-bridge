#!/usr/bin/env python3
"""Verify that rewriting PTX `red.global.add.f32` -> `atom.global.add.f32` resolves
all 8 remaining red-instruction PhysX GPU kernels (Module 3 & Module 44) under ZLUDA."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TARGET_MODULES: dict[int, list[str]] = {
    3: ["computeArtiCOM"],
    44: [
        "iso_ComputeNormalsSparse",
        "iso_ComputeNormals",
        "iso_SmoothNormalsSparse",
        "iso_SmoothNormals",
        "iso_SmoothVerts",
        "iso_ComputeParticleDensitySparse",
        "iso_ComputeParticleDensity",
    ],
}


def default_physx_gpu() -> Path:
    candidates = sorted(
        (Path.home() / ".local/share/ov/data/exts/v2").glob(
            "omni.physx.gpu-*/bin/libPhysXGpu_64.so"
        )
    )
    if len(candidates) != 1:
        raise RuntimeError("expected exactly one libPhysXGpu_64.so; pass --physx-gpu")
    return candidates[0]


def rewrite_red_global_add_f32(ptx_text: str) -> tuple[str, int]:
    """Replace `red.global.add.f32 [addr], val;` with a scoped sink-register
    `atom.global.add.f32` instruction (identical memory reduction semantics)."""
    return re.subn(
        r"red\.global\.add\.f32\s+(\[[^\]]+\])\s*,\s*([^;]+);",
        r"{ .reg .f32 %f_red_sink; atom.global.add.f32 %f_red_sink, \1, \2; }",
        ptx_text,
    )


def _extract_sm_ptx(addr: int, target_sm: int, lz4: ctypes.CDLL) -> str:
    magic, _, hsz, psz = struct.unpack("<IHHQ", ctypes.string_at(addr, 16))
    if magic != 0xBA55ED50:
        raise RuntimeError(f"unexpected fatbin magic 0x{magic:08x}")
    blob = ctypes.string_at(addr, hsz + psz)
    pos = hsz
    while pos + 56 <= len(blob):
        kind, _, ehsz, padsz = struct.unpack_from("<HHIQ", blob, pos)
        sm = struct.unpack_from("<I", blob, pos + 28)[0]
        if kind == 1 and sm == target_sm:
            comp_sz = struct.unpack_from("<I", blob, pos + 16)[0]
            uncomp_sz = struct.unpack_from("<Q", blob, pos + 56)[0]
            dst = ctypes.create_string_buffer(uncomp_sz)
            out_len = lz4.LZ4_decompress_safe(
                blob[pos + ehsz : pos + ehsz + comp_sz], dst, comp_sz, uncomp_sz
            )
            if out_len <= 0:
                raise RuntimeError(f"LZ4_decompress_safe failed: {out_len}")
            return dst.raw[:out_len].decode("utf-8", "replace")
        pos += ehsz + padsz
    raise RuntimeError(f"PTX for sm_{target_sm} not found")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--zluda-dir",
        type=Path,
        default=Path(
            os.environ.get(
                "ISAAC_RADEON_ZLUDA_DIR", ROOT / "_deps/zluda-v7-preview.3/zluda"
            )
        ),
    )
    parser.add_argument("--physx-gpu", type=Path)
    parser.add_argument("--target-sm", type=int, default=86)
    args = parser.parse_args()

    lz4 = ctypes.CDLL("liblz4.so.1")
    lz4.LZ4_decompress_safe.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lz4.LZ4_decompress_safe.restype = ctypes.c_int

    cuda = ctypes.CDLL(str(args.zluda_dir / "libcuda.so.1"), mode=ctypes.RTLD_GLOBAL)
    cuda.cuInit.argtypes = [ctypes.c_uint]
    cuda.cuInit.restype = ctypes.c_int
    cuda.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    cuda.cuDeviceGet.restype = ctypes.c_int
    cuda.cuCtxCreate_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_int]
    cuda.cuCtxCreate_v2.restype = ctypes.c_int
    cuda.cuModuleLoadDataEx.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_uint,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    cuda.cuModuleLoadDataEx.restype = ctypes.c_int
    cuda.cuModuleGetFunction.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_char_p,
    ]
    cuda.cuModuleGetFunction.restype = ctypes.c_int
    cuda.cuModuleUnload.argtypes = [ctypes.c_void_p]
    cuda.cuModuleUnload.restype = ctypes.c_int

    assert cuda.cuInit(0) == 0
    dev = ctypes.c_int()
    assert cuda.cuDeviceGet(ctypes.byref(dev), 0) == 0
    ctx = ctypes.c_void_p()
    assert cuda.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev.value) == 0

    physx_path = args.physx_gpu or default_physx_gpu()
    physx = ctypes.CDLL(str(physx_path), mode=ctypes.RTLD_GLOBAL)
    physx.PxGpuGetCudaModuleTable.restype = ctypes.POINTER(ctypes.c_void_p)
    table = physx.PxGpuGetCudaModuleTable()

    report: dict[str, object] = {"target_sm": args.target_sm, "modules": {}, "all_resolved": False}
    all_ok = True
    for mod_idx, fn_names in TARGET_MODULES.items():
        ptx = _extract_sm_ptx(table[mod_idx], args.target_sm, lz4)
        patched_ptx, rewrites = rewrite_red_global_add_f32(ptx)
        buf = ctypes.create_string_buffer(patched_ptx.encode("utf-8"))
        mod = ctypes.c_void_p()
        load_rc = int(cuda.cuModuleLoadDataEx(ctypes.byref(mod), buf, 0, None, None))
        fn_rcs: dict[str, int] = {}
        if load_rc == 0:
            for name in fn_names:
                fn = ctypes.c_void_p()
                fn_rcs[name] = int(
                    cuda.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode("utf-8"))
                )
            cuda.cuModuleUnload(mod)
        mod_ok = load_rc == 0 and all(rc == 0 for rc in fn_rcs.values())
        all_ok = all_ok and mod_ok
        report["modules"][str(mod_idx)] = {
            "red_rewrites": rewrites,
            "load_rc": load_rc,
            "functions": fn_rcs,
            "pass": mod_ok,
        }

    report["all_resolved"] = all_ok
    print("RADEON_ZLUDA_PHYSX_RED_F32_EQUIV=" + json.dumps(report, sort_keys=True))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
