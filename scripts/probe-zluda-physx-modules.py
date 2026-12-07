#!/usr/bin/env python3
import argparse
import ctypes
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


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


class PxKernelIndex(ctypes.Structure):
    _fields_ = [
        ("moduleIndex", ctypes.c_uint32),
        ("pad", ctypes.c_uint32),
        ("functionName", ctypes.c_char_p),
    ]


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
    parser.add_argument(
        "--strict-functions",
        action="store_true",
        help="Require every entry in PxGpuGetCudaFunctionTable to resolve via cuModuleGetFunction.",
    )
    args = parser.parse_args()

    cuda_path = args.zluda_dir / "libcuda.so.1"
    physx_path = args.physx_gpu or default_physx_gpu()
    cuda = ctypes.CDLL(str(cuda_path), mode=ctypes.RTLD_GLOBAL)
    result_t = ctypes.c_int
    cuda.cuInit.argtypes = [ctypes.c_uint]
    cuda.cuInit.restype = result_t
    cuda.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    cuda.cuDeviceGet.restype = result_t
    cuda.cuCtxCreate_v2.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_uint,
        ctypes.c_int,
    ]
    cuda.cuCtxCreate_v2.restype = result_t
    cuda.cuModuleLoadDataEx.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_uint,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    cuda.cuModuleLoadDataEx.restype = result_t
    cuda.cuModuleGetFunction.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_char_p,
    ]
    cuda.cuModuleGetFunction.restype = result_t
    cuda.cuModuleUnload.argtypes = [ctypes.c_void_p]
    cuda.cuModuleUnload.restype = result_t

    init_result = cuda.cuInit(0)
    device = ctypes.c_int()
    device_result = cuda.cuDeviceGet(ctypes.byref(device), 0) if init_result == 0 else -1
    context = ctypes.c_void_p()
    context_result = (
        cuda.cuCtxCreate_v2(ctypes.byref(context), 0, device.value)
        if device_result == 0
        else -1
    )

    report = {
        "cuda_init": init_result,
        "device_get": device_result,
        "context_create": context_result,
        "loaded": 0,
        "total": 0,
        "modules_ok": False,
        "functions_resolved": 0,
        "functions_total": 0,
        "functions_ok": False,
        "unresolved_by_module": {},
        "first_failure": None,
        "first_function_failure": None,
    }
    if context_result != 0:
        print("RADEON_ZLUDA_PHYSX_MODULE_PROBE=" + json.dumps(report, sort_keys=True))
        return 1

    physx = ctypes.CDLL(str(physx_path), mode=ctypes.RTLD_GLOBAL)
    physx.PxGpuGetCudaModuleTableSize.restype = ctypes.c_uint
    physx.PxGpuGetCudaModuleTable.restype = ctypes.POINTER(ctypes.c_void_p)
    physx.PxGpuGetCudaFunctionTableSize.restype = ctypes.c_uint
    physx.PxGpuGetCudaFunctionTable.restype = ctypes.c_void_p

    total = int(physx.PxGpuGetCudaModuleTableSize())
    table = physx.PxGpuGetCudaModuleTable()
    fn_total = int(physx.PxGpuGetCudaFunctionTableSize())
    fn_ptr = physx.PxGpuGetCudaFunctionTable()
    fn_entries = (PxKernelIndex * fn_total).from_address(fn_ptr)

    fns_by_module: dict[int, list[bytes]] = {}
    for i in range(fn_total):
        entry = fn_entries[i]
        if entry.functionName:
            fns_by_module.setdefault(int(entry.moduleIndex), []).append(entry.functionName)

    report["total"] = total
    report["functions_total"] = fn_total

    for index in range(total):
        module = ctypes.c_void_p()
        result = cuda.cuModuleLoadDataEx(
            ctypes.byref(module), table[index], 0, None, None
        )
        if result != 0:
            report["first_failure"] = {"index": index, "cuda_result": result}
            break
        report["loaded"] += 1

        for fn_name in fns_by_module.get(index, []):
            fn_handle = ctypes.c_void_p()
            fn_rc = cuda.cuModuleGetFunction(ctypes.byref(fn_handle), module, fn_name)
            if fn_rc != 0 or not fn_handle.value:
                name_str = fn_name.decode("utf-8", "replace")
                report["unresolved_by_module"].setdefault(str(index), []).append(name_str)
                if report["first_function_failure"] is None:
                    report["first_function_failure"] = {
                        "module_index": index,
                        "function": name_str,
                        "cuda_result": fn_rc,
                    }
            else:
                report["functions_resolved"] += 1

        if module.value:
            cuda.cuModuleUnload(module)

    report["modules_ok"] = report["loaded"] == total and report["first_failure"] is None
    report["functions_ok"] = (
        report["functions_resolved"] == fn_total
        and report["first_function_failure"] is None
    )
    print("RADEON_ZLUDA_PHYSX_MODULE_PROBE=" + json.dumps(report, sort_keys=True))
    ok = report["modules_ok"] and (report["functions_ok"] if args.strict_functions else True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
