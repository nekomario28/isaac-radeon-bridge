# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Zero-copy Vulkan -> ROCm HIP -> PyTorch GPU tensor bridge for HdRadeonPathTracer v7+.

Exports HdRadeonPathTracer's VK_KHR_external_memory_fd AOV buffers (color, depth,
normal, albedo, ids) via `hdRadeonPathTracerExportAovFd`, imports each OPAQUE_FD
directly into ROCm HIP (`hipImportExternalMemory` + `hipExternalMemoryGetMappedBuffer`),
and exposes the live VRAM allocation as a zero-copy `torch.Tensor` on `cuda:0` via
`__cuda_array_interface__` (zero CPU readback, zero device-to-host copy).
"""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

try:
    from compat.python.radeon_config import trace_event as _trace_event
except Exception:
    def _trace_event(layer: str, action: str, **fields: object) -> None:
        return None


class _HipExtMemWin32(ctypes.Structure):
    _fields_ = [("handle", ctypes.c_void_p), ("name", ctypes.c_void_p)]


class _HipExtMemHandleUnion(ctypes.Union):
    _fields_ = [
        ("fd", ctypes.c_int),
        ("win32", _HipExtMemWin32),
        ("nvSciBufObject", ctypes.c_void_p),
    ]


class _HipExtMemHandleDesc(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),  # hipExternalMemoryHandleTypeOpaqueFd = 1
        ("handle", _HipExtMemHandleUnion),
        ("size", ctypes.c_ulonglong),
        ("flags", ctypes.c_uint),
        ("reserved", ctypes.c_uint * 16),
    ]


class _HipExtMemBufferDesc(ctypes.Structure):
    _fields_ = [
        ("offset", ctypes.c_ulonglong),
        ("size", ctypes.c_ulonglong),
        ("flags", ctypes.c_uint),
        ("reserved", ctypes.c_uint * 16),
    ]


# Exact buffer element layouts matching plugins/hdRadeonPathTracer/radeon_pathtracer_vk.hpp.
AOV_SPECS: dict[str, tuple[tuple[int, ...], str, int]] = {
    # name -> (trailing_shape, typestr, bytes_per_pixel)
    "color": ((4,), "<f2", 8),      # float16 RGBA
    "depth": ((), "<f4", 4),        # float32 linear depth
    "normal": ((4,), "<f4", 16),    # float32 (nx, ny, nz, depth)
    "albedo": ((4,), "<f4", 16),    # float32 (r, g, b, roughness)
    "ids": ((2,), "<i4", 8),        # int32 (primId, instanceId)
}


class _CudaArrayView:
    """Zero-copy __cuda_array_interface__ descriptor backed by a mapped HIP pointer."""

    def __init__(self, ptr: int, shape: tuple[int, ...], typestr: str, owner: object) -> None:
        self._owner = owner
        self.__cuda_array_interface__ = {
            "shape": shape,
            "typestr": typestr,
            "data": (int(ptr), False),
            "version": 3,
            "strides": None,
        }


@dataclass
class MappedAovHandle:
    """Owns an imported HIP external memory mapping for one HdRadeonPathTracer AOV."""

    name: str
    width: int
    height: int
    data_bytes: int
    alloc_bytes: int
    dev_ptr: int
    ext_mem: int
    _hip: ctypes.CDLL
    generation: int = 0
    _closed: bool = False

    def as_torch_tensor(self):
        """Return a live zero-copy `torch.Tensor` (`device='cuda'`) over this VRAM buffer.

        NOTE: The returned tensor shares memory directly with HdRadeonPathTracer's Vulkan
        SSBO. Call `.clone()` before closing this handle or before rendering a new view
        into the same viewport.
        """
        import torch

        if self._closed:
            raise RuntimeError(f"MappedAovHandle('{self.name}') is already closed")
        trailing, typestr, _ = AOV_SPECS[self.name]
        shape = (self.height, self.width, *trailing)
        view = _CudaArrayView(self.dev_ptr, shape, typestr, owner=self)
        tensor = torch.as_tensor(view, device="cuda")
        return tensor

    def to_cpu_numpy(self):
        """Safe GPU-clone-first CPU readback avoiding ROCm KFD SDMA faults on external memory."""
        import torch

        t = self.as_torch_tensor().detach().clone()
        torch.cuda.synchronize()
        return t.cpu().numpy()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.dev_ptr:
            self._hip.hipFree(ctypes.c_void_p(self.dev_ptr))
            self.dev_ptr = 0
        if self.ext_mem:
            self._hip.hipDestroyExternalMemory(ctypes.c_void_p(self.ext_mem))
            self.ext_mem = 0
        _trace_event("HIP_INTEROP", "close_aov_handle", aov=self.name, generation=self.generation)

    def __enter__(self) -> "MappedAovHandle":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def import_external_memory_aov_fd(
    hip: ctypes.CDLL,
    *,
    aov_name: str,
    fd: int,
    alloc_bytes: int,
    data_bytes: int,
    width: int,
    height: int,
    generation: int = 0,
) -> MappedAovHandle:
    """Single canonical authority for importing a Vulkan OPAQUE_FD into ROCm HIP.

    Always closes `fd` immediately after `hipImportExternalMemory` (both on success and
    on error) to prevent Linux EMFILE descriptor leaks, and tears down `ext_mem` if
    `hipExternalMemoryGetMappedBuffer` fails.
    """
    if aov_name not in AOV_SPECS:
        try:
            if fd >= 0:
                os.close(fd)
        except OSError:
            pass
        raise ValueError(f"Unsupported AOV {aov_name!r}; expected one of {sorted(AOV_SPECS)}")
    if fd < 0 or alloc_bytes <= 0 or data_bytes <= 0:
        try:
            if fd >= 0:
                os.close(fd)
        except OSError:
            pass
        raise RuntimeError(
            f"Invalid exported AOV FD parameters for {aov_name!r} "
            f"(fd={fd}, alloc_bytes={alloc_bytes}, data_bytes={data_bytes})"
        )

    ext_mem = ctypes.c_void_p(0)
    hdesc = _HipExtMemHandleDesc()
    hdesc.type = 1  # hipExternalMemoryHandleTypeOpaqueFd
    hdesc.handle.fd = int(fd)
    hdesc.size = int(alloc_bytes)
    hdesc.flags = 0
    try:
        rc_imp = hip.hipImportExternalMemory(ctypes.byref(ext_mem), ctypes.byref(hdesc))
    finally:
        try:
            os.close(int(fd))
        except OSError:
            pass
    if rc_imp != 0 or not ext_mem.value:
        _trace_event("HIP_INTEROP", "import_failed", aov=aov_name, rc=int(rc_imp), generation=int(generation))
        raise RuntimeError(f"hipImportExternalMemory({aov_name!r}) failed with rc={rc_imp}")

    dev_ptr = ctypes.c_void_p(0)
    bdesc = _HipExtMemBufferDesc()
    bdesc.offset = 0
    bdesc.size = int(data_bytes)
    bdesc.flags = 0
    rc_map = hip.hipExternalMemoryGetMappedBuffer(ctypes.byref(dev_ptr), ext_mem, ctypes.byref(bdesc))
    if rc_map != 0 or not dev_ptr.value:
        hip.hipDestroyExternalMemory(ext_mem)
        _trace_event("HIP_INTEROP", "map_failed", aov=aov_name, rc=int(rc_map), generation=int(generation))
        raise RuntimeError(f"hipExternalMemoryGetMappedBuffer({aov_name!r}) failed with rc={rc_map}")

    _trace_event(
        "HIP_INTEROP",
        "import_aov_fd",
        aov=aov_name,
        width=int(width),
        height=int(height),
        data_bytes=int(data_bytes),
        alloc_bytes=int(alloc_bytes),
        generation=int(generation),
    )
    return MappedAovHandle(
        name=aov_name,
        width=int(width),
        height=int(height),
        data_bytes=int(data_bytes),
        alloc_bytes=int(alloc_bytes),
        dev_ptr=int(dev_ptr.value),
        ext_mem=int(ext_mem.value),
        _hip=hip,
        generation=int(generation),
    )


def _find_loaded_library(substring: str) -> str | None:
    try:
        with open("/proc/self/maps", "r", encoding="utf-8") as mf:
            for line in mf:
                parts = line.strip().split()
                if parts and substring in parts[-1] and os.path.exists(parts[-1]):
                    return parts[-1]
    except OSError:
        pass
    return None


def _resolve_hip_library() -> ctypes.CDLL:
    hip_path = _find_loaded_library("libamdhip64.so")
    if hip_path is None:
        try:
            import _rocm_sdk_core  # type: ignore

            cand = Path(_rocm_sdk_core.__file__).resolve().parent / "lib" / "libamdhip64.so.7"
            if cand.exists():
                hip_path = str(cand)
        except Exception:
            pass
    if hip_path is None:
        hip_path = (
            "/opt/rocm/lib/libamdhip64.so"
            if os.path.exists("/opt/rocm/lib/libamdhip64.so")
            else "libamdhip64.so"
        )
    hip = ctypes.CDLL(hip_path)
    hip.hipInit.argtypes = [ctypes.c_uint]
    hip.hipInit.restype = ctypes.c_int
    hip.hipSetDevice.argtypes = [ctypes.c_int]
    hip.hipSetDevice.restype = ctypes.c_int
    hip.hipImportExternalMemory.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(_HipExtMemHandleDesc),
    ]
    hip.hipImportExternalMemory.restype = ctypes.c_int
    hip.hipExternalMemoryGetMappedBuffer.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.POINTER(_HipExtMemBufferDesc),
    ]
    hip.hipExternalMemoryGetMappedBuffer.restype = ctypes.c_int
    hip.hipDestroyExternalMemory.argtypes = [ctypes.c_void_p]
    hip.hipDestroyExternalMemory.restype = ctypes.c_int
    hip.hipFree.argtypes = [ctypes.c_void_p]
    hip.hipFree.restype = ctypes.c_int
    return hip


def _resolve_pathtracer_library(plugin_path: str | Path | None = None) -> ctypes.CDLL:
    if plugin_path is not None:
        lib_path = str(plugin_path)
    else:
        lib_path = _find_loaded_library("libhdRadeonPathTracer.so")
        if lib_path is None:
            repo_root = Path(__file__).resolve().parents[1]
            cand = repo_root / "build" / "hd-radeon-pathtracer" / "plugin" / "libhdRadeonPathTracer.so"
            if cand.exists():
                lib_path = str(cand)
            else:
                lib_path = "libhdRadeonPathTracer.so"
    pt_lib = ctypes.CDLL(lib_path)
    fn = pt_lib.hdRadeonPathTracerExportAovFd
    fn.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    fn.restype = ctypes.c_int
    if hasattr(pt_lib, "hdRadeonPathTracerAovGeneration"):
        pt_lib.hdRadeonPathTracerAovGeneration.argtypes = []
        pt_lib.hdRadeonPathTracerAovGeneration.restype = ctypes.c_uint64
    return pt_lib


class RadeonPathTracerTensorBridge:
    """Zero-copy Vulkan -> HIP -> PyTorch AOV bridge for HdRadeonPathTracer."""

    def __init__(self, plugin_path: str | Path | None = None, hip_device: int = 0) -> None:
        self._pt = _resolve_pathtracer_library(plugin_path)
        self._hip = _resolve_hip_library()
        self._hip.hipInit(0)
        self._hip.hipSetDevice(int(hip_device))
        self._handles: list[MappedAovHandle] = []

    def current_aov_generation(self) -> int:
        gen_fn = getattr(self._pt, "hdRadeonPathTracerAovGeneration", None)
        return int(gen_fn()) if callable(gen_fn) else 0

    def map_aov(self, aov_name: str) -> MappedAovHandle:
        if aov_name not in AOV_SPECS:
            raise ValueError(f"Unsupported AOV {aov_name!r}; expected one of {sorted(AOV_SPECS)}")
        fd = ctypes.c_int(-1)
        alloc_sz = ctypes.c_uint64(0)
        data_sz = ctypes.c_uint64(0)
        w = ctypes.c_uint32(0)
        h = ctypes.c_uint32(0)
        ok = self._pt.hdRadeonPathTracerExportAovFd(
            aov_name.encode("utf-8"),
            ctypes.byref(fd),
            ctypes.byref(alloc_sz),
            ctypes.byref(data_sz),
            ctypes.byref(w),
            ctypes.byref(h),
        )
        if ok != 1 or fd.value < 0 or alloc_sz.value == 0 or data_sz.value == 0:
            if fd.value >= 0:
                try:
                    os.close(fd.value)
                except OSError:
                    pass
            raise RuntimeError(
                f"hdRadeonPathTracerExportAovFd({aov_name!r}) failed (ok={ok}, fd={fd.value})"
            )

        handle = import_external_memory_aov_fd(
            self._hip,
            aov_name=aov_name,
            fd=fd.value,
            alloc_bytes=int(alloc_sz.value),
            data_bytes=int(data_sz.value),
            width=int(w.value),
            height=int(h.value),
            generation=self.current_aov_generation(),
        )
        self._handles.append(handle)
        return handle

    def capture_multicam_batch(
        self,
        app: object,
        viewport: object,
        camera_paths: Iterable[str],
        aovs: Iterable[str] = ("color", "depth"),
        settle_frames: int = 6,
    ) -> tuple[dict[str, object], dict[str, object]]:
        """Render multiple USD cameras through HdRadeonPathTracer and stack GPU tensors on `cuda:0`.

        Each AOV is imported via zero-copy Vulkan -> HIP external memory and cloned on-device
        (GPU->GPU) into a batched `(N, H, W, ...)` `torch.Tensor` with zero CPU readback.
        """
        import torch

        aov_list = list(aovs)
        cam_list = list(camera_paths)
        per_aov: dict[str, list[torch.Tensor]] = {k: [] for k in aov_list}
        zero_copy_verified: dict[str, bool] = {k: True for k in aov_list}

        for cam_path in cam_list:
            viewport.camera_path = cam_path
            for _ in range(settle_frames):
                app.update()
            for aov_name in aov_list:
                handle = self.map_aov(aov_name)
                try:
                    live_view = handle.as_torch_tensor()
                    # Verify true zero-copy pointer identity before GPU->GPU batch copy.
                    if int(live_view.data_ptr()) != int(handle.dev_ptr):
                        zero_copy_verified[aov_name] = False
                    # Flip vertically (Vulkan/Hydra bottom-up -> image top-down) on GPU.
                    per_aov[aov_name].append(live_view.flip(0).clone())
                    # Synchronize before destroying the imported external memory handle so
                    # the GPU copy kernel never races with hipFree / hipDestroyExternalMemory.
                    torch.cuda.synchronize()
                finally:
                    handle.close()
                    if handle in self._handles:
                        self._handles.remove(handle)

        torch.cuda.synchronize()
        batched = {k: torch.stack(v, dim=0) for k, v in per_aov.items()}
        meta = {
            "num_cameras": len(cam_list),
            "camera_paths": cam_list,
            "zero_copy_ptr_match": zero_copy_verified,
            "shapes": {k: list(t.shape) for k, t in batched.items()},
            "dtypes": {k: str(t.dtype) for k, t in batched.items()},
            "devices": {k: str(t.device) for k, t in batched.items()},
        }
        return batched, meta

    def close(self) -> None:
        while self._handles:
            h = self._handles.pop()
            h.close()

    def __enter__(self) -> "RadeonPathTracerTensorBridge":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
