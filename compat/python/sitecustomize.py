# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Opt-in runtime compatibility hooks for unmodified Isaac Sim Python scripts.

Placed in `compat/python/` (prepended to PYTHONPATH by `setup_python_env.sh` and
`./python.sh`). Only activates when explicit opt-in env vars are set, keeping
default Python startup completely untouched:
  - `ISAAC_RADEON_SENSOR_COMPAT=1`: registers RadeonCamera / RadeonLidar aliases.
  - `ISAAC_RADEON_SINGLE_GPU_DEFAULT=1`: defaults `SimulationApp` to single-GPU
    (`multi_gpu=False`) on dGPU+iGPU systems so secondary Ryzen iGPUs do not
    trigger `No CUDA device found for graphics device 1` / `CUDA error 101`
    noise (explicit `SimulationApp({"multi_gpu": True})` or
    `ISAAC_RADEON_ALLOW_MULTI_GPU=1` still opts in to multi-GPU).
  - `ISAAC_RADEON_ROCM_TORCH_DIR`: redirects `torch` (and companion ROCm wheels)
    to a native ROCm PyTorch overlay while preloading system `libdrm` so Mesa
    RADV Vulkan, PhysX 5 GPU, Warp ZLUDA, and PyTorch GPU coexist in-process
    instead of hitting `cudaErrorSymbolNotFound` on Isaac Sim's SASS-only
    `torch+cu128` bundle (opt out via `ISAAC_RADEON_DISABLE_ROCM_TORCH=1`).
"""

from __future__ import annotations

import ctypes
import importlib
import importlib.abc
import importlib.machinery
import os
import sys
from typing import Any

try:
    from radeon_config import parse_env_bool as _parse_env_bool, trace_event as _trace_event
except Exception:
    try:
        from compat.python.radeon_config import parse_env_bool as _parse_env_bool, trace_event as _trace_event
    except Exception:
        def _trace_event(layer: str, action: str, **fields: Any) -> None:
            return None

        def _parse_env_bool(name: str, default: bool, *, trace_layer: str = "ENV") -> bool:
            raw = os.environ.get(name)
            if raw is None or raw.strip() == "":
                return bool(default)
            norm = raw.strip().lower()
            if norm in ("1", "true", "yes", "on"):
                return True
            if norm in ("0", "false", "no", "off"):
                return False
            return bool(default)


if _parse_env_bool("ISAAC_RADEON_SENSOR_COMPAT", False, trace_layer="SENSORS") or _parse_env_bool(
    "ISAAC_RADEON_REPLICATOR_COMPAT", False, trace_layer="SENSORS"
):
    try:
        from isaac_radeon_sensors import _META_FINDER

        if _META_FINDER not in sys.meta_path:
            sys.meta_path.insert(0, _META_FINDER)
    except Exception:
        pass


_SIM_APP_MODULES = frozenset(
    {
        "simulation_app.simulation_app",
        "isaacsim.simulation_app.simulation_app",
        "omni.isaac.kit.simulation_app",
    }
)

# typing_extensions: torch >= 2.15 imports names (e.g. `Format`) newer than Isaac Sim's prebundled copy has,
# so it must come from the overlay as well (it is backwards compatible).
_ROCM_TORCH_TOP_LEVEL = frozenset({"torch", "torchvision", "torchaudio", "triton", "typing_extensions"})
_SYSTEM_LIBDRM_PRELOADED = False


def _active_rocm_torch_dir() -> str:
    if _parse_env_bool("ISAAC_RADEON_DISABLE_ROCM_TORCH", False, trace_layer="ROCM_TORCH"):
        return ""
    candidate = os.environ.get("ISAAC_RADEON_ROCM_TORCH_DIR", "").strip()
    if candidate and os.path.isdir(candidate):
        return candidate
    return ""


def _preload_system_libdrm() -> None:
    global _SYSTEM_LIBDRM_PRELOADED
    if _SYSTEM_LIBDRM_PRELOADED:
        return
    _SYSTEM_LIBDRM_PRELOADED = True
    for libname in ("libdrm.so.2", "libdrm_amdgpu.so.1"):
        try:
            ctypes.CDLL(libname, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass


class _RocmTorchFinder(importlib.abc.MetaPathFinder):
    """Resolve `torch` from a native ROCm PyTorch overlay before Isaac Sim's SASS-only bundle."""

    def __init__(self, rocm_dir: str) -> None:
        self._rocm_dir = rocm_dir
        self._active = False

    def _find_overlay_submodule(self, fullname: str, path: Any, target: Any) -> Any:
        """Keep submodules of an overlay package inside the overlay.

        Kit's extension importer resolves dotted names from the extension folders without looking at the parent
        package's ``__path__``. A submodule that torch imports lazily after Kit has started (torch >= 2.15 does this
        for ``torch._dynamo`` on the first optimizer step) would otherwise come from Isaac Sim's bundled torch and
        fail against the overlay's modules.
        """
        top = fullname.partition(".")[0]
        if top not in _ROCM_TORCH_TOP_LEVEL:
            return None
        top_file = getattr(sys.modules.get(top), "__file__", None) or ""
        if not top_file.startswith(self._rocm_dir + os.sep):
            return None
        try:
            return importlib.machinery.PathFinder.find_spec(fullname, list(path), target)
        except Exception:
            return None

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if not self._active and path is not None and "." in fullname:
            return self._find_overlay_submodule(fullname, path, target)
        if self._active or path is not None or fullname not in _ROCM_TORCH_TOP_LEVEL:
            return None
        self._active = True
        try:
            spec = importlib.machinery.PathFinder.find_spec(fullname, [self._rocm_dir], target)
            if spec is not None:
                _preload_system_libdrm()
                if self._rocm_dir not in sys.path:
                    sys.path.append(self._rocm_dir)
                _trace_event("ROCM_TORCH", "redirect_import", module=fullname, rocm_dir=self._rocm_dir)
                return spec
        finally:
            self._active = False
        return None


_SINGLE_GPU_ENABLED = _parse_env_bool(
    "ISAAC_RADEON_SINGLE_GPU_DEFAULT", False, trace_layer="SINGLE_GPU"
) and not _parse_env_bool("ISAAC_RADEON_ALLOW_MULTI_GPU", False, trace_layer="SINGLE_GPU")
_ROCM_TORCH_DIR = _active_rocm_torch_dir()
_REPLICATOR_COMPAT_ENABLED = _parse_env_bool(
    "ISAAC_RADEON_REPLICATOR_COMPAT", False, trace_layer="SENSORS"
)


class _SimulationAppLoaderWrapper(importlib.abc.Loader):
    """Wrap the real SimulationApp loader without mutating Isaac Sim files."""

    def __init__(self, wrapped: Any) -> None:
        self._wrapped = wrapped

    def create_module(self, spec: Any) -> Any:
        fn = getattr(self._wrapped, "create_module", None)
        return fn(spec) if callable(fn) else None

    def exec_module(self, module: Any) -> None:
        self._wrapped.exec_module(module)
        sim_cls = getattr(module, "SimulationApp", None)
        if _SINGLE_GPU_ENABLED:
            cfg = getattr(sim_cls, "DEFAULT_LAUNCHER_CONFIG", None)
            if isinstance(cfg, dict) and cfg.get("multi_gpu") is True:
                cfg["multi_gpu"] = False
                _trace_event("SINGLE_GPU", "default_multi_gpu_disabled", module=getattr(module, "__name__", ""))
        if sim_cls is not None and _parse_env_bool("ISAAC_RADEON_CARB_PREWARM", True, trace_layer="ENV"):
            # Kit 110.x intermittently deadlocks in Carbonite plugin startup (carb.dictionary on the
            # main thread vs carb.settings on omni::kit::AppSettings' async thread; seen on Strix Halo
            # in roughly 1 of 30 launches, with and without this bridge). Starting the three kernel
            # plugins on the main thread before IApp.startup() removes the race.
            orig_start = getattr(sim_cls, "_start_app", None)
            if callable(orig_start) and not getattr(orig_start, "_isaac_radeon_carb_prewarm", False):

                def _prewarmed_start_app(self_app: Any, *args: Any, **kwargs: Any) -> Any:
                    try:
                        import carb

                        kernel = os.path.join(os.environ.get("CARB_APP_PATH", ""), "kernel", "plugins")
                        if os.path.isdir(kernel):
                            carb.get_framework().load_plugins(
                                loaded_file_wildcards=[
                                    "carb.dictionary.plugin",
                                    "carb.tokens.plugin",
                                    "carb.settings.plugin",
                                ],
                                search_paths=[kernel],
                            )
                            import carb.dictionary
                            import carb.settings
                            import carb.tokens

                            carb.dictionary.get_dictionary()
                            carb.tokens.get_tokens_interface()
                            carb.settings.get_settings()
                            _trace_event("ENV", "carb_kernel_plugins_prewarmed")
                    except Exception:
                        pass
                    return orig_start(self_app, *args, **kwargs)

                _prewarmed_start_app._isaac_radeon_carb_prewarm = True  # type: ignore[attr-defined]
                sim_cls._start_app = _prewarmed_start_app
        if (_ROCM_TORCH_DIR or _REPLICATOR_COMPAT_ENABLED) and sim_cls is not None:
            orig_init = getattr(sim_cls, "__init__", None)
            if callable(orig_init) and not getattr(orig_init, "_isaac_radeon_rocm_torch_wrapped", False):

                def _wrapped_init(self_app: Any, *args: Any, **kwargs: Any) -> None:
                    if _ROCM_TORCH_DIR and "torch" not in sys.modules:
                        _preload_system_libdrm()
                        try:
                            importlib.import_module("torch")
                        except Exception:
                            pass
                    orig_init(self_app, *args, **kwargs)
                    if _ROCM_TORCH_DIR:
                        # Kit puts its own importers first while it starts; the overlay finder must stay ahead of them.
                        finder = globals().get("_ROCM_TORCH_FINDER")
                        if finder is not None and sys.meta_path and sys.meta_path[0] is not finder:
                            try:
                                sys.meta_path.remove(finder)
                            except ValueError:
                                pass
                            sys.meta_path.insert(0, finder)
                    if _REPLICATOR_COMPAT_ENABLED:
                        try:
                            from isaac_radeon_rtx_sdg import patch_loaded_replicator_module

                            patch_loaded_replicator_module()
                        except Exception:
                            pass

                _wrapped_init._isaac_radeon_rocm_torch_wrapped = True  # type: ignore[attr-defined]
                sim_cls.__init__ = _wrapped_init


class _SimulationAppCompatFinder(importlib.abc.MetaPathFinder):
    def __init__(self) -> None:
        self._active = False

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if self._active or fullname not in _SIM_APP_MODULES:
            return None
        self._active = True
        try:
            for finder in sys.meta_path:
                if finder is self:
                    continue
                find_spec = getattr(finder, "find_spec", None)
                if not callable(find_spec):
                    continue
                spec = find_spec(fullname, path, target)
                if spec is not None and spec.loader is not None:
                    spec.loader = _SimulationAppLoaderWrapper(spec.loader)
                    return spec
        finally:
            self._active = False
        return None


try:
    # Isaac Lab on Kit + GPU PhysX: poses of cameras mounted on moving bodies (Fabric is not updated under ZLUDA).
    import isaac_radeon_lab_frames

    isaac_radeon_lab_frames.install()
except Exception:
    pass

if _ROCM_TORCH_DIR:
    _ROCM_TORCH_FINDER = _RocmTorchFinder(_ROCM_TORCH_DIR)
    if _ROCM_TORCH_FINDER not in sys.meta_path:
        sys.meta_path.insert(0, _ROCM_TORCH_FINDER)
    try:
        # PyTorch for ROCm 10.x has no TorchScript; keep `@torch.jit.script` code importable.
        import isaac_radeon_torch_compat

        isaac_radeon_torch_compat.install()
    except Exception:
        pass

if _SINGLE_GPU_ENABLED or _ROCM_TORCH_DIR or _REPLICATOR_COMPAT_ENABLED:
    _SIM_APP_COMPAT_FINDER = _SimulationAppCompatFinder()
    if _SIM_APP_COMPAT_FINDER not in sys.meta_path:
        sys.meta_path.insert(0, _SIM_APP_COMPAT_FINDER)
