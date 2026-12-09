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
"""

from __future__ import annotations

import importlib.abc
import os
import sys
from typing import Any

if os.environ.get("ISAAC_RADEON_SENSOR_COMPAT", "0") == "1":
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


class _SingleGpuLoaderWrapper(importlib.abc.Loader):
    """Wrap the real SimulationApp loader to default multi_gpu=False without mutating Isaac Sim files."""

    def __init__(self, wrapped: Any) -> None:
        self._wrapped = wrapped

    def create_module(self, spec: Any) -> Any:
        fn = getattr(self._wrapped, "create_module", None)
        return fn(spec) if callable(fn) else None

    def exec_module(self, module: Any) -> None:
        self._wrapped.exec_module(module)
        sim_cls = getattr(module, "SimulationApp", None)
        cfg = getattr(sim_cls, "DEFAULT_LAUNCHER_CONFIG", None)
        if isinstance(cfg, dict) and cfg.get("multi_gpu") is True:
            cfg["multi_gpu"] = False


class _SingleGpuDefaultFinder(importlib.abc.MetaPathFinder):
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
                    spec.loader = _SingleGpuLoaderWrapper(spec.loader)
                    return spec
        finally:
            self._active = False
        return None


if (
    os.environ.get("ISAAC_RADEON_SINGLE_GPU_DEFAULT", "0") == "1"
    and os.environ.get("ISAAC_RADEON_ALLOW_MULTI_GPU", "0") != "1"
):
    _SINGLE_GPU_FINDER = _SingleGpuDefaultFinder()
    if _SINGLE_GPU_FINDER not in sys.meta_path:
        sys.meta_path.insert(0, _SINGLE_GPU_FINDER)
