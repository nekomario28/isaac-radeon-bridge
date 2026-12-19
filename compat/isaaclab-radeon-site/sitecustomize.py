# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Transparent runtime compatibility hook for unmodified NVIDIA Isaac Lab v3.0.0 on AMD Radeon.

Loaded automatically via PYTHONPATH by scripts/run-isaaclab-radeon.sh.

What it does (all opt-outable via env vars):
  1. ISAAC_RADEON_MJWARP_GRAPH_CONDITIONAL=0 (default):
     ROCm HIP 7.x does not yet provide CUDA 12.4 conditional graph WHILE nodes
     (cuGraphConditionalHandleCreate). MuJoCo-Warp already ships an official
     non-conditional CUDA Graph lowering (`m.opt.graph_conditional = False`).
     This hook transparently sets `opt.graph_conditional = False` in
     `mujoco_warp._src.io.put_model` so unmodified Isaac Lab tasks capture and
     replay full hardware CUDA Graphs on AMD Radeon (~11x speedup on RX 7800 XT)
     with zero edits to upstream Isaac Lab or MuJoCo-Warp.
  2. ISAAC_RADEON_CAMERA_FALLBACK=1 (default):
     Unmodified Isaac Lab v3.0.0 vision tasks default `CameraCfg.renderer_cfg`
     to `IsaacRtxRendererCfg` (which requires Kit + NVIDIA RTX). When running
     kitless on AMD Radeon, this hook transparently routes
     `isaaclab.utils.backend_utils.get_default_renderer_cfg()` to
     `NewtonWarpRendererCfg` (pure Warp GPU BVH ray tracing over ZLUDA).
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import os
import sys


def _patch_backend_utils(module: object) -> None:
    if getattr(module, "_isaac_radeon_camera_fallback_patched", False):
        return
    orig_get_default = getattr(module, "get_default_renderer_cfg", None)
    if not callable(orig_get_default):
        return

    def _radeon_get_default_renderer_cfg():
        if os.environ.get("ISAAC_RADEON_CAMERA_FALLBACK", "1") != "0":
            try:
                newton_renderers = importlib.import_module("isaaclab_newton.renderers")
                cfg_cls = getattr(newton_renderers, "NewtonWarpRendererCfg", None)
                if cfg_cls is not None:
                    return cfg_cls()
            except Exception:
                pass
        return orig_get_default()

    setattr(module, "get_default_renderer_cfg", _radeon_get_default_renderer_cfg)
    setattr(module, "_isaac_radeon_camera_fallback_patched", True)


def _patch_mujoco_warp_io(module: object) -> None:
    if getattr(module, "_isaac_radeon_graph_cond_patched", False):
        return
    orig_put_model = getattr(module, "put_model", None)
    if not callable(orig_put_model):
        return

    def _radeon_put_model(*args, **kwargs):
        model = orig_put_model(*args, **kwargs)
        opt = getattr(model, "opt", None)
        if opt is not None and hasattr(opt, "graph_conditional"):
            opt.graph_conditional = False
        return model

    setattr(module, "put_model", _radeon_put_model)
    setattr(module, "_isaac_radeon_graph_cond_patched", True)
    # Also update re-exported top-level mujoco_warp.put_model if already imported.
    top = sys.modules.get("mujoco_warp")
    if top is not None and getattr(top, "put_model", None) is orig_put_model:
        setattr(top, "put_model", _radeon_put_model)


class _RadeonPostImportLoader(importlib.abc.Loader):
    def __init__(self, wrapped: importlib.abc.Loader, callback):
        self._wrapped = wrapped
        self._callback = callback

    def create_module(self, spec):
        if hasattr(self._wrapped, "create_module"):
            return self._wrapped.create_module(spec)
        return None

    def exec_module(self, module):
        self._wrapped.exec_module(module)
        self._callback(module)

    def __getattr__(self, name):
        return getattr(self._wrapped, name)


class _RadeonMetaPathFinder(importlib.abc.MetaPathFinder):
    _TARGETS = frozenset({
        "mujoco_warp._src.io",
        "mujoco_warp",
        "isaaclab.utils.backend_utils",
    })

    def __init__(self) -> None:
        self._in_find = False

    def find_spec(self, fullname, path, target=None):
        if self._in_find or fullname not in self._TARGETS:
            return None
        self._in_find = True
        try:
            for finder in sys.meta_path:
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(fullname, path, target)
                if spec is not None and spec.loader is not None:
                    if fullname == "mujoco_warp._src.io":
                        if os.environ.get("ISAAC_RADEON_MJWARP_GRAPH_CONDITIONAL", "0") == "0":
                            spec.loader = _RadeonPostImportLoader(spec.loader, _patch_mujoco_warp_io)
                    elif fullname == "isaaclab.utils.backend_utils":
                        if os.environ.get("ISAAC_RADEON_CAMERA_FALLBACK", "1") != "0":
                            spec.loader = _RadeonPostImportLoader(spec.loader, _patch_backend_utils)
                    else:
                        if os.environ.get("ISAAC_RADEON_MJWARP_GRAPH_CONDITIONAL", "0") == "0":
                            def _sync_top(mod):
                                io_mod = sys.modules.get("mujoco_warp._src.io")
                                if io_mod is not None:
                                    _patch_mujoco_warp_io(io_mod)
                                    patched = getattr(io_mod, "put_model", None)
                                    if callable(patched) and hasattr(mod, "put_model"):
                                        setattr(mod, "put_model", patched)
                            spec.loader = _RadeonPostImportLoader(spec.loader, _sync_top)
                    return spec
        finally:
            self._in_find = False
        return None


def _install_hooks() -> None:
    need_mjw = os.environ.get("ISAAC_RADEON_MJWARP_GRAPH_CONDITIONAL", "0") == "0"
    need_cam = os.environ.get("ISAAC_RADEON_CAMERA_FALLBACK", "1") != "0"
    if not (need_mjw or need_cam):
        return
    if need_mjw and "mujoco_warp._src.io" in sys.modules:
        _patch_mujoco_warp_io(sys.modules["mujoco_warp._src.io"])
    if need_cam and "isaaclab.utils.backend_utils" in sys.modules:
        _patch_backend_utils(sys.modules["isaaclab.utils.backend_utils"])
    if not any(isinstance(f, _RadeonMetaPathFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _RadeonMetaPathFinder())


_install_hooks()
