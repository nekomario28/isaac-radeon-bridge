# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Keep TorchScript-decorated code importable on PyTorch builds that removed TorchScript.

The only PyTorch wheels built for ROCm 10.x (``torch>=2.15`` from ``download.pytorch.org/whl/rocm10.*``)
ship ``torch.jit`` without ``script`` / ``trace``. Isaac Lab v3.0.0 decorates about 50 plain tensor helpers
with ``@torch.jit.script`` (``isaaclab/utils/math.py`` and friends), so ``import isaaclab`` fails with
``AttributeError: module 'torch.jit' has no attribute 'script'``.

Those helpers are ordinary Python functions that run unchanged in eager mode, so the missing decorators
are restored as identity functions. Nothing is changed on PyTorch builds that still have TorchScript.
Serialising a scripted module (``torch.jit.save`` of a policy) stays unavailable on such builds; export
policies with ONNX or ``torch.export`` instead.
"""

from __future__ import annotations

import importlib.abc
import importlib.util
import sys
from typing import Any

_APPLIED_ATTR = "_isaac_radeon_torchscript_shim"


def _identity_decorator(obj: Any = None, *args: Any, **kwargs: Any) -> Any:
    """Work both as ``@decorator`` and as ``@decorator(...)``."""
    if obj is None or not (callable(obj) or isinstance(obj, type)):
        return lambda target: target
    return obj


def apply(torch_module: Any = None) -> list[str]:
    """Restore missing TorchScript decorators on ``torch.jit``. Returns the names that were added."""
    torch_module = torch_module or sys.modules.get("torch")
    jit = getattr(torch_module, "jit", None)
    if jit is None:
        return []
    added: list[str] = []
    for name in ("script", "export", "unused", "ignore", "script_if_tracing"):
        if not hasattr(jit, name):
            setattr(jit, name, _identity_decorator)
            added.append(name)
    for name in ("is_scripting", "is_tracing"):
        if not hasattr(jit, name):
            setattr(jit, name, lambda: False)
            added.append(name)
    if added:
        setattr(jit, _APPLIED_ATTR, tuple(added))
    return added


class _PostImportLoader(importlib.abc.Loader):
    def __init__(self, wrapped: Any) -> None:
        self._wrapped = wrapped

    def create_module(self, spec: Any) -> Any:
        fn = getattr(self._wrapped, "create_module", None)
        return fn(spec) if callable(fn) else None

    def exec_module(self, module: Any) -> None:
        self._wrapped.exec_module(module)
        apply(module)


class _TorchCompatFinder(importlib.abc.MetaPathFinder):
    """Run :func:`apply` right after ``torch`` is imported, whichever finder provides it."""

    def __init__(self) -> None:
        self._active = False

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname != "torch" or self._active:
            return None
        self._active = True
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            self._active = False
        if spec is None or spec.loader is None or isinstance(spec.loader, _PostImportLoader):
            return spec
        spec.loader = _PostImportLoader(spec.loader)
        return spec


def install() -> None:
    """Patch ``torch`` now if it is already imported, otherwise as soon as it is."""
    if "torch" in sys.modules:
        apply(sys.modules["torch"])
        return
    if not any(isinstance(f, _TorchCompatFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _TorchCompatFinder())
