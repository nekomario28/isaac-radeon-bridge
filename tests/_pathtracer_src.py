# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared source-reader helpers for HdRadeonPathTracer structural tests."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PT_DIR = REPO_ROOT / "plugins" / "hdRadeonPathTracer"


def read_vk_engine_sources() -> str:
    """Return concatenated source text of PathTracerEngine headers + pt_*.cpp units."""
    files = [PT_DIR / "pt_types.hpp", PT_DIR / "radeon_pathtracer_vk.hpp"]
    files.extend(sorted(PT_DIR.glob("pt_*.cpp")))
    return "\n".join(p.read_text(encoding="utf-8") for p in files if p.is_file())


def read_hydra_sources() -> str:
    """Return concatenated source text of Hydra delegate headers + hydra_*.cpp units."""
    files = sorted(PT_DIR.glob("hydra_*.hpp"))
    files.append(PT_DIR / "hdRadeonPathTracer.cpp")
    files.extend(sorted(PT_DIR.glob("hydra_*.cpp")))
    return "\n".join(p.read_text(encoding="utf-8") for p in files if p.is_file())


def read_pathtracer_shader_sources() -> str:
    """Return concatenated source text of radeon-pathtracer.comp + all shaders/include/*.glsl."""
    sh_dir = REPO_ROOT / "shaders"
    files = [sh_dir / "radeon-pathtracer.comp"]
    files.extend(sorted((sh_dir / "include").glob("*.glsl")))
    return "\n".join(p.read_text(encoding="utf-8") for p in files if p.is_file())
