# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Focused submodules behind `compat.isaaclab_radeon_renderer`.

`compat.isaaclab_radeon_renderer` stays the single public entry point for the kitless
Radeon path tracer backend and re-exports every helper below at module level, so
existing `from compat.isaaclab_radeon_renderer import ...` imports keep working.

  - `geometry_camera`: pure-NumPy procedural primitives and GLSL camera matrices.
  - `usd_extract`: USD stage/light/material/pose/distortion extraction and guards.

Nothing is imported eagerly here: the parent module is the authority for which helpers
are part of its public surface.
"""

from __future__ import annotations
