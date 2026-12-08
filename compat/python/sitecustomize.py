# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Opt-in automatic sensor adapter registration when ISAAC_RADEON_SENSOR_COMPAT=1.

Placed in `compat/python/` (prepended to PYTHONPATH by `setup_python_env.sh` and
`./python.sh`). Only activates when `ISAAC_RADEON_SENSOR_COMPAT=1`, keeping default
Python startup completely untouched.
"""

from __future__ import annotations

import os

if os.environ.get("ISAAC_RADEON_SENSOR_COMPAT", "0") == "1":
    try:
        from isaac_radeon_sensors import _META_FINDER
        import sys

        if _META_FINDER not in sys.meta_path:
            sys.meta_path.insert(0, _META_FINDER)
    except Exception:
        pass
