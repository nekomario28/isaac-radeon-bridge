# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline unit tests for scripts/probe-isaac7-ovstage-ovphysx.py."""

from __future__ import annotations

import importlib.util
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
PROBE_PATH = REPO_ROOT / "scripts" / "probe-isaac7-ovstage-ovphysx.py"


def _load_probe():
    spec = importlib.util.spec_from_file_location("probe_isaac7_ovstage_ovphysx", PROBE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_quat_xyzw_to_mat3x4_identity_and_90deg_z():
    mod = _load_probe()
    m_id = mod.quat_xyzw_to_mat3x4(np.array([1.5, 2.5, -3.5]), np.array([0.0, 0.0, 0.0, 1.0]), (2.0, 3.0, 4.0))
    assert np.allclose(m_id, [2.0, 0.0, 0.0, 1.5, 0.0, 3.0, 0.0, 2.5, 0.0, 0.0, 4.0, -3.5], atol=1e-6)

    s = math.sin(math.pi / 4.0)
    c = math.cos(math.pi / 4.0)
    m_rot = mod.quat_xyzw_to_mat3x4(np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, s, c]), (1.0, 1.0, 1.0))
    # +90 deg around Z maps (1, 0, 0) -> (0, 1, 0)
    v = np.array([m_rot[0], m_rot[4], m_rot[8]])
    assert np.allclose(v, [0.0, 1.0, 0.0], atol=1e-6)


def test_probe_gracefully_skips_when_ovstage_absent():
    proc = subprocess.run(
        [sys.executable, "-B", str(PROBE_PATH), "--skip-kernel-audit"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "ISAAC7_PROBE_SKIP" in proc.stdout or "ISAAC7_OVSTAGE_OVPHYSX_VERIFY=PASS" in proc.stdout
