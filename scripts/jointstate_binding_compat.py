#!/usr/bin/env python3
"""Narrow compatibility reader for Isaac Sim 6.0.1 JointState multi-DOF binding.

The official C++ IJointStateSensor remains authoritative. The fallback is used
only when the Python binding presents a collapsed multi-DOF array while a direct
C++ Carbonite read from the same sensor contains distinct values.
"""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any


_EPS = 1.0e-6


def _values(reading: Any) -> dict[str, Any]:
    dof_names = list(reading.dof_names)
    return {
        "dof_count": int(getattr(reading, "dof_count", len(dof_names))),
        "dof_names": dof_names,
        "positions": [float(v) for v in reading.positions],
        "velocities": [float(v) for v in reading.velocities],
        "efforts": [float(v) for v in reading.efforts],
        "dof_types": [int(v) for v in reading.dof_types],
        "stage_meters_per_unit": float(reading.stage_meters_per_unit),
    }


def _spread(values: list[float]) -> float:
    return max(values) - min(values) if values else 0.0


class JointStateBindingCompat:
    """Read JointState through pybind, falling back to the same official C++ sensor only on proven collapse."""

    def __init__(self, provider_plugin: str | Path):
        self._lib = ctypes.CDLL(str(Path(provider_plugin)))
        self._read = self._lib.isaacRadeonAuditJointState
        self._read.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int,
        ]
        self._read.restype = ctypes.c_int

    def _read_cpp(self, articulation_root_path: str, capacity: int) -> dict[str, Any] | None:
        positions = (ctypes.c_float * capacity)()
        velocities = (ctypes.c_float * capacity)()
        efforts = (ctypes.c_float * capacity)()
        dof_types = (ctypes.c_uint8 * capacity)()
        count = int(
            self._read(
                articulation_root_path.encode("utf-8"),
                positions,
                velocities,
                efforts,
                dof_types,
                capacity,
            )
        )
        if count <= 0 or count > capacity:
            return None
        return {
            "dof_count": count,
            "positions": [float(positions[i]) for i in range(count)],
            "velocities": [float(velocities[i]) for i in range(count)],
            "efforts": [float(efforts[i]) for i in range(count)],
            "dof_types": [int(dof_types[i]) for i in range(count)],
        }

    def snapshot(self, reading: Any, articulation_root_path: str) -> tuple[dict[str, Any], str, dict[str, Any] | None]:
        py = _values(reading)
        count = py["dof_count"]
        if count <= 1:
            return py, "python_binding", None

        # Only pay for the direct Carbonite read when the Python result has the
        # exact failure signature observed on the imported 8-DOF articulation.
        py_collapsed = (
            len(py["positions"]) == count
            and len(py["velocities"]) == count
            and len(py["efforts"]) == count
            and _spread(py["positions"]) <= _EPS
            and _spread(py["velocities"]) <= _EPS
            and _spread(py["efforts"]) <= _EPS
        )
        if not py_collapsed:
            return py, "python_binding", None

        cpp = self._read_cpp(articulation_root_path, max(16, count))
        if cpp is None or cpp["dof_count"] != count:
            return py, "python_binding_collapsed_cpp_unavailable", cpp

        cpp_distinct = (
            _spread(cpp["positions"]) > _EPS
            or _spread(cpp["velocities"]) > _EPS
            or _spread(cpp["efforts"]) > _EPS
        )
        if not cpp_distinct:
            # A genuinely equal all-DOF state is not a binding failure.
            return py, "python_binding_equal_state", cpp

        corrected = {
            **py,
            "positions": cpp["positions"],
            "velocities": cpp["velocities"],
            "efforts": cpp["efforts"],
            "dof_types": cpp["dof_types"],
        }
        return corrected, "cpp_carbonite_jointstate_fallback", cpp
