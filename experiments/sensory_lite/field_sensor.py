#!/usr/bin/env python3
"""Generic scalar-field sensor for smell/temperature/etc.

CSV rows are x,y,z,value. Sampling uses inverse-distance weighting and stays
simulator-agnostic so a CFD/GADEN bridge can feed it later.
"""
from __future__ import annotations

import csv
import math


def _finite(value, name):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def load_csv(path):
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"x", "y", "z", "value"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError("field CSV missing columns: " + ", ".join(sorted(missing)))
        for line_no, r in enumerate(reader, 2):
            try:
                rows.append(tuple(_finite(r[key], key) for key in ("x", "y", "z", "value")))
            except Exception as exc:
                raise ValueError(f"invalid field CSV row {line_no}: {exc}") from exc
    if not rows:
        raise ValueError("field CSV contains no data rows")
    return rows


def sample_idw(points, position, k=8, power=2.0):
    if not points:
        raise ValueError("empty field")
    k = int(k)
    power = _finite(power, "power")
    if k < 1:
        raise ValueError("k must be >= 1")
    if power <= 0.0:
        raise ValueError("power must be > 0")

    try:
        pos = tuple(_finite(v, "position") for v in position)
    except Exception as exc:
        raise ValueError("position must be a finite 3-vector") from exc
    if len(pos) != 3:
        raise ValueError("position must contain exactly 3 values")
    px, py, pz = pos

    ds = []
    exact = []
    for i, point in enumerate(points):
        if len(point) != 4:
            raise ValueError(f"field point {i} must contain x,y,z,value")
        x, y, z, value = (_finite(v, f"point[{i}]") for v in point)
        d = math.sqrt((x - px) ** 2 + (y - py) ** 2 + (z - pz) ** 2)
        if d <= 1e-12:
            exact.append(value)
        else:
            ds.append((d, value))

    # Multiple samples at the exact same location should not be order-dependent.
    if exact:
        return sum(exact) / len(exact)

    ds.sort(key=lambda item: item[0])
    ds = ds[: min(k, len(ds))]
    weights = [1.0 / (d ** power) for d, _ in ds]
    denom = sum(weights)
    if not math.isfinite(denom) or denom <= 0.0:
        raise ValueError("invalid IDW weight sum")
    return sum(w * value for w, (_, value) in zip(weights, ds)) / denom
