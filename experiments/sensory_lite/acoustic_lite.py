#!/usr/bin/env python3
"""Approximate hearing/ultrasonic direct-path layer using PhysX occlusion.

This is not an RTX Acoustic/WPM replacement. It supports collision path-prefix
filters so a robot rig can ignore its own colliders when evaluating the direct
source-to-listener path.
"""
from __future__ import annotations

import math

from .raycast_lite import _prefix_tuple, _vec3, cast


def _delta(a, b):
    aa = _vec3(a, "listener")
    bb = _vec3(b, "source")
    return [bb[i] - aa[i] for i in range(3)]


def _norm(v):
    return math.sqrt(sum(x * x for x in v))


def free_field_received_db(source_db, distance_m, reference_distance_m=1.0):
    source_db = float(source_db)
    distance = float(distance_m)
    reference = float(reference_distance_m)
    if not all(math.isfinite(v) for v in (source_db, distance, reference)):
        raise ValueError("acoustic level/distance inputs must be finite")
    if distance < 0.0:
        raise ValueError("distance_m must be >= 0")
    if reference <= 0.0:
        raise ValueError("reference_distance_m must be > 0")
    d = max(distance, reference, 1e-6)
    return source_db - 20.0 * math.log10(d / reference)


def sample(
    listener,
    source,
    source_db=80.0,
    frequency_hz=1000.0,
    occlusion_penalty_db=18.0,
    endpoint_epsilon_m=1e-3,
    ignore_prefixes=(),
):
    listener = _vec3(listener, "listener")
    source = _vec3(source, "source")
    source_level = float(source_db)
    frequency = float(frequency_hz)
    penalty = float(occlusion_penalty_db)
    endpoint_epsilon = float(endpoint_epsilon_m)
    if not all(math.isfinite(v) for v in (source_level, frequency, penalty, endpoint_epsilon)):
        raise ValueError("frequency/penalty/epsilon must be finite")
    if frequency <= 0.0:
        raise ValueError("frequency_hz must be > 0")
    if penalty < 0.0:
        raise ValueError("occlusion_penalty_db must be >= 0")
    if endpoint_epsilon < 0.0:
        raise ValueError("endpoint_epsilon_m must be >= 0")

    dv = _delta(listener, source)
    dist = _norm(dv)
    if dist <= 1e-9:
        return {
            "distance_m": 0.0,
            "occluded": False,
            "received_db": source_level,
            "frequency_hz": frequency,
            "direction": [0.0, 0.0, 0.0],
        }

    direction = [x / dist for x in dv]
    eps = min(endpoint_epsilon, dist * 0.25)
    origin = [listener[i] + direction[i] * eps for i in range(3)]
    max_distance = dist - 2.0 * eps

    # If epsilon consumes the entire practical segment, there is no interior
    # line to query. This only occurs for extremely short source distances.
    if max_distance <= 1e-12:
        hit = {"hit": False}
    else:
        hit = cast(
            origin,
            direction,
            max_distance=max_distance,
            ignore_prefixes=ignore_prefixes,
        )
    occluded = bool(hit.get("hit", False))
    db = free_field_received_db(source_level, dist) - (penalty if occluded else 0.0)
    return {
        "distance_m": dist,
        "occluded": occluded,
        "received_db": db,
        "frequency_hz": frequency,
        "direction": direction,
        "ray_origin": origin,
        "ray_length_m": max(0.0, max_distance),
        "ignored_collision_prefixes": list(_prefix_tuple(ignore_prefixes)),
        "hit": dict(hit) if occluded else None,
    }
