#!/usr/bin/env python3
"""Minimal non-RTX LiDAR built on the shared raycast compatibility layer."""
from __future__ import annotations

import math

from experiments.sensory_lite import raycast_lite


def directions(azimuth_samples=1024, vertical_angles=(-15.0, -5.0, 5.0, 15.0), yaw_offset_deg=0.0):
    azimuth_samples = int(azimuth_samples)
    if azimuth_samples <= 0:
        raise ValueError("azimuth_samples must be > 0")
    vertical_angles = tuple(float(v) for v in vertical_angles)
    if not vertical_angles:
        raise ValueError("vertical_angles must be non-empty")
    yaw_offset = math.radians(float(yaw_offset_deg))
    out = []
    for vertical in vertical_angles:
        pitch = math.radians(vertical)
        cp = math.cos(pitch)
        for az in range(azimuth_samples):
            yaw = yaw_offset + 2.0 * math.pi * az / azimuth_samples
            out.append((cp * math.cos(yaw), cp * math.sin(yaw), math.sin(pitch)))
    return out


def scan(origin, azimuth_samples=1024, vertical_angles=(-15.0, -5.0, 5.0, 15.0),
         max_distance=100.0, yaw_offset_deg=0.0, ignore_prefixes=()):
    dirs = directions(azimuth_samples, vertical_angles, yaw_offset_deg)
    origins = [tuple(origin)] * len(dirs)
    hits = raycast_lite.cast_batch(origins, dirs, max_distance=max_distance,
                                   ignore_prefixes=ignore_prefixes)
    return {
        "origin": tuple(float(x) for x in origin),
        "azimuth_samples": int(azimuth_samples),
        "vertical_angles": tuple(float(v) for v in vertical_angles),
        "ray_count": len(dirs),
        "hits": hits,
    }
