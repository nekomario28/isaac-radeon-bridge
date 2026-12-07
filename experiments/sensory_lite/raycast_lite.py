#!/usr/bin/env python3
"""Range query compatibility layer.

Default behavior remains the low-level PhysX scene-query fallback.  P15 adds an
explicit opt-in direct Vulkan batch backend: configure it from a USD stage with
``vulkan_ray_backend.configure_stage_backend`` and set
``ISAAC_RADEON_RAY_BACKEND=vulkan``.  Queries requiring per-collider filtering
continue to use PhysX because the P15 flattened Vulkan snapshot does not yet
preserve collider-path identity.
"""
from __future__ import annotations

import math
import os


def _vec3(value, name):
    try:
        vals = tuple(float(v) for v in value)
    except Exception as exc:
        raise ValueError(f"{name} must be a 3-vector") from exc
    if len(vals) != 3:
        raise ValueError(f"{name} must contain exactly 3 values")
    if not all(math.isfinite(v) for v in vals):
        raise ValueError(f"{name} must contain finite values")
    return vals


def _normalized(direction):
    vals = _vec3(direction, "direction")
    n = math.sqrt(sum(v * v for v in vals))
    if n <= 1e-12:
        raise ValueError("direction must be non-zero")
    return tuple(v / n for v in vals)


def _distance(value):
    d = float(value)
    if not math.isfinite(d) or d <= 0.0:
        raise ValueError("max_distance must be a finite value > 0")
    return d


def _hit_to_dict(hit):
    if isinstance(hit, dict):
        return dict(hit)
    out = {"hit": True}
    for source, dest in (
        ("position", "position"),
        ("normal", "normal"),
        ("distance", "distance"),
        ("collision", "collision"),
        ("collision_encoded", "collision_encoded"),
        ("rigid_body", "rigidBody"),
        ("rigidBody", "rigidBody"),
        ("rigid_body_encoded", "rigidBodyEncoded"),
        ("material", "material"),
        ("face_index", "face_index"),
        ("protoIndex", "protoIndex"),
    ):
        if hasattr(hit, source):
            out[dest] = getattr(hit, source)
    return out


def _collision_path(hit):
    for key in ("collision", "rigidBody", "rigid_body", "body"):
        value = hit.get(key)
        if value:
            return str(value)
    return ""


def _prefix_tuple(prefixes):
    if prefixes is None:
        return ()
    if isinstance(prefixes, str):
        return (prefixes,)
    return tuple(str(x) for x in prefixes)


def _is_ignored(path: str, prefixes) -> bool:
    if not path:
        return False
    for prefix in prefixes:
        prefix = str(prefix).rstrip("/")
        if not prefix:
            continue
        if path == prefix or path.startswith(prefix + "/"):
            return True
    return False


def _vulkan_backend():
    if os.environ.get("ISAAC_RADEON_RAY_BACKEND", "").strip().lower() != "vulkan":
        return None
    try:
        from experiments.sensory_lite.vulkan_ray_backend import get_active_backend
        return get_active_backend()
    except Exception:
        if os.environ.get("ISAAC_RADEON_RAY_BACKEND_STRICT") == "1":
            raise
        return None


def cast_all(origin, direction, max_distance=100.0, both_sides=False, ignore_prefixes=()):
    import carb
    from omni.physx import get_physx_scene_query_interface

    origin3 = _vec3(origin, "origin")
    direction3 = _normalized(direction)
    distance = _distance(max_distance)
    ignored = _prefix_tuple(ignore_prefixes)
    hits = []

    def report(hit):
        item = _hit_to_dict(hit)
        if not _is_ignored(_collision_path(item), ignored):
            hits.append(item)
        return True

    q = get_physx_scene_query_interface()
    q.raycast_all(
        carb.Float3(*origin3),
        carb.Float3(*direction3),
        distance,
        report,
        bool(both_sides),
    )
    hits.sort(key=lambda item: float(item.get("distance", float("inf"))))
    return hits


def cast(origin, direction, max_distance=100.0, both_sides=False, ignore_prefixes=()):
    origin3 = _vec3(origin, "origin")
    direction3 = _normalized(direction)
    distance = _distance(max_distance)
    ignored = _prefix_tuple(ignore_prefixes)

    backend = _vulkan_backend()
    if backend is not None and not ignored and not both_sides:
        try:
            return backend.cast(origin3, direction3, max_distance=distance)
        except Exception:
            if os.environ.get("ISAAC_RADEON_RAY_BACKEND_STRICT") == "1":
                raise

    import carb
    from omni.physx import get_physx_scene_query_interface
    if ignored:
        hits = cast_all(origin3, direction3, distance, both_sides, ignored)
        if hits:
            item = dict(hits[0])
            item["hit"] = True
            return item
        return {"hit": False, "backend": "physx"}

    q = get_physx_scene_query_interface()
    out = dict(q.raycast_closest(
        carb.Float3(*origin3),
        carb.Float3(*direction3),
        distance,
        bool(both_sides),
    ))
    out.setdefault("backend", "physx")
    return out


def cast_batch(origins, directions, max_distance=100.0, ignore_prefixes=()):
    """Batch-first API used by P15 LiDAR.

    Vulkan executes the full batch in one dispatch.  PhysX fallback preserves
    behavior by issuing closest-ray queries one at a time.
    """
    origins = list(origins)
    directions = list(directions)
    if len(origins) != len(directions) or not origins:
        raise ValueError("origins and directions must have the same non-zero length")
    ignored = _prefix_tuple(ignore_prefixes)
    backend = _vulkan_backend()
    if backend is not None and not ignored:
        try:
            return backend.cast_batch(origins, directions, max_distance=_distance(max_distance))
        except Exception:
            if os.environ.get("ISAAC_RADEON_RAY_BACKEND_STRICT") == "1":
                raise
    return [cast(o, d, max_distance=max_distance, ignore_prefixes=ignored)
            for o, d in zip(origins, directions)]
