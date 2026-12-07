#!/usr/bin/env python3
"""Collision-group hardening for the P17 persistent scene backend.

`CollisionGroupTable` is the authoritative group-pair oracle. Group membership
is evaluated directly with each group's `CollectionMembershipQuery.IsPathIncluded`
rather than by pre-enumerating paths, so expansion rules and collection
semantics stay aligned with OpenUSD.

Isaac Sim 6.0.1's OpenUSD 25.11 Python bindings expose the table's group list as
``GetGroups()``. Newer OpenUSD releases expose ``GetCollisionGroups()``. Keep
both spellings at this boundary so the production filter does not silently
turn into an allow-all policy when the binding revision changes.
"""
from __future__ import annotations

from experiments.sensory_lite.vulkan_scene_cache_p17 import (
    CollisionFilterIndex,
    VulkanSceneBackendP17,
)
from experiments.sensory_lite.vulkan_scene_cache_p17_point_instancer import (
    PointInstancerSceneMixin,
)


def _collision_group_paths(table):
    """Return group paths across the OpenUSD 25.11/newer Python API rename."""
    getter = getattr(table, "GetCollisionGroups", None)
    if getter is None:
        getter = getattr(table, "GetGroups", None)
    if getter is None:
        raise AttributeError("CollisionGroupTable exposes neither GetGroups nor GetCollisionGroups")
    return [str(path) for path in getter()]


class CollisionFilterIndexP17(CollisionFilterIndex):
    def __init__(self, stage):
        self.group_queries = {}
        super().__init__(stage)

    def rebuild(self):
        from pxr import UsdPhysics

        self._pair_cache = {}
        self.group_queries = {}
        try:
            self.group_table = UsdPhysics.CollisionGroup.ComputeCollisionGroupTable(self.stage)
            group_paths = _collision_group_paths(self.group_table)
        except Exception:
            self.group_table = None
            group_paths = []

        for group_path in group_paths:
            prim = self.stage.GetPrimAtPath(group_path)
            if not prim:
                continue
            try:
                group = UsdPhysics.CollisionGroup(prim)
                self.group_queries[group_path] = (
                    group.GetCollidersCollectionAPI().ComputeMembershipQuery())
            except Exception:
                continue

    def groups_for(self, path: str):
        from pxr import Sdf

        sdf_path = Sdf.Path(str(path))
        groups = set()
        for group_path, query in self.group_queries.items():
            try:
                if bool(query.IsPathIncluded(sdf_path)):
                    groups.add(group_path)
            except Exception:
                continue
        return groups


class VulkanSceneBackendP17Filtered(PointInstancerSceneMixin, VulkanSceneBackendP17):
    """P17+ scene normalization with PointInstancer and direct group filtering."""

    def _point_sample_time(self):
        # P18+ must drain in-flight sensor frames before any AS mutation. A
        # timeline-only sample change currently becomes visible after P18's
        # mutation preflight, so keep the shared production lineage on authored
        # Default-time values until that preflight owns sample-time invalidation.
        # USD attribute/xform notices still update PointInstancer occurrences.
        from pxr import Usd

        return Usd.TimeCode.Default(), ("default",)

    def _accepted(self, item, ignore_prefixes, source_path):
        if not item.get("hit"):
            return True

        # PointInstancer hit identity is synthetic, but collision/filter
        # authority may be authored either on the real instancer or its
        # prototype collider. Preserve ordinary P17 semantics while checking
        # every real USD path attached to an expanded point occurrence.
        paths = []
        for value in (
            item.get("prim_path"),
            item.get("collider_path"),
            item.get("source_collider_path"),
        ):
            path = str(value or "")
            if path and path not in paths:
                paths.append(path)

        for prefix in ignore_prefixes:
            p = str(prefix).rstrip("/")
            if p and any(path == p or path.startswith(p + "/") for path in paths):
                return False

        filter_paths = []
        for value in (item.get("collider_path"), item.get("source_collider_path")):
            path = str(value or "")
            if path and path not in filter_paths:
                filter_paths.append(path)
        if not filter_paths:
            filter_paths = [str(item.get("prim_path") or "")]
        return all(
            self._filters.collision_allowed(source_path, path)
            for path in filter_paths
        )

    def __init__(self, stage, *args, **kwargs):
        super().__init__(stage, *args, **kwargs)
        # Initial scene sync does not depend on collision-group query results;
        # replace the index immediately afterward and use this instance for all
        # production filter decisions and subsequent filter rebuilds.
        self._filters = CollisionFilterIndexP17(stage)
