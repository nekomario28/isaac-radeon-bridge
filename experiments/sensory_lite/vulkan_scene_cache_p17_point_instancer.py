#!/usr/bin/env python3
"""PointInstancer occurrence overlay for the P17+ Vulkan scene lineage.

This module changes only scene normalization. Native BLAS/TLAS allocation,
P18+ frame pools, P21 lifetime retirement, and P22 transport remain owned by
their existing backends.
"""
from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass

from experiments.sensory_lite.vulkan_scene_cache_p17 import (
    PrimRecord,
    _collider_info,
    _excluded,
    _geometry_source,
    _is_supported_geometry,
    _matrix_3x4,
    _path_related,
    _prim_transform,
    _semantic_metadata,
    _stable_id,
)

_POINT_INSTANCE_PROPERTIES = {
    "positions",
    "orientations",
    "scales",
    "velocities",
    "angularVelocities",
    "protoIndices",
    "ids",
    "invisibleIds",
    "prototypes",
}


def _path_is_at_or_below(path, root) -> bool:
    value = str(path).rstrip("/")
    base = str(root).rstrip("/")
    return bool(base and (value == base or value.startswith(base + "/")))


def _point_instance_identity_keys(authored_ids, count):
    """Prefer stable authored PointInstancer ids; otherwise use array indices."""
    values = tuple(int(value) for value in (authored_ids or ()))
    if len(values) == int(count) and len(set(values)) == len(values):
        segments = tuple(
            f"id_m{abs(value)}" if value < 0 else f"id_{value}"
            for value in values
        )
        return segments, values
    return tuple(f"index_{index}" for index in range(int(count))), (None,) * int(count)


def _explicit_collision_disabled(prim) -> bool:
    """Return True only for an explicitly disabled CollisionAPI ancestor."""
    from pxr import UsdPhysics

    cursor = prim
    while cursor and not cursor.IsPseudoRoot():
        try:
            if cursor.HasAPI(UsdPhysics.CollisionAPI):
                value = UsdPhysics.CollisionAPI(cursor).GetCollisionEnabledAttr().Get()
                if value is not None and not bool(value):
                    return True
        except Exception:
            pass
        cursor = cursor.GetParent()
    return False


@dataclass
class SceneOccurrence:
    path: str
    prim: object
    source: object
    geometry_token: str
    transform: tuple
    collider_path: str
    is_instance_proxy: bool = False
    point_instancer_path: str | None = None
    point_instance_index: int | None = None
    point_instance_id: int | None = None
    source_collider_path: str | None = None

    @property
    def is_point_instance(self) -> bool:
        return self.point_instancer_path is not None


class PointInstancerSceneMixin:
    """Normalize PointInstancer copies into ordinary P17 identity-bearing instances."""

    def __init__(self, *args, **kwargs):
        self._point_instancer_paths = set()
        self._point_prototype_roots = set()
        self._point_sample_key = None
        super().__init__(*args, **kwargs)

    def _point_sample_time(self):
        """Use the live Kit timeline when available; otherwise use default time."""
        from pxr import Usd

        try:
            import omni.timeline

            seconds = float(
                omni.timeline.get_timeline_interface().get_current_time()
            )
            if math.isfinite(seconds):
                tps = float(self.stage.GetTimeCodesPerSecond() or 24.0)
                value = seconds * tps
                return Usd.TimeCode(value), ("timeCode", round(value, 9))
        except Exception:
            pass
        return Usd.TimeCode.Default(), ("default",)

    def _point_instancers(self):
        from pxr import Usd, UsdGeom

        point_instancers = []
        embedded_prototypes = []
        predicate = Usd.TraverseInstanceProxies()
        for prim in Usd.PrimRange.Stage(self.stage, predicate):
            if not prim.IsActive() or not prim.IsA(UsdGeom.PointInstancer):
                continue
            path = str(prim.GetPath())
            if _excluded(path, self.exclude_prefixes):
                continue
            instancer = UsdGeom.PointInstancer(prim)
            try:
                targets = tuple(instancer.GetPrototypesRel().GetTargets())
            except Exception:
                targets = ()
            if not targets:
                continue
            point_instancers.append((prim, instancer, targets))
            embedded_prototypes.extend(
                target
                for target in targets
                if _path_is_at_or_below(target, prim.GetPath())
            )
        return point_instancers, tuple(embedded_prototypes)

    def _prototype_geometry_records(self, prototype_prim, sample_time, xform_cache):
        from pxr import Usd, UsdGeom

        records = []
        try:
            traversal = Usd.PrimRange(
                prototype_prim,
                Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate),
            )
        except Exception:
            traversal = Usd.PrimRange(prototype_prim)

        for candidate in traversal:
            if not candidate.IsActive():
                continue
            if not _is_supported_geometry(candidate):
                continue
            if self.include_visual_geometry:
                imageable = UsdGeom.Imageable(candidate)
                if imageable and imageable.ComputeVisibility() == UsdGeom.Tokens.invisible:
                    continue
                if imageable and imageable.ComputePurpose() == UsdGeom.Tokens.guide:
                    continue
                source_collider_path = str(candidate.GetPath())
            else:
                source_collider_path, enabled = _collider_info(candidate)
                if not enabled:
                    continue
            source, token = _geometry_source(candidate)
            try:
                relative_transform, _reset_stack = xform_cache.ComputeRelativeTransform(
                    candidate, prototype_prim
                )
            except Exception:
                continue
            records.append(
                (
                    candidate,
                    source,
                    token,
                    relative_transform,
                    source_collider_path,
                )
            )
        return tuple(records)

    def _point_occurrences(self, point_instancers, sample_time):
        from pxr import UsdGeom

        xform_cache = UsdGeom.XformCache(sample_time)
        prototype_cache = {}

        for instancer_prim, instancer, targets in point_instancers:
            if not self.include_visual_geometry and _explicit_collision_disabled(instancer_prim):
                continue
            try:
                proto_indices = tuple(
                    int(value)
                    for value in (
                        instancer.GetProtoIndicesAttr().Get(sample_time) or ()
                    )
                )
                transforms = tuple(
                    instancer.ComputeInstanceTransformsAtTime(
                        sample_time,
                        sample_time,
                        UsdGeom.PointInstancer.IncludeProtoXform,
                        UsdGeom.PointInstancer.IgnoreMask,
                    )
                )
                mask = tuple(bool(value) for value in instancer.ComputeMaskAtTime(sample_time))
                authored_ids = tuple(
                    int(value)
                    for value in (instancer.GetIdsAttr().Get(sample_time) or ())
                )
                instancer_world = xform_cache.GetLocalToWorldTransform(instancer_prim)
            except Exception:
                continue

            if not proto_indices or len(transforms) != len(proto_indices):
                continue
            if mask and len(mask) != len(proto_indices):
                continue

            identity_segments, identity_values = _point_instance_identity_keys(
                authored_ids, len(proto_indices)
            )
            instancer_path = str(instancer_prim.GetPath())

            for instance_index, (prototype_index, instance_transform) in enumerate(
                zip(proto_indices, transforms)
            ):
                if mask and not mask[instance_index]:
                    continue
                if prototype_index < 0 or prototype_index >= len(targets):
                    continue

                cache_key = (instancer_path, int(prototype_index))
                if cache_key not in prototype_cache:
                    prototype_path = targets[prototype_index]
                    prototype_prim = self.stage.GetPrimAtPath(prototype_path)
                    records = ()
                    if prototype_prim and prototype_prim.IsValid():
                        records = self._prototype_geometry_records(
                            prototype_prim, sample_time, xform_cache
                        )
                    prototype_cache[cache_key] = (
                        str(prototype_path),
                        records,
                    )

                prototype_path, records = prototype_cache[cache_key]
                prototype_prefix = prototype_path.rstrip("/")
                for (
                    candidate,
                    source,
                    geometry_token,
                    relative_transform,
                    source_collider_path,
                ) in records:
                    source_path = str(candidate.GetPath())
                    relative_path = source_path[len(prototype_prefix):]
                    if not relative_path:
                        relative_path = "/__PrototypeRoot"
                    world_transform = (
                        relative_transform * instance_transform * instancer_world
                    )
                    synthetic_path = (
                        f"{instancer_path}/__IRBPointInstance_"
                        f"{identity_segments[instance_index]}{relative_path}"
                    )
                    yield SceneOccurrence(
                        path=synthetic_path,
                        prim=candidate,
                        source=source,
                        geometry_token=geometry_token,
                        transform=_matrix_3x4(world_transform),
                        collider_path=instancer_path,
                        is_instance_proxy=bool(candidate.IsInstanceProxy()),
                        point_instancer_path=instancer_path,
                        point_instance_index=instance_index,
                        point_instance_id=identity_values[instance_index],
                        source_collider_path=source_collider_path,
                    )

    def _collect_occurrences(self, sample_time):
        point_instancers, embedded_prototypes = self._point_instancers()
        ordinary = []
        for path, prim, collider_path in super()._occurrences():
            if any(
                _path_is_at_or_below(path, root)
                for root in embedded_prototypes
            ):
                continue
            source, token = _geometry_source(prim)
            ordinary.append(
                SceneOccurrence(
                    path=path,
                    prim=prim,
                    source=source,
                    geometry_token=token,
                    transform=_prim_transform(prim),
                    collider_path=collider_path,
                    is_instance_proxy=bool(prim.IsInstanceProxy()),
                    source_collider_path=collider_path,
                )
            )

        points = list(self._point_occurrences(point_instancers, sample_time))
        self._point_instancer_paths = {
            str(prim.GetPath()) for prim, _instancer, _targets in point_instancers
        }
        self._point_prototype_roots = {
            str(target)
            for _prim, _instancer, targets in point_instancers
            for target in targets
        }
        return ordinary + points

    def _apply_occurrence_metadata(self, occurrence, record):
        before = (
            record.semantic_id,
            record.semantic_label,
            dict(record.semantic_attributes),
        )
        sid, label, attrs = _semantic_metadata(occurrence.prim)

        if occurrence.is_point_instance:
            instancer_prim = self.stage.GetPrimAtPath(
                occurrence.point_instancer_path
            )
            if instancer_prim and instancer_prim.IsValid():
                parent_sid, parent_label, parent_attrs = _semantic_metadata(instancer_prim)
                merged = dict(parent_attrs)
                merged.update(attrs)
                attrs = merged
                if sid is None:
                    sid = parent_sid
                if label is None:
                    label = parent_label

        record.collider_path = occurrence.collider_path
        record.semantic_id = sid
        record.semantic_label = label
        record.semantic_attributes = attrs
        after = (
            record.semantic_id,
            record.semantic_label,
            dict(record.semantic_attributes),
        )
        return before != after

    def _set_occurrence_fields(self, occurrence, record):
        record.source_path = str(occurrence.source.GetPath())
        record.prim_path = occurrence.path
        record.collider_path = occurrence.collider_path
        record.is_instance_proxy = occurrence.is_instance_proxy
        record.is_point_instance = occurrence.is_point_instance
        record.point_instancer_path = occurrence.point_instancer_path
        record.point_instance_index = occurrence.point_instance_index
        record.point_instance_id = occurrence.point_instance_id
        record.source_collider_path = occurrence.source_collider_path

    def _upload_occurrence_instance(self, occurrence, record):
        transform = tuple(occurrence.transform)
        arr = (ctypes.c_float * 12)(*transform)
        self._check(
            self._lib.irv17_set_instance(
                self._handle,
                record.object_id,
                record.geometry_id,
                arr,
                0xff,
            ),
            "irv17_set_instance failed",
        )
        changed = transform != record.transform
        record.transform = transform
        return changed

    def _add_occurrence(self, occurrence):
        gid = self._geometry_id(occurrence.geometry_token)
        if self._geometry_refs[gid] == 0:
            self._upload_geometry(gid, occurrence.source)

        object_token = "object:" + occurrence.path
        object_id = _stable_id(object_token, self._object_tokens)
        self._object_tokens[object_id] = object_token
        record = PrimRecord(
            object_id=object_id,
            geometry_id=gid,
            geometry_token=occurrence.geometry_token,
            source_path=str(occurrence.source.GetPath()),
            prim_path=occurrence.path,
            collider_path=occurrence.collider_path,
            is_instance_proxy=occurrence.is_instance_proxy,
        )
        self._set_occurrence_fields(occurrence, record)
        self._apply_occurrence_metadata(occurrence, record)
        self._records[occurrence.path] = record
        self._id_to_path[object_id] = occurrence.path
        self._geometry_refs[gid] += 1
        self._upload_occurrence_instance(occurrence, record)

    def _source_prim_for_geometry(self, geometry_id):
        for record in self._records.values():
            if record.geometry_id != geometry_id:
                continue
            source = self.stage.GetPrimAtPath(record.source_path)
            if source and source.IsValid():
                return source
        return super()._source_prim_for_geometry(geometry_id)

    def _point_related(self, prim_path):
        value = str(prim_path).rstrip("/")
        if not value:
            return False
        return any(
            _path_related(value, path)
            for path in (*self._point_instancer_paths, *self._point_prototype_roots)
        )

    def _mark_transform_subtree(self, prim_path):
        prefix = str(prim_path).rstrip("/")
        for path, record in self._records.items():
            if getattr(record, "is_point_instance", False):
                if (
                    _path_related(prefix, getattr(record, "point_instancer_path", ""))
                    or _path_related(prefix, record.source_path)
                ):
                    self._structural_dirty = True
                continue
            if path == prefix or path.startswith(prefix + "/"):
                self._transform_dirty.add(path)

    def _on_objects_changed(self, notice, sender):
        for changed in (
            tuple(notice.GetResyncedPaths())
            + tuple(notice.GetChangedInfoOnlyPaths())
        ):
            prim_path = str(
                changed.GetPrimPath() if changed.IsPropertyPath() else changed
            )
            prop = str(changed.name) if changed.IsPropertyPath() else ""
            if self._point_related(prim_path) or prop in _POINT_INSTANCE_PROPERTIES:
                self._structural_dirty = True
        super()._on_objects_changed(notice, sender)

    def sync(self):
        sample_time, sample_key = self._point_sample_time()
        if (
            self._point_instancer_paths
            and self._point_sample_key is not None
            and sample_key != self._point_sample_key
        ):
            self._structural_dirty = True
        if any(
            getattr(self._records.get(path), "is_point_instance", False)
            for path in self._transform_dirty
        ):
            self._structural_dirty = True

        before = self.stats()
        added = removed = geometry_updates = transform_updates = metadata_updates = 0

        if self._structural_dirty:
            current = {
                occurrence.path: occurrence
                for occurrence in self._collect_occurrences(sample_time)
            }
            known = set(self._records)

            for path in sorted(known - set(current)):
                removed += int(self._remove_path(path))

            for path in sorted(known & set(current)):
                occurrence = current[path]
                record = self._records[path]
                if record.geometry_token != occurrence.geometry_token:
                    removed += int(self._remove_path(path))
                    self._add_occurrence(occurrence)
                    added += 1
                    continue

                self._set_occurrence_fields(occurrence, record)
                if occurrence.transform != record.transform:
                    transform_updates += int(
                        self._upload_occurrence_instance(occurrence, record)
                    )
                metadata_updates += int(
                    self._apply_occurrence_metadata(occurrence, record)
                )

            for path in sorted(set(current) - set(self._records)):
                self._add_occurrence(current[path])
                added += 1

            self._structural_dirty = False
            self._point_sample_key = sample_key

        for gid in sorted(self._geometry_dirty):
            source = self._source_prim_for_geometry(gid)
            if source is not None and gid in self._geometry_refs:
                self._upload_geometry(gid, source)
                geometry_updates += 1

        for path in sorted(self._transform_dirty):
            record = self._records.get(path)
            if record is None or getattr(record, "is_point_instance", False):
                continue
            prim = self.stage.GetPrimAtPath(path)
            if prim and prim.IsActive():
                transform_updates += int(self._upload_instance(prim, record))

        for path in sorted(self._metadata_dirty):
            record = self._records.get(path)
            if record is None or getattr(record, "is_point_instance", False):
                continue
            prim = self.stage.GetPrimAtPath(path)
            if prim and prim.IsActive():
                self._record_metadata(prim, record)
                metadata_updates += 1

        self._geometry_dirty.clear()
        self._transform_dirty.clear()
        self._metadata_dirty.clear()
        if self._filter_dirty:
            self._filters.rebuild()
            self._filter_dirty = False

        mode = ctypes.c_uint32(0)
        dirty_native = added or removed or geometry_updates or transform_updates
        if dirty_native or not self._records or before["instance_count"] == 0:
            self._check(
                self._lib.irv17_commit(self._handle, ctypes.byref(mode)),
                "irv17_commit failed",
            )

        after = self.stats()
        self._sync_epoch += 1
        self._last_sync = {
            "epoch": self._sync_epoch,
            "added": added,
            "removed": removed,
            "geometry_updates": geometry_updates,
            "transform_updates": transform_updates,
            "metadata_updates": metadata_updates,
            "commit_mode": {
                0: "NOOP",
                1: "BUILD",
                2: "UPDATE",
            }.get(int(mode.value), "UNKNOWN"),
            "blas_build_delta": after["blas_builds"] - before["blas_builds"],
            "blas_refit_delta": after["blas_refits"] - before["blas_refits"],
            "tlas_build_delta": after["tlas_builds"] - before["tlas_builds"],
            "tlas_update_delta": after["tlas_updates"] - before["tlas_updates"],
            "unique_geometry_count": after["unique_geometry_count"],
            "instance_count": after["instance_count"],
            "point_instance_count": after["point_instance_count"],
            "allocated_bytes": after["allocated_bytes"],
        }
        return dict(self._last_sync)

    def stats(self):
        out = dict(super().stats())
        out["point_instance_count"] = sum(
            int(getattr(record, "is_point_instance", False))
            for record in self._records.values()
        )
        out["point_instancer_count"] = len(
            {
                getattr(record, "point_instancer_path", None)
                for record in self._records.values()
                if getattr(record, "is_point_instance", False)
            }
        )
        return out

    def identity_for_id(self, object_id):
        out = dict(super().identity_for_id(object_id))
        path = self._id_to_path.get(int(object_id))
        record = self._records.get(path) if path else None
        if record is None:
            return out
        out["source_path"] = record.source_path
        out["is_point_instance"] = bool(
            getattr(record, "is_point_instance", False)
        )
        if out["is_point_instance"]:
            out.update(
                point_instancer_path=getattr(
                    record, "point_instancer_path", None
                ),
                point_instance_index=getattr(
                    record, "point_instance_index", None
                ),
                point_instance_id=getattr(record, "point_instance_id", None),
                source_collider_path=getattr(
                    record, "source_collider_path", None
                ),
            )
        return out
