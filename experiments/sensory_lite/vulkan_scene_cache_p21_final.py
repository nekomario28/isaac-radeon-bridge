#!/usr/bin/env python3
"""Final P21 safety overlay for review-blocking lifetime invariants.

The base P21 module owns the retirement model. This final layer keeps its public
API while making path removal transactional with respect to retirement
backpressure. Native cancellation ownership is fixed by the final C++ ABI and
retains the original three-argument close-export signature.
"""
from __future__ import annotations

import ctypes

from experiments.sensory_lite.vulkan_scene_cache_p18 import FramePoolFull
from experiments.sensory_lite.vulkan_scene_cache_p21 import (
    VulkanSceneBackendP21 as _VulkanSceneBackendP21Base,
)


class VulkanSceneBackendP21(_VulkanSceneBackendP21Base):
    """Canonical P21 backend after review-safety hardening."""

    def _bind_p21(self):
        super()._bind_p21()
        self._lib.irv21_remove_path_checked.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
        self._lib.irv21_remove_path_checked.restype = ctypes.c_int

    def submit_pointcloud_frame(self, *args, **kwargs):
        if getattr(self, "_p21_initialized", False):
            # A completed/cancelled external descriptor is still a live source
            # loan until collect_retired() observes the retirement and releases
            # its Python P19/P18 frame. Native producer reacquire may finish
            # earlier, but canonical producer admission must not reuse that slot
            # merely because an internal capacity check observed the timeline.
            awaiting_explicit_collect = any(
                getattr(lease, "_descriptor_closed", False)
                and not getattr(lease, "_retired", False)
                for lease in self._leases.values()
            )
            if awaiting_explicit_collect:
                raise FramePoolFull(
                    "P21 completed external lease awaits explicit collect_retired")
        return super().submit_pointcloud_frame(*args, **kwargs)

    def _remove_path(self, path):
        if not getattr(self, "_p21_initialized", False):
            return super()._remove_path(path)

        # Do not mutate Python bookkeeping before native retirement capacity is
        # known to be available. The checked native transaction preflights the
        # final geometry retirement and reserves host storage before removing the
        # instance; on failure this method leaves all Python maps/refcounts intact.
        record = self._records.get(path)
        if record is None:
            return False
        gid = record.geometry_id
        refs = self._geometry_refs.get(gid)
        if refs is None or refs <= 0:
            raise RuntimeError("P21 geometry reference bookkeeping is invalid")
        final_ref = refs == 1

        self._check21(self._lib.irv21_remove_path_checked(
            self._handle, record.object_id, gid, int(final_ref)),
            "irv21_remove_path_checked failed")

        # Native transaction succeeded; now commit the mirror bookkeeping.
        self._records.pop(path, None)
        self._id_to_path.pop(record.object_id, None)
        self._object_tokens.pop(record.object_id, None)
        if final_ref:
            token = self._geometry_id_to_token.pop(gid, None)
            if token is not None:
                self._geometry_token_to_id.pop(token, None)
            self._geometry_refs.pop(gid, None)
            self._geometry_dirty.discard(gid)
        else:
            self._geometry_refs[gid] = refs - 1
        return True
