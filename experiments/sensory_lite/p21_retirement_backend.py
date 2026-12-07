#!/usr/bin/env python3
"""Selector for the P21 timeline-retired Vulkan point-cloud backend."""
from __future__ import annotations

from experiments.sensory_lite.vulkan_ray_backend import _replace_active


def configure_retirement_stage_backend(stage, exclude_prefixes=(), library_path=None,
                                       spirv_path=None, summary_spirv_path=None,
                                       point_spirv_path=None, importer_spirv_path=None,
                                       observe=True, slot_count=3, max_rays=4096):
    from experiments.sensory_lite.vulkan_scene_cache_p21_final import VulkanSceneBackendP21

    backend = VulkanSceneBackendP21(
        stage, exclude_prefixes=exclude_prefixes, library_path=library_path,
        spirv_path=spirv_path, summary_spirv_path=summary_spirv_path,
        point_spirv_path=point_spirv_path, importer_spirv_path=importer_spirv_path,
        observe=observe, slot_count=slot_count, max_rays=max_rays)
    _replace_active(backend)
    return backend, {
        "mode": "timeline-retired-external-pointcloud",
        "stats": backend.stats(),
        "async_stats": backend.stats18(),
        "pointcloud_stats": backend.stats19(),
        "retirement_stats": backend.stats21(),
        "interop_caps": backend.interop_caps(),
        "last_sync": backend.last_sync,
    }
