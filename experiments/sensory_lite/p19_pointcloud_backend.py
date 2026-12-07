#!/usr/bin/env python3
"""Selector for the P19 compact GPU point-cloud backend."""
from __future__ import annotations

from experiments.sensory_lite.vulkan_ray_backend import _replace_active


def configure_pointcloud_stage_backend(stage, exclude_prefixes=(), library_path=None,
                                       spirv_path=None, summary_spirv_path=None,
                                       point_spirv_path=None, observe=True,
                                       slot_count=3, max_rays=4096):
    """Configure P19 on top of the P18/P17 persistent Vulkan scene backend."""
    from experiments.sensory_lite.vulkan_scene_cache_p19 import VulkanSceneBackendP19

    backend = VulkanSceneBackendP19(
        stage, exclude_prefixes=exclude_prefixes, library_path=library_path,
        spirv_path=spirv_path, summary_spirv_path=summary_spirv_path,
        point_spirv_path=point_spirv_path, observe=observe,
        slot_count=slot_count, max_rays=max_rays)
    _replace_active(backend)
    return backend, {
        "mode": "async-gpu-compact-pointcloud",
        "stats": backend.stats(),
        "async_stats": backend.stats18(),
        "pointcloud_stats": backend.stats19(),
        "last_sync": backend.last_sync,
    }
