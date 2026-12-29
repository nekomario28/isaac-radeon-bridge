# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Modular kitless Isaac Lab + LeRobot ACT / SmolVLA visuomotor pipeline on AMD Radeon."""

from .act_policy import PolicyConfig, SpatialSoftmax2d, VisuomotorACTPolicy, train_visuomotor_policy
from .dataset_io import (
    CUBE_REST_Z,
    CUBE_SIZE,
    CUBE_X_RANGE,
    CUBE_Y_RANGE,
    DEFAULT_IMG_SIZE,
    DEFAULT_TASK_TEXT,
    EPISODE_STEPS,
    LIFT_SUCCESS_DELTA_Z,
    ROBOT_BASE_Z,
    TABLE_TOP_Z,
    _compute_dataset_stats,
    _save_official_lerobot_dataset,
    load_lerobot_dataset,
    save_lerobot_dataset,
)
from .env_eval import (
    FrankaTabletopVlaEnv,
    _look_at_glsl_zup,
    _look_at_glsl_zup_batch,
    _look_at_quat_xyzw_world,
    collect_demonstrations,
    evaluate_closed_loop,
)
from .hf_export import export_hf_bundle, push_hf_bundle
from .smolvla_trainer import (
    precompute_smolvla_vision_cache,
    sdpa_attention_forward,
    smolvla_cached_vl_forward,
    train_smolvla_policy,
)
from .video_io import (
    _annotate_eval_frame,
    detect_vaapi_render_node,
    open_video_writer,
    probe_h264_vaapi,
)

__all__ = [
    "CUBE_REST_Z",
    "CUBE_SIZE",
    "CUBE_X_RANGE",
    "CUBE_Y_RANGE",
    "DEFAULT_IMG_SIZE",
    "DEFAULT_TASK_TEXT",
    "EPISODE_STEPS",
    "FrankaTabletopVlaEnv",
    "LIFT_SUCCESS_DELTA_Z",
    "PolicyConfig",
    "ROBOT_BASE_Z",
    "SpatialSoftmax2d",
    "TABLE_TOP_Z",
    "VisuomotorACTPolicy",
    "_annotate_eval_frame",
    "_compute_dataset_stats",
    "_look_at_glsl_zup",
    "_look_at_glsl_zup_batch",
    "_look_at_quat_xyzw_world",
    "_save_official_lerobot_dataset",
    "collect_demonstrations",
    "detect_vaapi_render_node",
    "evaluate_closed_loop",
    "export_hf_bundle",
    "load_lerobot_dataset",
    "open_video_writer",
    "precompute_smolvla_vision_cache",
    "probe_h264_vaapi",
    "push_hf_bundle",
    "save_lerobot_dataset",
    "sdpa_attention_forward",
    "smolvla_cached_vl_forward",
    "train_smolvla_policy",
    "train_visuomotor_policy",
]
