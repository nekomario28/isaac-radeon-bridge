#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Kitless Isaac Lab v3.1.0 + LeRobot Visuomotor Policy (ACT & SmolVLA) E2E CLI on AMD Radeon Linux.

Runs a 100% real, closed-loop vision-to-action robotics pipeline on AMD Radeon GPUs
(zero NVIDIA GPU, zero Kit, zero privileged object pose given to the learned policy).
Core modules live under `compat/python/vla_demo/`:

  - `dataset_io.py`: fast `.npz` + official LeRobot v3 Parquet/MP4 dataset I/O
  - `act_policy.py`: ROCm-native SpatialSoftmax + ACT Transformer policy & trainer
  - `smolvla_trainer.py`: SmolVLA 450M fine-tuning with frozen-VLM feature cache, no-grad VL KV & AOTriton SDPA
  - `env_eval.py`: kitless Isaac Lab Franka tabletop env, demo collection & closed-loop evaluation
  - `video_io.py`: AMD Radeon VA-API VCN H.264 hardware encoder (with safe `libx264` fallback) & overlay
  - `hf_export.py`: Hugging Face Hub model card / bundle exporter & uploader

Usage:
    ./scripts/run-isaaclab-radeon.sh demo-vla all --save-video /tmp/isaaclab-lerobot-vla.mp4
    ./scripts/run-isaaclab-radeon.sh demo-vla all --policy smolvla --wrist-cam --save-video /tmp/smolvla.mp4
    ./scripts/run-isaaclab-radeon.sh demo-vla eval --ckpt /path/to/model.pt --eval-batches 2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, REPO_ROOT / "compat", REPO_ROOT / "compat" / "python"):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

from vla_demo import (  # noqa: E402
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
    FrankaTabletopVlaEnv,
    PolicyConfig,
    SpatialSoftmax2d,
    VisuomotorACTPolicy,
    _annotate_eval_frame,
    _compute_dataset_stats,
    _look_at_glsl_zup,
    _look_at_glsl_zup_batch,
    _look_at_quat_xyzw_world,
    _save_official_lerobot_dataset,
    collect_demonstrations,
    detect_vaapi_render_node,
    evaluate_closed_loop,
    export_hf_bundle,
    load_lerobot_dataset,
    open_video_writer,
    precompute_smolvla_vision_cache,
    probe_h264_vaapi,
    push_hf_bundle,
    save_lerobot_dataset,
    sdpa_attention_forward,
    smolvla_cached_vl_forward,
    train_smolvla_policy,
    train_visuomotor_policy,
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
    "_build_arg_parser",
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
    "main",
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


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="demo-isaaclab-lerobot-vla",
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument(
        "stage",
        nargs="?",
        choices=("all", "collect", "train", "eval", "export-hf"),
        default=None,
        help="Optional stage subcommand (equivalent to --all / --collect / --train / --eval)",
    )
    ap.add_argument("--collect", action="store_true", help="Collect LeRobot dataset via kitless Isaac Lab expert")
    ap.add_argument("--train", action="store_true", help="Train ROCm PyTorch visuomotor policy")
    ap.add_argument("--eval", action="store_true", help="Run held-out closed-loop RGB-only evaluation")
    ap.add_argument("--all", action="store_true", help="Run collect, train, and eval end-to-end")
    ap.add_argument(
        "--policy",
        choices=("act", "smolvla"),
        default="act",
        help="Policy backend: fast builtin ROCm ACT (`act`) or official LeRobot SmolVLA (`smolvla`)",
    )
    ap.add_argument(
        "--policy-path",
        type=str,
        default="lerobot/smolvla_base",
        help="Base HF repo or local directory when fine-tuning `--policy smolvla`",
    )
    ap.add_argument(
        "--no-vision-cache",
        action="store_true",
        help="Disable SmolVLA frozen-VLM vision feature caching + no-grad VL KV fast path",
    )
    ap.add_argument(
        "--format",
        choices=("auto", "npz", "lerobot"),
        default="auto",
        help="Dataset format: `auto` picks `lerobot` (Parquet+MP4) for `--policy smolvla` and `npz` for `act`",
    )
    ap.add_argument("--wrist-cam", action="store_true", help="Enable eye-in-hand wrist RGB camera (`observation.images.wrist`)")
    ap.add_argument("--task-text", type=str, default=DEFAULT_TASK_TEXT, help="Natural language task prompt for dataset & SmolVLA")
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/isaac-radeon-lerobot-vla"), help="Working output directory")
    ap.add_argument("--ckpt", type=Path, default=None, help="Explicit checkpoint path (file for `act`, directory for `smolvla`)")
    ap.add_argument("--num-envs", type=int, default=8, help="Parallel vectorized Isaac Lab environments")
    ap.add_argument("--episodes", type=int, default=None, help="Target verified expert episodes (default: 128)")
    ap.add_argument("--epochs", type=int, default=160, help="ROCm PyTorch training epochs (`--policy act`)")
    ap.add_argument("--train-steps", type=int, default=2000, help="Gradient steps for `--policy smolvla` fine-tuning")
    ap.add_argument("--batch-size", type=int, default=None, help="Training mini-batch size (default: 256 for act, 16 for smolvla)")
    ap.add_argument("--chunk-size", type=int, default=None, help="Predicted action chunk length (default: 16 for act, 20 for smolvla)")
    ap.add_argument("--exec-horizon", type=int, default=None, help="Steps executed per chunk (default: 8 for act, 20 for smolvla)")
    ap.add_argument(
        "--no-temporal-ensemble",
        action="store_true",
        help="Disable per-step ACT temporal ensembling and execute fixed --exec-horizon chunks",
    )
    ap.add_argument("--lr", type=float, default=None, help="Peak AdamW learning rate (default: 1.5e-3 for act, 2e-4 for smolvla)")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for training (collect uses seed+58, eval seed+957)")
    ap.add_argument("--device", type=str, default="cuda:0", help="PyTorch training device")
    ap.add_argument("--eval-batches", type=int, default=2, help="Number of held-out evaluation batches (x num-envs)")
    ap.add_argument("--img-size", type=int, default=DEFAULT_IMG_SIZE, help="Square RGB camera input resolution")
    ap.add_argument("--save-video", type=Path, default=None, help="Optional 720p30 MP4 output path for closed-loop eval")
    ap.add_argument("--save-still", type=Path, default=None, help="Optional PNG still output path for closed-loop eval")
    ap.add_argument("--export-hf-dir", type=Path, default=None, help="Export Hugging Face model bundle to this directory")
    ap.add_argument("--push-to-hub", type=str, default=None, help="Upload exported bundle to Hugging Face repo_id (e.g. user/repo)")
    ap.add_argument("--json-out", type=Path, default=None, help="Write structured run summary JSON to this path")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = _build_arg_parser()
    args = ap.parse_args(argv)

    run_collect = args.collect or args.stage == "collect"
    run_train = args.train or args.stage == "train"
    run_eval = args.eval or args.stage == "eval"
    run_export = args.export_hf_dir is not None or args.push_to_hub is not None or args.stage == "export-hf"
    run_all = args.all or args.stage == "all"
    if not (run_collect or run_train or run_eval or run_export or run_all):
        run_all = True

    is_smolvla = args.policy == "smolvla"
    dataset_format = ("lerobot" if is_smolvla else "npz") if args.format == "auto" else args.format
    episodes = args.episodes if args.episodes is not None else 128
    batch_size = args.batch_size if args.batch_size is not None else (16 if is_smolvla else 256)
    chunk_size = args.chunk_size if args.chunk_size is not None else (20 if is_smolvla else 16)
    exec_horizon = args.exec_horizon if args.exec_horizon is not None else (20 if is_smolvla else 8)
    lr = args.lr if args.lr is not None else (2e-4 if is_smolvla else 1.5e-3)

    dataset_dir = args.out_dir / "dataset_lerobot"
    default_ckpt = (args.out_dir / "smolvla_rocm") if is_smolvla else (args.out_dir / "policy_act_rocm.pt")
    ckpt_path = args.ckpt if args.ckpt is not None else default_ckpt
    summary: dict[str, Any] = {}

    if run_all or run_collect:
        summary["collect"] = collect_demonstrations(
            dataset_dir,
            num_envs=args.num_envs,
            target_episodes=episodes,
            img_size=args.img_size,
            seed=args.seed + 58,
            use_wrist_cam=args.wrist_cam,
            dataset_format=dataset_format,
            task_text=args.task_text,
        )
    if run_all or run_train:
        if is_smolvla:
            summary["train"] = train_smolvla_policy(
                dataset_dir,
                ckpt_path,
                pretrained_path=args.policy_path,
                train_steps=args.train_steps,
                batch_size=batch_size,
                chunk_size=chunk_size,
                exec_horizon=exec_horizon,
                lr=lr,
                seed=args.seed,
                device=args.device,
                task_text=args.task_text,
                use_vision_cache=not args.no_vision_cache,
            )
        else:
            summary["train"] = train_visuomotor_policy(
                dataset_dir,
                ckpt_path,
                epochs=args.epochs,
                batch_size=batch_size,
                chunk_size=chunk_size,
                lr=lr,
                seed=args.seed,
                device=args.device,
            )
    if run_all or run_eval:
        summary["eval"] = evaluate_closed_loop(
            ckpt_path,
            num_envs=args.num_envs,
            eval_batches=args.eval_batches,
            exec_horizon=exec_horizon,
            temporal_ensemble=not args.no_temporal_ensemble,
            seed=args.seed + 957,
            save_video=args.save_video,
            save_still=args.save_still,
            task_text=args.task_text,
        )
    if run_export:
        export_dir = args.export_hf_dir if args.export_hf_dir is not None else (args.out_dir / "hf_bundle")
        summary["export_hf"] = export_hf_bundle(
            ckpt_path,
            export_dir,
            collect_metrics=summary.get("collect"),
            eval_metrics=summary.get("eval"),
            repo_id=args.push_to_hub,
            still_path=args.save_still,
            video_path=args.save_video,
        )
        if args.push_to_hub:
            summary["hf_url"] = push_hf_bundle(export_dir, args.push_to_hub)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"ISAACLAB_LEROBOT_VLA_SUMMARY={json.dumps(summary, sort_keys=True)}", flush=True)
    if "eval" in summary and summary["eval"]["success_rate"] < 0.5:
        print(f"WARN: closed-loop success rate below 50%: {summary['eval']['success_rate']}", file=sys.stderr)
        return 1
    print("ISAACLAB_LEROBOT_VLA_VERIFY=PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
