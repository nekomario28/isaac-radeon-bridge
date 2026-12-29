# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""LeRobot dataset I/O (fast `.npz` + official LeRobot v3 Parquet/MP4) & tabletop task constants."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

# Workspace geometry: table sits cleanly in front of the Franka base (zero base-collider overlap)
TABLE_TOP_Z = 0.40
ROBOT_BASE_Z = 0.36
CUBE_SIZE = 0.05
CUBE_REST_Z = TABLE_TOP_Z + 0.5 * CUBE_SIZE
LIFT_SUCCESS_DELTA_Z = 0.09  # Cube lifted >= 9 cm above resting tabletop height
EPISODE_STEPS = 80
DEFAULT_IMG_SIZE = 128
DEFAULT_TASK_TEXT = "Pick up the red cube from the tabletop and lift it."

# Randomized cube spawn bounds in env-local XY (meters)
CUBE_X_RANGE = (0.38, 0.54)
CUBE_Y_RANGE = (-0.15, 0.15)


def _compute_dataset_stats(episodes: list[dict[str, np.ndarray]]) -> dict[str, Any]:
    all_states = np.concatenate([ep["observation.state"] for ep in episodes], axis=0)
    all_actions = np.concatenate([ep["action"] for ep in episodes], axis=0)
    return {
        "observation.state": {
            "mean": all_states.mean(axis=0).tolist(),
            "std": np.maximum(all_states.std(axis=0), 1e-3).tolist(),
            "min": all_states.min(axis=0).tolist(),
            "max": all_states.max(axis=0).tolist(),
        },
        "action": {
            "mean": all_actions.mean(axis=0).tolist(),
            "std": np.maximum(all_actions.std(axis=0), 1e-3).tolist(),
            "min": all_actions.min(axis=0).tolist(),
            "max": all_actions.max(axis=0).tolist(),
        },
    }


def _save_official_lerobot_dataset(
    out_dir: Path,
    episodes: list[dict[str, np.ndarray]],
    *,
    fps: int,
    task_text: str,
    repo_id: str,
    extra_meta: dict[str, Any] | None,
) -> dict[str, Any]:
    """Write an official LeRobot Parquet + MP4 dataset via `LeRobotDataset.create` (with `pyarrow` fallback)."""
    has_wrist = bool(episodes and "observation.images.wrist" in episodes[0])
    img_shape = (
        tuple(int(x) for x in episodes[0]["observation.images.top"].shape[1:])
        if episodes
        else (DEFAULT_IMG_SIZE, DEFAULT_IMG_SIZE, 3)
    )
    state_dim = int(episodes[0]["observation.state"].shape[-1])
    action_dim = int(episodes[0]["action"].shape[-1])

    if out_dir.exists():
        shutil.rmtree(out_dir)

    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError:
        LeRobotDataset = None

    if LeRobotDataset is not None:
        features: dict[str, dict[str, Any]] = {
            "observation.images.top": {"dtype": "video", "shape": img_shape, "names": ["height", "width", "channels"]},
            "observation.state": {
                "dtype": "float32",
                "shape": (state_dim,),
                "names": [f"joint_{i}" for i in range(state_dim)],
            },
            "action": {
                "dtype": "float32",
                "shape": (action_dim,),
                "names": [f"action_{i}" for i in range(action_dim)],
            },
        }
        if has_wrist:
            w_shape = tuple(int(x) for x in episodes[0]["observation.images.wrist"].shape[1:])
            features["observation.images.wrist"] = {
                "dtype": "video",
                "shape": w_shape,
                "names": ["height", "width", "channels"],
            }

        ds = LeRobotDataset.create(
            repo_id=repo_id,
            fps=int(fps),
            features=features,
            root=out_dir,
            robot_type="franka_panda",
            use_videos=True,
        )
        for ep in episodes:
            t_len = int(ep["action"].shape[0])
            top_arr = ep["observation.images.top"].astype(np.uint8)
            wrist_arr = ep["observation.images.wrist"].astype(np.uint8) if has_wrist else None
            st_arr = ep["observation.state"].astype(np.float32)
            ac_arr = ep["action"].astype(np.float32)
            for t in range(t_len):
                frame: dict[str, Any] = {
                    "observation.images.top": top_arr[t],
                    "observation.state": st_arr[t],
                    "action": ac_arr[t],
                    "task": task_text,
                }
                if wrist_arr is not None:
                    frame["observation.images.wrist"] = wrist_arr[t]
                ds.add_frame(frame)
            ds.save_episode()
        ds.finalize()
        info = json.loads((out_dir / "meta" / "info.json").read_text(encoding="utf-8"))
        sidecar = {"repo_id": repo_id, "task": task_text, "has_wrist_cam": has_wrist}
        if extra_meta:
            sidecar.update(extra_meta)
        (out_dir / "meta" / "isaac_radeon_meta.json").write_text(
            json.dumps(sidecar, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return info

    # Minimal pyarrow Parquet fallback when `lerobot` is not installed
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "LeRobot Parquet export requires `lerobot` or `pyarrow`. "
            "Run: ./scripts/run-isaaclab-radeon.sh --bootstrap-lerobot"
        ) from exc

    meta_dir = out_dir / "meta"
    chunk_dir = out_dir / "data" / "chunk-000"
    meta_dir.mkdir(parents=True, exist_ok=True)
    chunk_dir.mkdir(parents=True, exist_ok=True)
    stats = _compute_dataset_stats(episodes)

    rows_ep: list[dict[str, Any]] = []
    global_idx = 0
    for ep_idx, ep in enumerate(episodes):
        t_len = int(ep["action"].shape[0])
        cols: dict[str, Any] = {
            "observation.state": [row.tolist() for row in ep["observation.state"].astype(np.float32)],
            "action": [row.tolist() for row in ep["action"].astype(np.float32)],
            "episode_index": [ep_idx] * t_len,
            "frame_index": list(range(t_len)),
            "timestamp": [float(t) / float(fps) for t in range(t_len)],
            "index": list(range(global_idx, global_idx + t_len)),
            "task_index": [0] * t_len,
            "observation.images.top": [frame.tobytes() for frame in ep["observation.images.top"].astype(np.uint8)],
        }
        if has_wrist:
            cols["observation.images.wrist"] = [
                frame.tobytes() for frame in ep["observation.images.wrist"].astype(np.uint8)
            ]
        pq.write_table(pa.table(cols), chunk_dir / f"episode_{ep_idx:06d}.parquet")
        global_idx += t_len
        rows_ep.append({"episode_index": ep_idx, "tasks": [task_text], "length": t_len})

    features_meta: dict[str, Any] = {
        "observation.images.top": {"dtype": "uint8_bytes", "shape": list(img_shape), "names": ["height", "width", "channels"]},
        "observation.state": {"dtype": "float32", "shape": [state_dim]},
        "action": {"dtype": "float32", "shape": [action_dim]},
    }
    if has_wrist:
        features_meta["observation.images.wrist"] = {
            "dtype": "uint8_bytes",
            "shape": list(episodes[0]["observation.images.wrist"].shape[1:]),
            "names": ["height", "width", "channels"],
        }
    info = {
        "codebase_version": "v2.1-parquet-fallback",
        "robot_type": "franka_panda",
        "fps": int(fps),
        "total_episodes": len(episodes),
        "total_frames": global_idx,
        "features": features_meta,
        "tasks": [{"task_index": 0, "task": task_text}],
        "backend": "isaac-radeon-bridge",
    }
    if extra_meta:
        info.update(extra_meta)
    (meta_dir / "info.json").write_text(json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (meta_dir / "stats.json").write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (meta_dir / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": task_text}) + "\n", encoding="utf-8")
    (meta_dir / "episodes.jsonl").write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in rows_ep) + "\n", encoding="utf-8"
    )
    return info


def save_lerobot_dataset(
    out_dir: Path,
    episodes: list[dict[str, np.ndarray]],
    *,
    fps: int = 30,
    task_text: str = DEFAULT_TASK_TEXT,
    extra_meta: dict[str, Any] | None = None,
    dataset_format: str = "npz",
    repo_id: str = "local/isaac-radeon-franka-lift",
) -> dict[str, Any]:
    """Export demonstrations in fast `.npz` layout or official LeRobot Parquet+MP4 layout."""
    if dataset_format == "lerobot":
        return _save_official_lerobot_dataset(
            out_dir,
            episodes,
            fps=fps,
            task_text=task_text,
            repo_id=repo_id,
            extra_meta=extra_meta,
        )

    meta_dir = out_dir / "meta"
    data_dir = out_dir / "data"
    meta_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    has_wrist = bool(episodes and "observation.images.wrist" in episodes[0])
    stats = _compute_dataset_stats(episodes)

    total_frames = 0
    ep_rows: list[dict[str, Any]] = []
    for idx, ep in enumerate(episodes):
        n_steps = int(ep["action"].shape[0])
        total_frames += n_steps
        ep_path = data_dir / f"episode_{idx:06d}.npz"
        payload: dict[str, Any] = {
            "rgb": ep["observation.images.top"].astype(np.uint8),
            "state": ep["observation.state"].astype(np.float32),
            "action": ep["action"].astype(np.float32),
            "cube_init_xy": ep["cube_init_xy"].astype(np.float32),
            "final_cube_z": np.asarray(ep["final_cube_z"], dtype=np.float32),
        }
        if has_wrist:
            payload["wrist"] = ep["observation.images.wrist"].astype(np.uint8)
        np.savez(ep_path, **payload)
        ep_rows.append(
            {
                "episode_index": idx,
                "tasks": [task_text],
                "length": n_steps,
                "cube_init_xy": [round(float(x), 4) for x in ep["cube_init_xy"]],
                "final_cube_z": round(float(ep["final_cube_z"]), 4),
            }
        )

    img_shape = (
        list(episodes[0]["observation.images.top"].shape[1:])
        if episodes
        else [DEFAULT_IMG_SIZE, DEFAULT_IMG_SIZE, 3]
    )
    features: dict[str, Any] = {
        "observation.images.top": {"dtype": "uint8", "shape": img_shape, "names": ["height", "width", "channel"]},
        "observation.state": {"dtype": "float32", "shape": [len(stats["observation.state"]["mean"])]},
        "action": {"dtype": "float32", "shape": [len(stats["action"]["mean"])]},
    }
    if has_wrist:
        features["observation.images.wrist"] = {
            "dtype": "uint8",
            "shape": list(episodes[0]["observation.images.wrist"].shape[1:]),
            "names": ["height", "width", "channel"],
        }
    info = {
        "codebase_version": "v2.1-compatible",
        "robot_type": "franka_panda",
        "fps": int(fps),
        "total_episodes": len(episodes),
        "total_frames": total_frames,
        "features": features,
        "tasks": [{"task_index": 0, "task": task_text}],
        "backend": "isaac-radeon-bridge (Kitless Isaac Lab + Newton CUDA Graph + Vulkan Ray-Query Path Tracer)",
    }
    if extra_meta:
        info.update(extra_meta)

    (meta_dir / "info.json").write_text(json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (meta_dir / "stats.json").write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (meta_dir / "tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": task_text}) + "\n", encoding="utf-8"
    )
    (meta_dir / "episodes.jsonl").write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in ep_rows) + "\n", encoding="utf-8"
    )
    return info


def load_lerobot_dataset(dataset_dir: Path) -> tuple[list[dict[str, np.ndarray]], dict[str, Any], dict[str, Any]]:
    info = json.loads((dataset_dir / "meta" / "info.json").read_text(encoding="utf-8"))
    stats = json.loads((dataset_dir / "meta" / "stats.json").read_text(encoding="utf-8"))

    npz_files = sorted((dataset_dir / "data").glob("episode_*.npz"))
    if npz_files:
        episodes: list[dict[str, np.ndarray]] = []
        for ep_path in npz_files:
            with np.load(ep_path) as d:
                ep: dict[str, np.ndarray] = {
                    "observation.images.top": d["rgb"].copy(),
                    "observation.state": d["state"].copy(),
                    "action": d["action"].copy(),
                }
                if "wrist" in d:
                    ep["observation.images.wrist"] = d["wrist"].copy()
                episodes.append(ep)
        return episodes, info, stats

    parquet_files = sorted((dataset_dir / "data").rglob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No episode_*.npz or *.parquet files found in {dataset_dir / 'data'}")

    if info.get("codebase_version") == "v2.1-parquet-fallback":
        import pyarrow.parquet as pq

        top_shape = tuple(int(x) for x in info["features"]["observation.images.top"]["shape"])
        has_wrist = "observation.images.wrist" in info["features"]
        wrist_shape = tuple(int(x) for x in info["features"]["observation.images.wrist"]["shape"]) if has_wrist else None
        episodes = []
        for pq_path in parquet_files:
            tbl = pq.read_table(pq_path)
            ep = {
                "observation.images.top": np.stack(
                    [np.frombuffer(b, dtype=np.uint8).reshape(top_shape) for b in tbl["observation.images.top"].to_pylist()],
                    axis=0,
                ),
                "observation.state": np.asarray(tbl["observation.state"].to_pylist(), dtype=np.float32),
                "action": np.asarray(tbl["action"].to_pylist(), dtype=np.float32),
            }
            if has_wrist and wrist_shape is not None:
                ep["observation.images.wrist"] = np.stack(
                    [
                        np.frombuffer(b, dtype=np.uint8).reshape(wrist_shape)
                        for b in tbl["observation.images.wrist"].to_pylist()
                    ],
                    axis=0,
                )
            episodes.append(ep)
        return episodes, info, stats

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    sidecar_path = dataset_dir / "meta" / "isaac_radeon_meta.json"
    repo_id = "local/isaac-radeon-franka-lift"
    if sidecar_path.is_file():
        repo_id = json.loads(sidecar_path.read_text(encoding="utf-8")).get("repo_id", repo_id)
    ds = LeRobotDataset(repo_id, root=dataset_dir, video_backend="pyav")
    has_wrist = "observation.images.wrist" in ds.meta.features
    ep_buckets: dict[int, dict[str, list[Any]]] = {}
    for i in range(len(ds)):
        item = ds[i]
        ep_idx = int(item["episode_index"].item())
        b = ep_buckets.setdefault(ep_idx, {"top": [], "wrist": [], "state": [], "action": []})
        b["top"].append(
            (item["observation.images.top"].permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        )
        if has_wrist:
            b["wrist"].append(
                (item["observation.images.wrist"].permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
            )
        b["state"].append(item["observation.state"].numpy().astype(np.float32))
        b["action"].append(item["action"].numpy().astype(np.float32))

    episodes = []
    for ep_idx in sorted(ep_buckets):
        b = ep_buckets[ep_idx]
        ep = {
            "observation.images.top": np.stack(b["top"], axis=0),
            "observation.state": np.stack(b["state"], axis=0),
            "action": np.stack(b["action"], axis=0),
        }
        if has_wrist:
            ep["observation.images.wrist"] = np.stack(b["wrist"], axis=0)
        episodes.append(ep)
    return episodes, info, stats
