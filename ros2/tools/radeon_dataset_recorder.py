#!/usr/bin/env python3
"""Synchronized LeRobot-compatible episode recorder for isaac-radeon-bridge ROS 2 streams.

Records time-aligned robot state, odometry, IMU, and action/command vectors into a clean
LeRobot-friendly dataset layout:
  <out_dir>/
    meta/info.json
    meta/episodes.jsonl
    data/episode_000000.npz
    frames/episode_000000/rgb_000000.png   (when RGB frames are supplied)

Works both as a reusable Python library (`EpisodeDatasetWriter`) and as a standalone
ROS 2 CLI recorder (`--out-dir ... --max-steps 100`).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import struct
import sys
import zlib
from typing import Any

import numpy as np


def _write_png_rgb_or_gray(path: Path, width: int, height: int, data: bytes, channels: int) -> None:
    color_type = {1: 0, 3: 2, 4: 6}[channels]
    row_bytes = width * channels
    raw = bytearray((row_bytes + 1) * height)
    for y in range(height):
        dst = y * (row_bytes + 1)
        src = y * row_bytes
        raw[dst] = 0
        raw[dst + 1 : dst + 1 + row_bytes] = data[src : src + row_bytes]

    def chunk(kind: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + kind
            + payload
            + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
        )

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(bytes(raw), level=1))
        + chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


class EpisodeDatasetWriter:
    """Writes synchronized simulation episodes in LeRobot-compatible meta + NPZ + PNG layout."""

    def __init__(self, out_dir: str | Path, task_name: str = "isaac_radeon_teleop", fps: float = 20.0) -> None:
        self.out_dir = Path(out_dir)
        self.task_name = task_name
        self.fps = float(fps)
        self.meta_dir = self.out_dir / "meta"
        self.data_dir = self.out_dir / "data"
        self.frames_dir = self.out_dir / "frames"
        self.meta_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._episode_index = 0
        self._total_frames = 0
        self._timestamps: list[float] = []
        self._states: list[list[float]] = []
        self._actions: list[list[float]] = []
        self._imus: list[list[float]] = []
        self._frame_paths: list[str] = []

    def add_step(
        self,
        timestamp_s: float,
        observation_state: list[float],
        action: list[float],
        imu_accel_gyro: list[float] | None = None,
        image_hwc: tuple[int, int, int, bytes] | None = None,
    ) -> None:
        idx = len(self._timestamps)
        self._timestamps.append(float(timestamp_s))
        self._states.append([float(v) for v in observation_state])
        self._actions.append([float(v) for v in action])
        self._imus.append([float(v) for v in (imu_accel_gyro or [0.0] * 6)])
        if image_hwc is not None:
            h, w, c, raw = image_hwc
            rel = Path("frames") / f"episode_{self._episode_index:06d}" / f"rgb_{idx:06d}.png"
            _write_png_rgb_or_gray(self.out_dir / rel, w, h, raw, c)
            self._frame_paths.append(str(rel))

    def finish_episode(self) -> dict[str, Any]:
        length = len(self._timestamps)
        if length == 0:
            raise ValueError("Cannot finish an empty episode")
        ep_idx = self._episode_index
        ep_file = self.data_dir / f"episode_{ep_idx:06d}.npz"
        np.savez_compressed(
            ep_file,
            timestamp=np.asarray(self._timestamps, dtype=np.float64),
            observation_state=np.asarray(self._states, dtype=np.float32),
            action=np.asarray(self._actions, dtype=np.float32),
            observation_imu=np.asarray(self._imus, dtype=np.float32),
        )
        ep_meta = {
            "episode_index": ep_idx,
            "tasks": [self.task_name],
            "length": length,
            "data_file": str(ep_file.relative_to(self.out_dir)),
            "rgb_frame_count": len(self._frame_paths),
        }
        with (self.meta_dir / "episodes.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(ep_meta, sort_keys=True) + "\n")

        self._episode_index += 1
        self._total_frames += length
        info = {
            "codebase_version": "lerobot-compatible-v2-npz",
            "robot_type": "isaac_radeon_bridge",
            "fps": self.fps,
            "total_episodes": self._episode_index,
            "total_frames": self._total_frames,
            "features": {
                "observation.state": {"dtype": "float32", "shape": [len(self._states[0])]},
                "action": {"dtype": "float32", "shape": [len(self._actions[0])]},
                "observation.imu": {"dtype": "float32", "shape": [6]},
            },
        }
        (self.meta_dir / "info.json").write_text(
            json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

        self._timestamps.clear()
        self._states.clear()
        self._actions.clear()
        self._imus.clear()
        self._frame_paths.clear()
        return ep_meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Record ROS 2 streams to LeRobot-compatible dataset")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--task", default="isaac_radeon_navigation")
    parser.add_argument("--max-steps", type=int, default=60)
    parser.add_argument("--odom-topic", default="/odom")
    parser.add_argument("--imu-topic", default="/imu/data")
    parser.add_argument("--cmd-vel-topic", default="/cmd_vel")
    parser.add_argument("--image-topic", default="/left/image_raw")
    args = parser.parse_args()

    bundle = os.environ.get("ISAAC_RADEON_ROS2_BUNDLE")
    if bundle:
        rclpy_path = os.path.join(bundle, "rclpy")
        if rclpy_path not in sys.path:
            sys.path.insert(0, rclpy_path)

    import rclpy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Image, Imu

    rclpy.init()
    node = rclpy.create_node("isaac_radeon_dataset_recorder")
    writer = EpisodeDatasetWriter(args.out_dir, task_name=args.task)
    latest: dict[str, Any] = {
        "action": [0.0, 0.0, 0.0],
        "imu": [0.0] * 6,
        "image": None,
        "steps": 0,
    }

    def on_cmd(msg: Any) -> None:
        latest["action"] = [float(msg.linear.x), float(msg.linear.y), float(msg.angular.z)]

    def on_imu(msg: Any) -> None:
        latest["imu"] = [
            float(msg.linear_acceleration.x),
            float(msg.linear_acceleration.y),
            float(msg.linear_acceleration.z),
            float(msg.angular_velocity.x),
            float(msg.angular_velocity.y),
            float(msg.angular_velocity.z),
        ]

    def on_img(msg: Any) -> None:
        enc = str(msg.encoding)
        ch = 1 if enc == "mono8" else (3 if enc == "rgb8" else (4 if enc == "rgba8" else 0))
        if ch > 0:
            latest["image"] = (int(msg.height), int(msg.width), ch, bytes(msg.data))

    def on_odom(msg: Any) -> None:
        if latest["steps"] >= args.max_steps:
            return
        t = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1.0e-9
        state = [
            float(msg.pose.pose.position.x),
            float(msg.pose.pose.position.y),
            float(msg.pose.pose.position.z),
            float(msg.pose.pose.orientation.x),
            float(msg.pose.pose.orientation.y),
            float(msg.pose.pose.orientation.z),
            float(msg.pose.pose.orientation.w),
            float(msg.twist.twist.linear.x),
            float(msg.twist.twist.angular.z),
        ]
        writer.add_step(t, state, latest["action"], latest["imu"], latest["image"])
        latest["steps"] += 1

    node.create_subscription(Twist, args.cmd_vel_topic, on_cmd, 10)
    node.create_subscription(Imu, args.imu_topic, on_imu, 10)
    node.create_subscription(Image, args.image_topic, on_img, 2)
    node.create_subscription(Odometry, args.odom_topic, on_odom, 10)

    try:
        while rclpy.ok() and latest["steps"] < args.max_steps:
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    finally:
        if latest["steps"] > 0:
            meta = writer.finish_episode()
            print("RADEON_DATASET_EPISODE=" + json.dumps(meta, sort_keys=True))
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
