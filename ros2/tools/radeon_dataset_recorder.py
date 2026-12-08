#!/usr/bin/env python3
"""Synchronized LeRobot + native MCAP v0 episode recorder for isaac-radeon-bridge ROS 2 streams.

Records time-aligned robot state, odometry, IMU, and action/command vectors into both:
  1. LeRobot-friendly dataset layout (`meta/info.json`, `meta/episodes.jsonl`, `data/episode_*.npz`, `frames/*.png`)
  2. Native MCAP v0 binary container (`mcap/episode_000000.mcap`) directly openable in Foxglove Studio,
     implemented in pure Python with zero external dependencies and IEEE CRC32 verification.

Works both as a reusable Python library (`EpisodeDatasetWriter`, `McapWriter`) and as a standalone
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


MCAP_MAGIC = b"\x89MCAP0\r\n"
_OP_HEADER = 0x01
_OP_FOOTER = 0x02
_OP_SCHEMA = 0x03
_OP_CHANNEL = 0x04
_OP_MESSAGE = 0x05
_OP_STATISTICS = 0x0B
_OP_DATA_END = 0x0F


def _mcap_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<I", len(raw)) + raw


def _mcap_bytes(raw: bytes) -> bytes:
    return struct.pack("<I", len(raw)) + raw


def _mcap_map(mapping: dict[str, str]) -> bytes:
    body = b"".join(_mcap_str(k) + _mcap_str(v) for k, v in mapping.items())
    return struct.pack("<I", len(body)) + body


def _mcap_record(opcode: int, payload: bytes) -> bytes:
    return struct.pack("<BQ", opcode, len(payload)) + payload


class McapWriter:
    """Zero-dependency spec-compliant MCAP v0 binary writer for Foxglove Studio."""

    def __init__(self, path: str | Path, profile: str = "", library: str = "isaac-radeon-bridge-mcap-v0") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._buf = bytearray()
        self._buf.extend(MCAP_MAGIC)
        self._data_crc = 0
        self._schema_records: list[bytes] = []
        self._channel_records: list[bytes] = []
        self._next_schema_id = 1
        self._next_channel_id = 1
        self._channel_counts: dict[int, int] = {}
        self._message_count = 0
        self._min_time_ns: int | None = None
        self._max_time_ns: int | None = None
        self._closed = False

        header_rec = _mcap_record(_OP_HEADER, _mcap_str(profile) + _mcap_str(library))
        self._write_data_record(header_rec)

    def _write_data_record(self, rec: bytes) -> None:
        self._buf.extend(rec)
        self._data_crc = zlib.crc32(rec, self._data_crc) & 0xFFFFFFFF

    def register_schema(self, name: str, encoding: str, data: bytes) -> int:
        schema_id = self._next_schema_id
        self._next_schema_id += 1
        payload = struct.pack("<H", schema_id) + _mcap_str(name) + _mcap_str(encoding) + _mcap_bytes(data)
        rec = _mcap_record(_OP_SCHEMA, payload)
        self._schema_records.append(rec)
        self._write_data_record(rec)
        return schema_id

    def register_channel(
        self,
        schema_id: int,
        topic: str,
        message_encoding: str = "json",
        metadata: dict[str, str] | None = None,
    ) -> int:
        channel_id = self._next_channel_id
        self._next_channel_id += 1
        payload = (
            struct.pack("<HH", channel_id, schema_id)
            + _mcap_str(topic)
            + _mcap_str(message_encoding)
            + _mcap_map(metadata or {})
        )
        rec = _mcap_record(_OP_CHANNEL, payload)
        self._channel_records.append(rec)
        self._channel_counts[channel_id] = 0
        self._write_data_record(rec)
        return channel_id

    def add_message(
        self,
        channel_id: int,
        log_time_ns: int,
        data: bytes,
        publish_time_ns: int | None = None,
        sequence: int = 0,
    ) -> None:
        pub_ns = log_time_ns if publish_time_ns is None else publish_time_ns
        payload = struct.pack("<HIQQ", channel_id, sequence, log_time_ns, pub_ns) + data
        self._write_data_record(_mcap_record(_OP_MESSAGE, payload))
        self._message_count += 1
        self._channel_counts[channel_id] = self._channel_counts.get(channel_id, 0) + 1
        if self._min_time_ns is None or log_time_ns < self._min_time_ns:
            self._min_time_ns = log_time_ns
        if self._max_time_ns is None or log_time_ns > self._max_time_ns:
            self._max_time_ns = log_time_ns

    def close(self) -> Path:
        if self._closed:
            return self.path
        self._closed = True

        # DataEnd record with IEEE CRC32 over the data section.
        self._buf.extend(_mcap_record(_OP_DATA_END, struct.pack("<I", self._data_crc)))

        summary_start = len(self._buf)
        summary_buf = bytearray()
        for rec in self._schema_records:
            summary_buf.extend(rec)
        for rec in self._channel_records:
            summary_buf.extend(rec)

        ch_counts_bytes = b"".join(
            struct.pack("<HQ", ch_id, cnt) for ch_id, cnt in sorted(self._channel_counts.items())
        )
        stats_payload = (
            struct.pack(
                "<QHIIIIQQ",
                self._message_count,
                len(self._schema_records),
                len(self._channel_records),
                0,
                0,
                0,
                self._min_time_ns or 0,
                self._max_time_ns or 0,
            )
            + struct.pack("<I", len(ch_counts_bytes))
            + ch_counts_bytes
        )
        summary_buf.extend(_mcap_record(_OP_STATISTICS, stats_payload))
        self._buf.extend(summary_buf)

        # Footer CRC covers summary section + footer record header + summary_start + summary_offset_start.
        footer_prefix = struct.pack("<BQQQ", _OP_FOOTER, 20, summary_start, 0)
        summary_crc = zlib.crc32(footer_prefix, zlib.crc32(summary_buf)) & 0xFFFFFFFF
        self._buf.extend(footer_prefix + struct.pack("<I", summary_crc))
        self._buf.extend(MCAP_MAGIC)

        self.path.write_bytes(bytes(self._buf))
        return self.path


def inspect_mcap_file(path: str | Path) -> dict[str, Any]:
    """Validate an MCAP v0 file's magic, framing, channels, and message counts."""
    raw = Path(path).read_bytes()
    if len(raw) < len(MCAP_MAGIC) * 2 or raw[:8] != MCAP_MAGIC or raw[-8:] != MCAP_MAGIC:
        raise ValueError("Invalid MCAP v0 header/footer magic")

    pos = 8
    end = len(raw) - 8
    opcodes: list[int] = []
    channels: dict[int, str] = {}
    message_count = 0
    footer_summary_start = None
    in_summary = False

    while pos < end:
        opcode, length = struct.unpack_from("<BQ", raw, pos)
        pos += 9
        payload = raw[pos : pos + length]
        pos += length
        opcodes.append(opcode)
        if opcode == _OP_DATA_END:
            in_summary = True
        elif opcode == _OP_CHANNEL and not in_summary:
            ch_id, _schema_id = struct.unpack_from("<HH", payload, 0)
            tlen = struct.unpack_from("<I", payload, 4)[0]
            topic = payload[8 : 8 + tlen].decode("utf-8")
            channels[ch_id] = topic
        elif opcode == _OP_MESSAGE and not in_summary:
            message_count += 1
        elif opcode == _OP_FOOTER:
            footer_summary_start, _summary_offset_start, _summary_crc = struct.unpack_from("<QQI", payload, 0)

    return {
        "valid_magic": True,
        "byte_size": len(raw),
        "record_count": len(opcodes),
        "message_count": message_count,
        "topics": sorted(channels.values()),
        "has_data_end": _OP_DATA_END in opcodes,
        "has_statistics": _OP_STATISTICS in opcodes,
        "has_footer": _OP_FOOTER in opcodes,
        "footer_summary_start": footer_summary_start,
    }


class EpisodeDatasetWriter:
    """Writes synchronized simulation episodes in LeRobot (meta+NPZ+PNG) + native MCAP v0 layout."""

    def __init__(
        self,
        out_dir: str | Path,
        task_name: str = "isaac_radeon_teleop",
        fps: float = 20.0,
        write_mcap: bool = True,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.task_name = task_name
        self.fps = float(fps)
        self.write_mcap = bool(write_mcap)
        self.meta_dir = self.out_dir / "meta"
        self.data_dir = self.out_dir / "data"
        self.frames_dir = self.out_dir / "frames"
        self.mcap_dir = self.out_dir / "mcap"
        self.meta_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        if self.write_mcap:
            self.mcap_dir.mkdir(parents=True, exist_ok=True)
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

    def _export_episode_mcap(self, ep_idx: int) -> Path:
        mcap_path = self.mcap_dir / f"episode_{ep_idx:06d}.mcap"
        writer = McapWriter(mcap_path)
        json_schema = json.dumps({"type": "object"}).encode("utf-8")
        s_state = writer.register_schema("isaac_radeon/ObservationState", "jsonschema", json_schema)
        s_action = writer.register_schema("isaac_radeon/ActionCommand", "jsonschema", json_schema)
        s_imu = writer.register_schema("isaac_radeon/ImuSample", "jsonschema", json_schema)
        ch_state = writer.register_channel(s_state, "/odom", "json")
        ch_action = writer.register_channel(s_action, "/cmd_vel", "json")
        ch_imu = writer.register_channel(s_imu, "/imu/data", "json")

        for seq, (ts, state, act, imu) in enumerate(
            zip(self._timestamps, self._states, self._actions, self._imus)
        ):
            t_ns = max(0, int(round(ts * 1e9)))
            writer.add_message(
                ch_state,
                t_ns,
                json.dumps({"timestamp_s": ts, "state": state}, separators=(",", ":")).encode("utf-8"),
                sequence=seq,
            )
            writer.add_message(
                ch_action,
                t_ns,
                json.dumps({"timestamp_s": ts, "action": act}, separators=(",", ":")).encode("utf-8"),
                sequence=seq,
            )
            writer.add_message(
                ch_imu,
                t_ns,
                json.dumps({"timestamp_s": ts, "imu_accel_gyro": imu}, separators=(",", ":")).encode("utf-8"),
                sequence=seq,
            )
        return writer.close()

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
        mcap_rel: str | None = None
        if self.write_mcap:
            mcap_path = self._export_episode_mcap(ep_idx)
            mcap_rel = str(mcap_path.relative_to(self.out_dir))
        ep_meta = {
            "episode_index": ep_idx,
            "tasks": [self.task_name],
            "length": length,
            "data_file": str(ep_file.relative_to(self.out_dir)),
            "mcap_file": mcap_rel,
            "rgb_frame_count": len(self._frame_paths),
        }
        with (self.meta_dir / "episodes.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(ep_meta, sort_keys=True) + "\n")

        self._episode_index += 1
        self._total_frames += length
        info = {
            "codebase_version": "lerobot-compatible-v2-npz-mcap",
            "robot_type": "isaac_radeon_bridge",
            "fps": self.fps,
            "total_episodes": self._episode_index,
            "total_frames": self._total_frames,
            "mcap_enabled": self.write_mcap,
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
    parser.add_argument("--no-mcap", action="store_true", help="Disable native MCAP v0 export")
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
    writer = EpisodeDatasetWriter(args.out_dir, task_name=args.task, write_mcap=not args.no_mcap)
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
