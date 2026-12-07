#!/usr/bin/env python3
from __future__ import annotations

from array import array
from collections import defaultdict
import json
import math
import sys
import time

import rclpy
from sensor_msgs.msg import CameraInfo, Image


TARGET_PAIRS = 5


def _stamp(header) -> tuple[int, int]:
    return int(header.stamp.sec), int(header.stamp.nanosec)


def main() -> int:
    rclpy.init()
    node = rclpy.create_node("isaac_radeon_rgb_depth_subscriber_probe")
    rgb = {}
    rgb_info = {}
    depth = {}
    depth_info = {}
    counts = {name: defaultdict(int) for name in ("rgb", "rgb_info", "depth", "depth_info")}
    pair_arrivals = []

    def paired_frame_count() -> int:
        stamps = set(counts["rgb"]) & set(counts["rgb_info"]) & set(counts["depth"]) & set(counts["depth_info"])
        return sum(min(counts[name][stamp] for name in counts) for stamp in stamps)

    def on_rgb(msg: Image) -> None:
        stamp = _stamp(msg.header)
        counts["rgb"][stamp] += 1
        valid = bool(
            msg.width > 0
            and msg.height > 0
            and msg.encoding in {"rgba8", "rgb8", "mono8"}
            and msg.step > 0
            and len(msg.data) == msg.height * msg.step
            and msg.header.frame_id
        )
        rgb[stamp] = {
            "valid": valid,
            "frame_id": msg.header.frame_id,
            "width": int(msg.width),
            "height": int(msg.height),
            "encoding": msg.encoding,
            "bytes": len(msg.data),
        }

    def on_rgb_info(msg: CameraInfo) -> None:
        stamp = _stamp(msg.header)
        counts["rgb_info"][stamp] += 1
        rgb_info[stamp] = {
            "valid": bool(msg.width > 0 and msg.height > 0 and msg.header.frame_id and msg.k[0] > 0 and msg.k[4] > 0),
            "frame_id": msg.header.frame_id,
            "width": int(msg.width),
            "height": int(msg.height),
        }

    def on_depth(msg: Image) -> None:
        stamp = _stamp(msg.header)
        counts["depth"][stamp] += 1
        values = array("f")
        payload = bytes(msg.data)
        if len(payload) % 4 == 0:
            values.frombytes(payload)
            if bool(msg.is_bigendian) != (sys.byteorder == "big"):
                values.byteswap()
        finite = [float(value) for value in values if math.isfinite(float(value)) and float(value) >= 0.0]
        sample_stride = max(1, len(finite) // 4096)
        unique = {round(value, 4) for value in finite[::sample_stride]}
        depth[stamp] = {
            "valid": bool(
                msg.encoding == "32FC1"
                and msg.width > 0
                and msg.height > 0
                and msg.step == msg.width * 4
                and len(payload) == msg.height * msg.step
                and len(values) == msg.width * msg.height
                and finite
                and len(unique) > 1
                and msg.header.frame_id
            ),
            "frame_id": msg.header.frame_id,
            "width": int(msg.width),
            "height": int(msg.height),
            "finite_count": len(finite),
            "min_m": min(finite) if finite else None,
            "max_m": max(finite) if finite else None,
        }

    def on_depth_info(msg: CameraInfo) -> None:
        stamp = _stamp(msg.header)
        counts["depth_info"][stamp] += 1
        depth_info[stamp] = {
            "valid": bool(msg.width > 0 and msg.height > 0 and msg.header.frame_id and msg.k[0] > 0 and msg.k[4] > 0),
            "frame_id": msg.header.frame_id,
            "width": int(msg.width),
            "height": int(msg.height),
        }

    node.create_subscription(Image, "/camera/image_raw", on_rgb, 2)
    node.create_subscription(CameraInfo, "/camera/camera_info", on_rgb_info, 2)
    node.create_subscription(Image, "/camera/depth/image_raw", on_depth, 2)
    node.create_subscription(CameraInfo, "/camera/depth/camera_info", on_depth_info, 2)

    deadline = time.monotonic() + 30.0
    try:
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
            paired = paired_frame_count()
            while len(pair_arrivals) < paired:
                pair_arrivals.append(time.monotonic())
            if paired >= TARGET_PAIRS:
                break
    finally:
        node.destroy_node()
        rclpy.shutdown()

    common = sorted(set(rgb) & set(rgb_info) & set(depth) & set(depth_info))
    pairs = []
    all_valid = True
    for stamp in common:
        r = rgb[stamp]
        ri = rgb_info[stamp]
        d = depth[stamp]
        di = depth_info[stamp]
        frame = r["frame_id"]
        valid = bool(
            r["valid"]
            and ri["valid"]
            and d["valid"]
            and di["valid"]
            and frame == ri["frame_id"] == d["frame_id"] == di["frame_id"]
            and (r["width"], r["height"]) == (ri["width"], ri["height"])
            and (d["width"], d["height"]) == (di["width"], di["height"])
        )
        all_valid = all_valid and valid
        pairs.append(
            {
                "stamp": stamp,
                "paired_count": min(counts[name][stamp] for name in counts),
                "frame_id": frame,
                "valid": valid,
                "rgb": r,
                "depth": d,
            }
        )

    wall_span_s = None
    if len(pair_arrivals) >= 2:
        wall_span_s = pair_arrivals[min(TARGET_PAIRS, len(pair_arrivals)) - 1] - pair_arrivals[0]
    simulation_span_s = None
    if len(common) >= 2:
        first = common[0]
        last = common[-1]
        simulation_span_s = (last[0] - first[0]) + (last[1] - first[1]) / 1_000_000_000.0

    paired = paired_frame_count()
    out = {
        "target_pairs": TARGET_PAIRS,
        "paired_frames": paired,
        "distinct_stamps": len(common),
        "pairs": pairs,
        "wall_span_s": wall_span_s,
        "simulation_span_s": simulation_span_s,
        "roundtrip": paired >= TARGET_PAIRS and bool(pairs) and all_valid,
    }
    print("RADEON_ROS2_RGB_DEPTH_ROUNDTRIP=" + json.dumps(out, sort_keys=True), flush=True)
    return 0 if out["roundtrip"] else 13


if __name__ == "__main__":
    raise SystemExit(main())
