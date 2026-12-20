#!/usr/bin/env python3
from __future__ import annotations

from array import array
import json
import math
import os
import sys
import time

import rclpy
from sensor_msgs.msg import CameraInfo, Image


EXPECTED_FRAME = os.environ.get("ISAAC_RADEON_CAMERA_EXPECT_FRAME", "")
EXPECTED_WIDTH = int(os.environ.get("ISAAC_RADEON_ROS2_DEPTH_WIDTH", "160"))
EXPECTED_HEIGHT = int(os.environ.get("ISAAC_RADEON_ROS2_DEPTH_HEIGHT", "90"))
EXPECTED_NEAR_M = float(os.environ.get("ISAAC_RADEON_DEPTH_EXPECT_NEAR_M", "2.0"))
EXPECTED_FAR_M = float(os.environ.get("ISAAC_RADEON_DEPTH_EXPECT_FAR_M", "4.0"))
EXPECTED_TOLERANCE_M = float(os.environ.get("ISAAC_RADEON_DEPTH_EXPECT_TOLERANCE_M", "0.05"))
REQUIRE_METRIC_BANDS = os.environ.get("ISAAC_RADEON_DEPTH_REQUIRE_METRIC_BANDS", "1") != "0"


def _stamp(header) -> tuple[int, int]:
    return int(header.stamp.sec), int(header.stamp.nanosec)


def main() -> int:
    rclpy.init()
    node = rclpy.create_node("isaac_radeon_depth_subscriber_probe")
    out = {
        "depth_received": 0,
        "camera_info_received": 0,
        "depth_valid": False,
        "camera_info_valid": False,
        "matched_stamp": False,
        "matched_frame": False,
        "matched_dimensions": False,
        "require_metric_bands": REQUIRE_METRIC_BANDS,
    }
    depth_state = {}
    info_state = {}

    def on_depth(msg: Image) -> None:
        out["depth_received"] += 1
        payload = bytes(msg.data)
        values = array("f")
        if len(payload) % 4 == 0:
            values.frombytes(payload)
            if bool(msg.is_bigendian) != (sys.byteorder == "big"):
                values.byteswap()
        finite = [float(value) for value in values if math.isfinite(float(value)) and float(value) >= 0.0]
        unique = {round(value, 4) for value in finite[:: max(1, len(finite) // 4096)]}
        near_count = sum(abs(value - EXPECTED_NEAR_M) <= EXPECTED_TOLERANCE_M for value in finite)
        far_count = sum(abs(value - EXPECTED_FAR_M) <= EXPECTED_TOLERANCE_M for value in finite)
        depth_state.update(
            {
                "stamp": _stamp(msg.header),
                "frame_id": msg.header.frame_id,
                "width": int(msg.width),
                "height": int(msg.height),
                "encoding": msg.encoding,
                "step": int(msg.step),
                "bytes": len(payload),
                "finite_count": len(finite),
                "min_m": min(finite) if finite else None,
                "max_m": max(finite) if finite else None,
                "unique_sample_count": len(unique),
                "near_expected_m": EXPECTED_NEAR_M,
                "near_count": near_count,
                "far_expected_m": EXPECTED_FAR_M,
                "far_count": far_count,
                "tolerance_m": EXPECTED_TOLERANCE_M,
            }
        )
        out["depth_valid"] = bool(
            msg.encoding == "32FC1"
            and msg.width == EXPECTED_WIDTH
            and msg.height == EXPECTED_HEIGHT
            and msg.step == msg.width * 4
            and len(payload) == msg.height * msg.step
            and len(values) == msg.width * msg.height
            and finite
            and len(unique) > 1
            and (not REQUIRE_METRIC_BANDS or (near_count >= 16 and far_count >= 16))
        )

    def on_info(msg: CameraInfo) -> None:
        out["camera_info_received"] += 1
        k = [float(value) for value in msg.k]
        info_state.update(
            {
                "stamp": _stamp(msg.header),
                "frame_id": msg.header.frame_id,
                "width": int(msg.width),
                "height": int(msg.height),
                "distortion_model": msg.distortion_model,
                "k": k,
            }
        )
        out["camera_info_valid"] = bool(
            msg.width == EXPECTED_WIDTH
            and msg.height == EXPECTED_HEIGHT
            and len(k) == 9
            and math.isfinite(k[0])
            and math.isfinite(k[4])
            and k[0] > 0.0
            and k[4] > 0.0
        )

    node.create_subscription(Image, "/camera/depth/image_raw", on_depth, 2)
    node.create_subscription(CameraInfo, "/camera/depth/camera_info", on_info, 2)
    deadline = time.monotonic() + 30.0
    try:
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
            if depth_state and info_state:
                out["matched_stamp"] = depth_state["stamp"] == info_state["stamp"]
                out["matched_frame"] = bool(
                    depth_state["frame_id"]
                    and depth_state["frame_id"] == info_state["frame_id"]
                    and (not EXPECTED_FRAME or depth_state["frame_id"] == EXPECTED_FRAME)
                )
                out["matched_dimensions"] = (
                    (depth_state["width"], depth_state["height"])
                    == (info_state["width"], info_state["height"])
                )
                if (
                    out["depth_valid"]
                    and out["camera_info_valid"]
                    and out["matched_stamp"]
                    and out["matched_frame"]
                    and out["matched_dimensions"]
                ):
                    break
    finally:
        node.destroy_node()
        rclpy.shutdown()

    out["depth"] = depth_state
    out["camera_info"] = info_state
    out["roundtrip"] = bool(
        out["depth_valid"]
        and out["camera_info_valid"]
        and out["matched_stamp"]
        and out["matched_frame"]
        and out["matched_dimensions"]
    )
    print("RADEON_ROS2_DEPTH_ROUNDTRIP=" + json.dumps(out, sort_keys=True), flush=True)
    return 0 if out["roundtrip"] else 11


if __name__ == "__main__":
    raise SystemExit(main())
