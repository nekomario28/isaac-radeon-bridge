#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import os
import struct
import time

import rclpy
from sensor_msgs.msg import CameraInfo, CompressedImage, Image


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
EXPECTED_FRAME = os.environ.get("ISAAC_RADEON_CAMERA_EXPECT_FRAME", "")


def _stamp(header) -> tuple[int, int]:
    return int(header.stamp.sec), int(header.stamp.nanosec)


def _non_uniform_image(msg: Image) -> bool:
    channels = {"mono8": 1, "rgb8": 3, "rgba8": 4}.get(msg.encoding)
    if channels is None or msg.width < 1 or msg.height < 1:
        return False
    payload = bytes(msg.data)
    if len(payload) != msg.height * msg.step or msg.step != msg.width * channels:
        return False
    pixel_count = int(msg.width) * int(msg.height)
    sample_step = max(1, pixel_count // 8192)
    unique = set()
    lo, hi = 255, 0
    for pixel in range(0, pixel_count, sample_step):
        offset = pixel * channels
        if channels == 1:
            sample = (payload[offset],) * 3
        else:
            sample = tuple(payload[offset : offset + 3])
        unique.add(sample)
        lo = min(lo, *sample)
        hi = max(hi, *sample)
    return len(unique) > 1 and hi - lo >= 4


def main() -> int:
    rclpy.init()
    node = rclpy.create_node("isaac_radeon_storm_camera_standard_subscriber_probe")
    out = {
        "image_received": 0,
        "camera_info_received": 0,
        "compressed_received": 0,
        "image_valid": False,
        "camera_info_valid": False,
        "compressed_valid": False,
        "matched_stamp": False,
        "matched_frame": False,
        "matched_dimensions": False,
        "image_non_uniform": False,
    }
    image_state = {}
    info_state = {}
    compressed_state = {}

    def on_image(msg: Image) -> None:
        payload = bytes(msg.data)
        channels = {"mono8": 1, "rgb8": 3, "rgba8": 4}.get(msg.encoding)
        out["image_received"] += 1
        image_state.update(
            {
                "stamp": _stamp(msg.header),
                "frame_id": msg.header.frame_id,
                "width": int(msg.width),
                "height": int(msg.height),
                "encoding": msg.encoding,
                "step": int(msg.step),
                "bytes": len(payload),
            }
        )
        out["image_non_uniform"] = _non_uniform_image(msg)
        out["image_valid"] = bool(
            channels is not None
            and msg.is_bigendian == 0
            and msg.width == 1280
            and msg.height == 720
            and msg.step == msg.width * channels
            and len(payload) == msg.height * msg.step
            and out["image_non_uniform"]
        )

    def on_camera_info(msg: CameraInfo) -> None:
        out["camera_info_received"] += 1
        k = [float(value) for value in msg.k]
        p = [float(value) for value in msg.p]
        d = [float(value) for value in msg.d]
        fx = k[0] if len(k) == 9 else float("nan")
        fy = k[4] if len(k) == 9 else float("nan")
        cx = k[2] if len(k) == 9 else float("nan")
        cy = k[5] if len(k) == 9 else float("nan")
        info_state.update(
            {
                "stamp": _stamp(msg.header),
                "frame_id": msg.header.frame_id,
                "width": int(msg.width),
                "height": int(msg.height),
                "distortion_model": msg.distortion_model,
                "d": d,
                "k": k,
                "p": p,
                "fx": fx,
                "fy": fy,
                "cx": cx,
                "cy": cy,
            }
        )
        out["camera_info_valid"] = bool(
            msg.width == 1280
            and msg.height == 720
            and msg.distortion_model == "plumb_bob"
            and len(d) == 5
            and all(value == 0.0 for value in d)
            and len(k) == 9
            and len(msg.r) == 9
            and len(p) == 12
            and all(math.isfinite(value) for value in (fx, fy, cx, cy))
            and fx > 0.0
            and fy > 0.0
            and 0.0 <= cx < msg.width
            and 0.0 <= cy < msg.height
            and math.isclose(fx, fy, rel_tol=1.0e-6, abs_tol=1.0e-6)
        )

    def on_compressed(msg: CompressedImage) -> None:
        payload = bytes(msg.data)
        out["compressed_received"] += 1
        valid = len(payload) >= 24 and payload.startswith(PNG_SIGNATURE)
        width = height = 0
        if valid:
            width, height = struct.unpack(">II", payload[16:24])
        compressed_state.update(
            {
                "stamp": _stamp(msg.header),
                "frame_id": msg.header.frame_id,
                "width": int(width),
                "height": int(height),
                "format": msg.format,
                "bytes": len(payload),
            }
        )
        out["compressed_valid"] = bool(
            valid and msg.format == "png" and width == 1280 and height == 720 and len(payload) > 64
        )

    node.create_subscription(Image, "/camera/image_raw", on_image, 2)
    node.create_subscription(CameraInfo, "/camera/camera_info", on_camera_info, 2)
    node.create_subscription(CompressedImage, "/camera/image/compressed", on_compressed, 2)
    deadline = time.monotonic() + 30.0
    try:
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
            if image_state and info_state and compressed_state:
                out["matched_stamp"] = (
                    image_state["stamp"] == info_state["stamp"] == compressed_state["stamp"]
                )
                out["matched_frame"] = (
                    image_state["frame_id"] == info_state["frame_id"] == compressed_state["frame_id"]
                    and bool(image_state["frame_id"])
                    and (not EXPECTED_FRAME or image_state["frame_id"] == EXPECTED_FRAME)
                )
                out["matched_dimensions"] = (
                    (image_state["width"], image_state["height"])
                    == (info_state["width"], info_state["height"])
                    == (compressed_state["width"], compressed_state["height"])
                )
                if (
                    out["image_valid"]
                    and out["camera_info_valid"]
                    and out["compressed_valid"]
                    and out["matched_stamp"]
                    and out["matched_frame"]
                    and out["matched_dimensions"]
                ):
                    break
    finally:
        node.destroy_node()
        rclpy.shutdown()

    out["image"] = image_state
    out["camera_info"] = info_state
    out["compressed"] = compressed_state
    out["roundtrip"] = bool(
        out["image_valid"]
        and out["camera_info_valid"]
        and out["compressed_valid"]
        and out["matched_stamp"]
        and out["matched_frame"]
        and out["matched_dimensions"]
    )
    print("RADEON_ROS2_STORM_CAMERA_STANDARD_ROUNDTRIP=" + json.dumps(out, sort_keys=True), flush=True)
    return 0 if out["roundtrip"] else 11


if __name__ == "__main__":
    raise SystemExit(main())
