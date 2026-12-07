#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import struct
import time

import rclpy
from sensor_msgs.msg import CompressedImage


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def main() -> int:
    rclpy.init()
    node = rclpy.create_node("isaac_radeon_storm_camera_subscriber_probe")
    out = {
        "received": 0,
        "valid_png": False,
        "frame_id": None,
        "format": None,
        "width": None,
        "height": None,
        "bytes": 0,
        "sha256": None,
    }

    def on_image(msg: CompressedImage) -> None:
        payload = bytes(msg.data)
        out["received"] += 1
        if len(payload) < 24 or not payload.startswith(PNG_SIGNATURE):
            return
        width, height = struct.unpack(">II", payload[16:24])
        if width < 1 or height < 1:
            return
        out.update(
            {
                "valid_png": True,
                "frame_id": msg.header.frame_id,
                "format": msg.format,
                "width": width,
                "height": height,
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )

    node.create_subscription(CompressedImage, "/camera/image/compressed", on_image, 2)
    deadline = time.monotonic() + 30.0
    try:
        while time.monotonic() < deadline and not out["valid_png"]:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.destroy_node()
        rclpy.shutdown()

    out["roundtrip"] = bool(
        out["valid_png"]
        and out["format"] == "png"
        and out["width"] == 1280
        and out["height"] == 720
        and out["bytes"] > 64
    )
    print("RADEON_ROS2_STORM_CAMERA_ROUNDTRIP=" + json.dumps(out, sort_keys=True), flush=True)
    return 0 if out["roundtrip"] else 11


if __name__ == "__main__":
    raise SystemExit(main())
