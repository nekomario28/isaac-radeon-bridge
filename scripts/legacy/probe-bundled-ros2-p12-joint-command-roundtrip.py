#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import os
import time

import rclpy
from sensor_msgs.msg import JointState


TARGET = float(os.environ.get("ISAAC_RADEON_P12_COMMAND_TARGET", "0.4"))
TARGET_TOLERANCE = 0.05


def main() -> int:
    rclpy.init()
    node = rclpy.create_node("isaac_radeon_p12_joint_command_roundtrip_probe")
    publisher = node.create_publisher(JointState, "joint_command", 10)
    received = []
    target_seen = False
    published = 0

    def on_joint_state(msg: JointState) -> None:
        nonlocal target_seen
        names = list(msg.name)
        if "joint3" not in names or len(msg.position) != len(names):
            return
        index = names.index("joint3")
        value = float(msg.position[index])
        if not math.isfinite(value):
            return
        received.append(value)
        if published > 0 and abs(value - TARGET) <= TARGET_TOLERANCE:
            target_seen = True

    node.create_subscription(JointState, "/joint_states", on_joint_state, 10)
    deadline = time.monotonic() + 65.0
    next_publish = 0.0
    try:
        while time.monotonic() < deadline and not target_seen:
            rclpy.spin_once(node, timeout_sec=0.05)
            now = time.monotonic()
            if received and now >= next_publish:
                msg = JointState()
                msg.name = ["joint3"]
                msg.position = [TARGET]
                publisher.publish(msg)
                published += 1
                next_publish = now + 0.2
    finally:
        node.destroy_node()
        rclpy.shutdown()

    out = {
        "target_joint": "joint3",
        "target_position": TARGET,
        "target_tolerance": TARGET_TOLERANCE,
        "published": published,
        "received_count": len(received),
        "initial_position": received[0] if received else None,
        "final_position": received[-1] if received else None,
        "target_seen": target_seen,
        "roundtrip": bool(published > 0 and target_seen),
    }
    print("RADEON_ROS2_P12_JOINT_COMMAND_ROUNDTRIP=" + json.dumps(out, sort_keys=True), flush=True)
    return 0 if out["roundtrip"] else 10


if __name__ == "__main__":
    raise SystemExit(main())
