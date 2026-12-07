#!/usr/bin/env python3
import json
import math
import time

import rclpy
from sensor_msgs.msg import JointState


TARGET_POSITION_B = 0.35
TARGET_VELOCITY_A = 0.30
TARGET_VELOCITY_C = -0.25
EXPECTED_NAMES = {"JointA", "JointB", "JointC"}


def main() -> int:
    rclpy.init()
    node = rclpy.create_node("isaac_radeon_joint_command_mixed_roundtrip_probe")
    publisher = node.create_publisher(JointState, "joint_command", 10)
    received = []
    target_seen = False

    def on_joint_state(msg: JointState) -> None:
        nonlocal target_seen
        if set(msg.name) != EXPECTED_NAMES:
            return
        if len(msg.position) != 3 or len(msg.velocity) != 3:
            return
        sample = {
            name: {"position": float(msg.position[i]), "velocity": float(msg.velocity[i])}
            for i, name in enumerate(msg.name)
        }
        if not all(
            math.isfinite(value)
            for state in sample.values()
            for value in (state["position"], state["velocity"])
        ):
            return
        received.append(sample)
        target_seen = bool(
            abs(sample["JointB"]["position"] - TARGET_POSITION_B) <= 0.06
            and abs(sample["JointA"]["velocity"] - TARGET_VELOCITY_A) <= 0.06
            and abs(sample["JointC"]["velocity"] - TARGET_VELOCITY_C) <= 0.06
        )

    node.create_subscription(JointState, "/joint_states", on_joint_state, 10)
    deadline = time.monotonic() + 60.0
    next_publish = 0.0
    published = 0
    try:
        while time.monotonic() < deadline and not target_seen:
            rclpy.spin_once(node, timeout_sec=0.05)
            now = time.monotonic()
            if received and now >= next_publish:
                msg = JointState()
                # Deliberately reverse the articulation order. Each command mode
                # selects a different finite subset through NaN filtering.
                msg.name = ["JointC", "JointB", "JointA"]
                msg.position = [float("nan"), TARGET_POSITION_B, float("nan")]
                msg.velocity = [TARGET_VELOCITY_C, float("nan"), TARGET_VELOCITY_A]
                publisher.publish(msg)
                published += 1
                next_publish = now + 0.2
    finally:
        node.destroy_node()
        rclpy.shutdown()

    out = {
        "published": published,
        "received_count": len(received),
        "initial": received[0] if received else None,
        "final": received[-1] if received else None,
        "target_seen": target_seen,
        "roundtrip": bool(published > 0 and target_seen),
    }
    print("RADEON_ROS2_JOINT_COMMAND_MIXED_ROUNDTRIP=" + json.dumps(out, sort_keys=True), flush=True)
    return 0 if out["roundtrip"] else 10


if __name__ == "__main__":
    raise SystemExit(main())
