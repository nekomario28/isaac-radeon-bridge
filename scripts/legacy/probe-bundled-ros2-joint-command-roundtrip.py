#!/usr/bin/env python3
import json
import math
import os
import time

import rclpy
from sensor_msgs.msg import JointState


TARGET_POSITION = 0.6
TARGET_VELOCITY = 0.4
TARGET_EFFORT = 0.05
MODE = os.environ.get("ISAAC_RADEON_ROS2_COMMAND_MODE", "position")


def main() -> int:
    rclpy.init()
    node = rclpy.create_node("isaac_radeon_joint_command_roundtrip_probe")
    publisher = node.create_publisher(JointState, "joint_command", 10)
    received = []
    target_seen = False

    def on_joint_state(msg: JointState) -> None:
        nonlocal target_seen
        if list(msg.name) != ["RevoluteJoint"] or not msg.position or not msg.velocity:
            return
        sample = {
            "position": float(msg.position[0]),
            "velocity": float(msg.velocity[0]),
            "effort": float(msg.effort[0]) if msg.effort else None,
        }
        if not math.isfinite(sample["position"]) or not math.isfinite(sample["velocity"]):
            return
        received.append(sample)
        if MODE == "position" and abs(sample["position"] - TARGET_POSITION) <= 0.05:
            target_seen = True
        elif MODE == "velocity" and abs(sample["velocity"] - TARGET_VELOCITY) <= 0.05:
            target_seen = True
        elif MODE == "effort" and published > 0 and sample["velocity"] > 0.1:
            target_seen = True

    node.create_subscription(JointState, "/joint_states", on_joint_state, 10)
    deadline = time.monotonic() + 60.0
    next_publish = 0.0
    published = 0
    try:
        if MODE not in {"position", "velocity", "effort"}:
            raise ValueError(f"unsupported command mode: {MODE}")
        while time.monotonic() < deadline and not target_seen:
            rclpy.spin_once(node, timeout_sec=0.05)
            now = time.monotonic()
            if received and now >= next_publish:
                msg = JointState()
                msg.name = ["RevoluteJoint"]
                if MODE == "position":
                    msg.position = [TARGET_POSITION]
                elif MODE == "velocity":
                    msg.velocity = [TARGET_VELOCITY]
                else:
                    msg.effort = [TARGET_EFFORT]
                publisher.publish(msg)
                published += 1
                next_publish = now + 0.2
    finally:
        node.destroy_node()
        rclpy.shutdown()

    out = {
        "mode": MODE,
        "published": published,
        "received_count": len(received),
        "initial": received[0] if received else None,
        "final": received[-1] if received else None,
        "target_position": TARGET_POSITION,
        "target_velocity": TARGET_VELOCITY,
        "target_effort": TARGET_EFFORT,
        "target_seen": target_seen,
        "roundtrip": bool(published > 0 and target_seen),
    }
    print("RADEON_ROS2_JOINT_COMMAND_ROUNDTRIP=" + json.dumps(out, sort_keys=True), flush=True)
    return 0 if out["roundtrip"] else 8


if __name__ == "__main__":
    raise SystemExit(main())
