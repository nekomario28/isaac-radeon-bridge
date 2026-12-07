#!/usr/bin/env python3
import json
import math
import time

import rclpy
from sensor_msgs.msg import JointState


def main() -> int:
    rclpy.init()
    node = rclpy.create_node("isaac_radeon_joint_state_probe")
    received = []

    def on_joint_state(msg: JointState) -> None:
        sample = {
            "name": list(msg.name),
            "position": [float(value) for value in msg.position],
            "velocity": [float(value) for value in msg.velocity],
            "effort": [float(value) for value in msg.effort],
        }
        if sample["name"] == ["RevoluteJoint"] and sample["position"]:
            received.append(sample)

    node.create_subscription(JointState, "/joint_states", on_joint_state, 10)
    deadline = time.monotonic() + 45.0
    try:
        while time.monotonic() < deadline and len(received) < 5:
            rclpy.spin_once(node, timeout_sec=0.25)
    finally:
        node.destroy_node()
        rclpy.shutdown()

    finite = all(
        math.isfinite(value)
        for sample in received
        for field in ("position", "velocity", "effort")
        for value in sample[field]
    )
    moved = any(abs(sample["position"][0]) >= 0.05 for sample in received if sample["position"])
    out = {"received": received, "roundtrip": len(received) >= 3, "finite": finite, "moved": moved}
    print("RADEON_ROS2_JOINT_STATE_SUBSCRIBER=" + json.dumps(out, sort_keys=True), flush=True)
    return 0 if out["roundtrip"] and finite and moved else 6


if __name__ == "__main__":
    raise SystemExit(main())
