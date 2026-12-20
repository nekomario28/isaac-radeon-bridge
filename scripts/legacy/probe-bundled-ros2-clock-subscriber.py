#!/usr/bin/env python3
import json
import time

import rclpy
from rosgraph_msgs.msg import Clock


def main() -> int:
    rclpy.init()
    node = rclpy.create_node("isaac_radeon_clock_probe")
    received = []

    def on_clock(msg: Clock) -> None:
        received.append({"sec": int(msg.clock.sec), "nanosec": int(msg.clock.nanosec)})

    node.create_subscription(Clock, "/clock", on_clock, 10)
    deadline = time.monotonic() + 45.0
    try:
        while time.monotonic() < deadline and len(received) < 3:
            rclpy.spin_once(node, timeout_sec=0.25)
    finally:
        node.destroy_node()
        rclpy.shutdown()

    out = {
        "received": received,
        "roundtrip": len(received) >= 3,
        "monotonic": all(
            (b["sec"], b["nanosec"]) >= (a["sec"], a["nanosec"])
            for a, b in zip(received, received[1:])
        ),
    }
    print("RADEON_ROS2_CLOCK_SUBSCRIBER=" + json.dumps(out, sort_keys=True))
    return 0 if out["roundtrip"] and out["monotonic"] else 4


if __name__ == "__main__":
    raise SystemExit(main())
