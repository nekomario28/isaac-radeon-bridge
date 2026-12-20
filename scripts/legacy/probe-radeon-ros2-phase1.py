#!/usr/bin/env python3
"""Live RX 7800 XT end-to-end oracle for Phase 1 ROS 2 ecosystem integration.

Launched via:
  ISAAC_ROOT=/data/isaacsim ./scripts/run-isaac-radeon.sh --with-ros2 --no-window \
    --exec "$PWD/scripts/probe-radeon-ros2-phase1.py"

Creates a walled room + dynamic robot chassis (/World/RobotBase) and verifies all
Phase 1 ROS 2 contracts via a separate rclpy peer node over DDS:
  - /clock
  - /tf_static (TRANSIENT_LOCAL: base_link -> lidar_link, imu_link)
  - /tf        (odom -> base_link)
  - /odom      (pose + body twist)
  - /cmd_vel   (drives /World/RobotBase forward in +X and verifies odom motion)
  - /imu/data  (gravity-compensated upright linear acceleration ~ +9.81 m/s^2)
  - /scan      (Hardware Vulkan Ray-Query 360-ray LaserScan hitting room walls ~3.7-4.0 m)
  - /points    (Hardware Vulkan Ray-Query 16x180 PointCloud2 float32 xyzi)
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import struct
import sys
import traceback

import omni.kit.app
import omni.physx
import omni.usd
from pxr import Gf, PhysicsSchemaTools, UsdGeom, UsdPhysics


async def main() -> None:
    report: dict[str, object] = {
        "clock_msgs": 0,
        "tf_msgs": 0,
        "tf_static_frames": [],
        "odom_msgs": 0,
        "imu_msgs": 0,
        "scan_msgs": 0,
        "points_msgs": 0,
        "odom_initial_x": None,
        "odom_final_x": None,
        "odom_max_vx": 0.0,
        "imu_mean_az": None,
        "scan_rays": 0,
        "scan_finite_hits": 0,
        "scan_median_range_m": None,
        "points_width": 0,
        "all_pass": False,
    }
    ctx = None
    node = None
    executor = None
    try:
        bundle = os.environ["ISAAC_RADEON_ROS2_BUNDLE"]
        rclpy_path = os.path.join(bundle, "rclpy")
        if rclpy_path not in sys.path:
            sys.path.insert(0, rclpy_path)

        import rclpy
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from geometry_msgs.msg import Twist
        from nav_msgs.msg import Odometry
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import Imu, LaserScan, PointCloud2
        from tf2_msgs.msg import TFMessage

        app = omni.kit.app.get_app()
        usd_ctx = omni.usd.get_context()
        await usd_ctx.new_stage_async()
        stage = usd_ctx.get_stage()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)

        scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
        scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
        scene.CreateGravityMagnitudeAttr().Set(9.81)

        PhysicsSchemaTools.addGroundPlane(
            stage, "/World/GroundPlane", "Z", 20.0, Gf.Vec3f(0.0, 0.0, 0.0), Gf.Vec3f(0.5)
        )

        # Build 4 static walls at x = +/-4.0m, y = +/-4.0m (thickness 0.2m -> inner wall at 3.9m).
        wall_specs = [
            ("/World/WallNorth", (0.0, 4.0, 1.25), (8.2, 0.2, 2.5)),
            ("/World/WallSouth", (0.0, -4.0, 1.25), (8.2, 0.2, 2.5)),
            ("/World/WallEast", (4.0, 0.0, 1.25), (0.2, 8.2, 2.5)),
            ("/World/WallWest", (-4.0, 0.0, 1.25), (0.2, 8.2, 2.5)),
        ]
        for wpath, pos, scale in wall_specs:
            wall = UsdGeom.Cube.Define(stage, wpath)
            wall.CreateSizeAttr(1.0)
            wxf = UsdGeom.Xformable(wall)
            wxf.AddTranslateOp().Set(Gf.Vec3d(*pos))
            wxf.AddScaleOp().Set(Gf.Vec3f(*scale))
            UsdPhysics.CollisionAPI.Apply(wall.GetPrim())

        # Dynamic robot chassis at origin (size=0.6m -> resting z=0.3m).
        robot = UsdGeom.Cube.Define(stage, "/World/RobotBase")
        robot.CreateSizeAttr(0.6)
        rxf = UsdGeom.Xformable(robot)
        rxf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.305))
        UsdPhysics.RigidBodyAPI.Apply(robot.GetPrim())
        UsdPhysics.CollisionAPI.Apply(robot.GetPrim())

        for _ in range(5):
            await app.next_update_async()

        # Create independent ROS 2 peer node over DDS (same contract as Nav2 / Isaac ROS / RViz2).
        ctx = Context()
        rclpy.init(args=None, context=ctx)
        node = rclpy.create_node("isaac_radeon_phase1_oracle", context=ctx)
        executor = SingleThreadedExecutor(context=ctx)
        executor.add_node(node)

        imu_az_samples: list[float] = []
        last_scan_ranges: list[float] = []
        last_points_width = 0
        last_points_sample_ok = False

        def on_clock(msg) -> None:
            report["clock_msgs"] = int(report["clock_msgs"]) + 1

        def on_tf(msg) -> None:
            if msg.transforms:
                report["tf_msgs"] = int(report["tf_msgs"]) + 1

        def on_tf_static(msg) -> None:
            frames = list(report["tf_static_frames"])
            for tf in msg.transforms:
                pair = f"{tf.header.frame_id}->{tf.child_frame_id}"
                if pair not in frames:
                    frames.append(pair)
            report["tf_static_frames"] = frames

        def on_odom(msg) -> None:
            report["odom_msgs"] = int(report["odom_msgs"]) + 1
            x = float(msg.pose.pose.position.x)
            vx = float(msg.twist.twist.linear.x)
            if report["odom_initial_x"] is None:
                report["odom_initial_x"] = x
            report["odom_final_x"] = x
            if vx > float(report["odom_max_vx"]):
                report["odom_max_vx"] = vx

        def on_imu(msg) -> None:
            report["imu_msgs"] = int(report["imu_msgs"]) + 1
            az = float(msg.linear_acceleration.z)
            if math.isfinite(az):
                imu_az_samples.append(az)

        def on_scan(msg) -> None:
            nonlocal last_scan_ranges
            report["scan_msgs"] = int(report["scan_msgs"]) + 1
            report["scan_rays"] = len(msg.ranges)
            last_scan_ranges = [float(r) for r in msg.ranges]

        def on_points(msg) -> None:
            nonlocal last_points_width, last_points_sample_ok
            report["points_msgs"] = int(report["points_msgs"]) + 1
            last_points_width = int(msg.width)
            if msg.width > 0 and len(msg.data) >= 16 and msg.point_step == 16:
                x, y, z, inten = struct.unpack_from("<ffff", bytes(msg.data), 0)
                last_points_sample_ok = all(math.isfinite(v) for v in (x, y, z, inten))

        tf_static_qos = QoSProfile(
            depth=5,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        node.create_subscription(Clock, "/clock", on_clock, 10)
        node.create_subscription(TFMessage, "/tf", on_tf, 10)
        node.create_subscription(TFMessage, "/tf_static", on_tf_static, tf_static_qos)
        node.create_subscription(Odometry, "/odom", on_odom, 10)
        node.create_subscription(Imu, "/imu/data", on_imu, 10)
        node.create_subscription(LaserScan, "/scan", on_scan, 5)
        node.create_subscription(PointCloud2, "/points", on_points, 5)
        cmd_pub = node.create_publisher(Twist, "/cmd_vel", 10)

        from isaacsim.core.simulation_manager import SimulationManager

        SimulationManager.setup_simulation(dt=1.0 / 60.0, device="cpu")
        SimulationManager.initialize_physics()

        # Allow DDS discovery to match publishers and subscribers.
        for _ in range(15):
            executor.spin_once(timeout_sec=0.02)
            await app.next_update_async()

        for step in range(90):
            if step >= 15:
                twist = Twist()
                twist.linear.x = 1.5
                twist.angular.z = 0.0
                cmd_pub.publish(twist)
            executor.spin_once(timeout_sec=0.005)
            SimulationManager.step(steps=1, update_fabric=False)
            await app.next_update_async()
            executor.spin_once(timeout_sec=0.005)

        SimulationManager.invalidate_physics()

        finite_ranges = sorted(r for r in last_scan_ranges if math.isfinite(r))
        report["scan_finite_hits"] = len(finite_ranges)
        report["scan_median_range_m"] = finite_ranges[len(finite_ranges) // 2] if finite_ranges else None
        report["points_width"] = last_points_width
        report["points_sample_ok"] = last_points_sample_ok
        report["imu_mean_az"] = (sum(imu_az_samples) / len(imu_az_samples)) if imu_az_samples else None

        dx = (
            float(report["odom_final_x"]) - float(report["odom_initial_x"])
            if report["odom_initial_x"] is not None and report["odom_final_x"] is not None
            else 0.0
        )
        report["odom_dx_m"] = dx

        checks = {
            "clock_ok": int(report["clock_msgs"]) >= 20,
            "tf_ok": int(report["tf_msgs"]) >= 5,
            "tf_static_ok": "base_link->lidar_link" in report["tf_static_frames"]
            and "base_link->imu_link" in report["tf_static_frames"],
            "odom_cmd_vel_ok": int(report["odom_msgs"]) >= 20 and dx >= 0.25 and float(report["odom_max_vx"]) >= 0.4,
            "imu_ok": int(report["imu_msgs"]) >= 20
            and report["imu_mean_az"] is not None
            and abs(float(report["imu_mean_az"]) - 9.81) <= 1.5,
            "scan_ok": int(report["scan_msgs"]) >= 2
            and int(report["scan_rays"]) == 360
            and int(report["scan_finite_hits"]) >= 300
            and report["scan_median_range_m"] is not None
            and 2.0 <= float(report["scan_median_range_m"]) <= 6.0,
            "points_ok": int(report["points_msgs"]) >= 2
            and int(report["points_width"]) >= 500
            and last_points_sample_ok,
        }
        report["checks"] = checks
        report["all_pass"] = all(checks.values())
    except Exception as exc:
        report["error"] = repr(exc)
        report["traceback"] = traceback.format_exc()
    finally:
        try:
            if executor is not None:
                executor.shutdown()
            if node is not None:
                node.destroy_node()
            if ctx is not None:
                ctx.shutdown()
        except Exception:
            pass

    print("RADEON_ROS2_PHASE1_PROBE=" + json.dumps(report, sort_keys=True))
    omni.kit.app.get_app().post_uncancellable_quit(0 if report["all_pass"] else 7)


asyncio.ensure_future(main())
