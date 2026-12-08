#!/usr/bin/env python3
"""Live RX 7800 XT oracle for Phase 2 (rectified stereo pair + Radeon perception) & Phase 4 (LeRobot dataset recorder)."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import traceback

import omni.kit.app
import omni.usd
from pxr import Gf, PhysicsSchemaTools, UsdGeom, UsdPhysics

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


async def main() -> None:
    out_ds = Path(os.environ.get("ISAAC_RADEON_PHASE4_DATASET_DIR", "/tmp/radeon_phase4_dataset"))
    report: dict[str, object] = {
        "left_imgs": 0,
        "right_imgs": 0,
        "left_info_ok": False,
        "right_info_tx_ok": False,
        "stereo_disparity_pixels_differ": 0,
        "stereo_tf_ok": False,
        "perception_clusters": 0,
        "perception_2d_boxes": 0,
        "dataset_frames": 0,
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
        from sensor_msgs.msg import CameraInfo, Image, Imu, PointCloud2
        from tf2_msgs.msg import TFMessage
        from isaacsim.core.simulation_manager import SimulationManager

        perc = _load("radeon_perception_live", "ros2/nodes/radeon_perception_node.py")
        rec = _load("radeon_recorder_live", "ros2/tools/radeon_dataset_recorder.py")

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

        # Place two distinct obstacle pillars in front of the robot (+X).
        for name, pos, scl in [
            ("/World/ObstacleLeft", (3.0, 1.1, 0.75), (0.7, 0.7, 1.5)),
            ("/World/ObstacleRight", (3.6, -1.2, 0.75), (0.8, 0.8, 1.5)),
        ]:
            obs_cube = UsdGeom.Cube.Define(stage, name)
            obs_cube.CreateSizeAttr(1.0)
            xf = UsdGeom.Xformable(obs_cube)
            xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
            xf.AddScaleOp().Set(Gf.Vec3f(*scl))
            UsdPhysics.CollisionAPI.Apply(obs_cube.GetPrim())

        robot = UsdGeom.Cube.Define(stage, "/World/RobotBase")
        robot.CreateSizeAttr(0.6)
        UsdGeom.Xformable(robot).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.305))
        UsdPhysics.RigidBodyAPI.Apply(robot.GetPrim())
        UsdPhysics.CollisionAPI.Apply(robot.GetPrim())

        for _ in range(5):
            await app.next_update_async()

        ctx = Context()
        rclpy.init(args=None, context=ctx)
        node = rclpy.create_node("isaac_radeon_phase2_4_oracle", context=ctx)
        executor = SingleThreadedExecutor(context=ctx)
        executor.add_node(node)

        writer = rec.EpisodeDatasetWriter(out_ds, task_name="phase2_stereo_nav", fps=20.0)
        state = {
            "left_bytes": b"",
            "right_bytes": b"",
            "left_hw": (0, 0),
            "imu": [0.0] * 6,
            "tf_pairs": set(),
            "recorded": 0,
        }

        def on_left_img(msg):
            report["left_imgs"] = int(report["left_imgs"]) + 1
            state["left_bytes"] = bytes(msg.data)
            state["left_hw"] = (int(msg.height), int(msg.width))

        def on_right_img(msg):
            report["right_imgs"] = int(report["right_imgs"]) + 1
            state["right_bytes"] = bytes(msg.data)

        def on_left_info(msg):
            if msg.k[0] > 10.0 and abs(msg.p[3]) < 1e-6:
                report["left_info_ok"] = True

        def on_right_info(msg):
            fx = float(msg.k[0])
            expected_tx = -fx * 0.12
            if fx > 10.0 and abs(float(msg.p[3]) - expected_tx) < 1e-3:
                report["right_info_tx_ok"] = True

        def on_tf_static(msg):
            for tf in msg.transforms:
                state["tf_pairs"].add(f"{tf.header.frame_id}->{tf.child_frame_id}")

        def on_points(msg):
            pts = perc.unpack_pointcloud2_xyz(bytes(msg.data), int(msg.point_step), int(msg.width), int(msg.height))
            boxes = perc.cluster_pointcloud_obstacles(pts, voxel_size_m=0.5, min_points_per_cluster=6)
            if len(boxes) > int(report["perception_clusters"]):
                report["perception_clusters"] = len(boxes)
            n2d = sum(1 for b in boxes if perc.project_obstacle_to_2d_bbox(b) is not None)
            if n2d > int(report["perception_2d_boxes"]):
                report["perception_2d_boxes"] = n2d

        def on_imu(msg):
            state["imu"] = [
                float(msg.linear_acceleration.x),
                float(msg.linear_acceleration.y),
                float(msg.linear_acceleration.z),
                float(msg.angular_velocity.x),
                float(msg.angular_velocity.y),
                float(msg.angular_velocity.z),
            ]

        def on_odom(msg):
            if state["recorded"] >= 15:
                return
            t = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1.0e-9
            obs_vec = [
                float(msg.pose.pose.position.x),
                float(msg.pose.pose.position.y),
                float(msg.pose.pose.position.z),
                float(msg.twist.twist.linear.x),
                float(msg.twist.twist.angular.z),
            ]
            img_arg = None
            if state["left_bytes"] and state["left_hw"][0] > 0:
                img_arg = (state["left_hw"][0], state["left_hw"][1], 1, state["left_bytes"])
            writer.add_step(t, obs_vec, [0.8, 0.0, 0.0], state["imu"], img_arg)
            state["recorded"] += 1

        tf_static_qos = QoSProfile(
            depth=5,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        node.create_subscription(Image, "/left/image_raw", on_left_img, 2)
        node.create_subscription(CameraInfo, "/left/camera_info", on_left_info, 2)
        node.create_subscription(Image, "/right/image_raw", on_right_img, 2)
        node.create_subscription(CameraInfo, "/right/camera_info", on_right_info, 2)
        node.create_subscription(TFMessage, "/tf_static", on_tf_static, tf_static_qos)
        node.create_subscription(PointCloud2, "/points", on_points, 5)
        node.create_subscription(Imu, "/imu/data", on_imu, 10)
        node.create_subscription(Odometry, "/odom", on_odom, 10)
        cmd_pub = node.create_publisher(Twist, "/cmd_vel", 10)

        SimulationManager.setup_simulation(dt=1.0 / 60.0, device="cpu")
        SimulationManager.initialize_physics()

        for _ in range(15):
            executor.spin_once(timeout_sec=0.02)
            await app.next_update_async()

        for step in range(60):
            if step >= 10:
                tw = Twist()
                tw.linear.x = 0.8
                cmd_pub.publish(tw)
            executor.spin_once(timeout_sec=0.005)
            SimulationManager.step(steps=1, update_fabric=False)
            await app.next_update_async()
            executor.spin_once(timeout_sec=0.005)

        SimulationManager.invalidate_physics()

        if state["left_bytes"] and len(state["left_bytes"]) == len(state["right_bytes"]):
            diff_px = sum(1 for a, b in zip(state["left_bytes"], state["right_bytes"]) if abs(a - b) >= 15)
            report["stereo_disparity_pixels_differ"] = diff_px
        report["stereo_tf_ok"] = (
            "base_link->camera_left_optical" in state["tf_pairs"]
            and "camera_left_optical->camera_right_optical" in state["tf_pairs"]
        )
        if state["recorded"] > 0:
            ep_meta = writer.finish_episode()
            report["dataset_frames"] = ep_meta["length"]
            report["dataset_rgb_frames"] = ep_meta["rgb_frame_count"]

        checks = {
            "stereo_images_ok": int(report["left_imgs"]) >= 2
            and int(report["right_imgs"]) >= 2
            and int(report["stereo_disparity_pixels_differ"]) >= 500,
            "stereo_calibration_ok": bool(report["left_info_ok"] and report["right_info_tx_ok"]),
            "stereo_tf_ok": bool(report["stereo_tf_ok"]),
            "perception_ok": int(report["perception_clusters"]) >= 2 and int(report["perception_2d_boxes"]) >= 2,
            "dataset_recorder_ok": int(report["dataset_frames"]) >= 10 and (out_ds / "meta" / "info.json").is_file(),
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

    print("RADEON_PHASE2_4_PROBE=" + json.dumps(report, sort_keys=True))
    omni.kit.app.get_app().post_uncancellable_quit(0 if report["all_pass"] else 7)


asyncio.ensure_future(main())
