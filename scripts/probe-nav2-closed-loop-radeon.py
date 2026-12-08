#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Live RX 7800 XT closed-loop ROS 2 Nav2-style navigation test (LiDAR /scan + /odom + /cmd_vel).

Run via: ./python.sh scripts/probe-nav2-closed-loop-radeon.py
Verifies a full closed-loop mobile-robot navigation stack on AMD Radeon:
  - Differential-drive robot + blocking wall obstacle in Isaac Sim 6.0.1
  - Standard NVIDIA ROS 2 ActionGraph (/clock, /odom, /cmd_vel -> DifferentialController)
  - Standard RTX LiDAR OmniGraph (/scan) auto-routed live to Vulkan Ray-Query P17
    by `isaac.radeon.stage.autoroute`
  - External rclpy closed-loop reactive navigator subscribing to /odom + /scan
    and publishing /cmd_vel to turn around the blocking wall and advance cleanly
"""

from __future__ import annotations

import json
import math
import sys


def _build_diff_drive_arena(stage) -> tuple[str, str]:
    from pxr import Gf, PhysxSchema, PhysicsSchemaTools, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade

    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
    scene.CreateGravityMagnitudeAttr().Set(9.81)

    PhysicsSchemaTools.addGroundPlane(stage, "/World/GroundPlane", "Z", 20.0, Gf.Vec3f(0, 0, 0), Gf.Vec3f(0.35))

    # Blocking wall directly ahead of the robot at x = +1.35 m
    wall = UsdGeom.Cube.Define(stage, "/World/BlockingWall")
    wall.CreateSizeAttr(1.0)
    wxf = UsdGeom.Xformable(wall)
    wxf.AddTranslateOp().Set(Gf.Vec3d(1.35, 0.0, 0.5))
    wxf.AddScaleOp().Set(Gf.Vec3f(0.2, 2.2, 1.0))
    UsdPhysics.CollisionAPI.Apply(wall.GetPrim())

    # Side corridor wall at y = -2.2 m
    swall = UsdGeom.Cube.Define(stage, "/World/SideWall")
    swall.CreateSizeAttr(1.0)
    sxf = UsdGeom.Xformable(swall)
    sxf.AddTranslateOp().Set(Gf.Vec3d(1.5, -2.2, 0.5))
    sxf.AddScaleOp().Set(Gf.Vec3f(4.0, 0.2, 1.0))
    UsdPhysics.CollisionAPI.Apply(swall.GetPrim())

    # Simple 2-wheel differential-drive robot + low-friction casters at origin (unscaled RigidBody frames)
    robot_path = "/World/DiffBot"
    robot = UsdGeom.Xform.Define(stage, robot_path)
    UsdPhysics.ArticulationRootAPI.Apply(robot.GetPrim())
    PhysxSchema.PhysxArticulationAPI.Apply(robot.GetPrim()).CreateEnabledSelfCollisionsAttr(False)

    chassis = UsdGeom.Xform.Define(stage, f"{robot_path}/base_link")
    UsdGeom.Xformable(chassis).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.14))
    UsdPhysics.RigidBodyAPI.Apply(chassis.GetPrim())
    UsdPhysics.MassAPI.Apply(chassis.GetPrim()).CreateMassAttr(6.0)

    body_geo = UsdGeom.Cube.Define(stage, f"{robot_path}/base_link/body_geom")
    body_geo.CreateSizeAttr(1.0)
    UsdGeom.Xformable(body_geo).AddScaleOp().Set(Gf.Vec3f(0.34, 0.24, 0.12))
    UsdPhysics.CollisionAPI.Apply(body_geo.GetPrim())

    wheel_mat = UsdShade.Material.Define(stage, "/World/HighFrictionWheelMat")
    wpm = UsdPhysics.MaterialAPI.Apply(wheel_mat.GetPrim())
    wpm.CreateStaticFrictionAttr(1.5)
    wpm.CreateDynamicFrictionAttr(1.2)
    wpm.CreateRestitutionAttr(0.0)

    wheel_r = 0.08
    wheel_half_track = 0.16
    for side, y_pos in (("left", wheel_half_track), ("right", -wheel_half_track)):
        w = UsdGeom.Sphere.Define(stage, f"{robot_path}/{side}_wheel")
        w.CreateRadiusAttr(wheel_r)
        wxf = UsdGeom.Xformable(w)
        wxf.AddTranslateOp().Set(Gf.Vec3d(0.0, y_pos, wheel_r))
        UsdPhysics.RigidBodyAPI.Apply(w.GetPrim())
        UsdPhysics.CollisionAPI.Apply(w.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(w.GetPrim()).Bind(wheel_mat, UsdShade.Tokens.weakerThanDescendants, "physics")
        UsdPhysics.MassAPI.Apply(w.GetPrim()).CreateMassAttr(0.8)

        j = UsdPhysics.RevoluteJoint.Define(stage, f"{robot_path}/{side}_wheel_joint")
        j.CreateAxisAttr("Y")
        j.CreateBody0Rel().SetTargets([f"{robot_path}/base_link"])
        j.CreateBody1Rel().SetTargets([f"{robot_path}/{side}_wheel"])
        j.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, y_pos, wheel_r - 0.14))
        j.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        drv = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "angular")
        drv.CreateTypeAttr("force")
        drv.CreateDampingAttr(20.0)
        drv.CreateStiffnessAttr(0.0)
        drv.CreateMaxForceAttr(50.0)

    # Low-friction material for balance skids so differential wheels pivot smoothly
    caster_mat = UsdShade.Material.Define(stage, "/World/LowFrictionMat")
    pm = UsdPhysics.MaterialAPI.Apply(caster_mat.GetPrim())
    pm.CreateStaticFrictionAttr(0.01)
    pm.CreateDynamicFrictionAttr(0.01)
    pm.CreateRestitutionAttr(0.0)

    # Low-friction front & rear balance skids (2 mm clearance so drive wheels carry normal load)
    for tag, x_pos in (("front", 0.14), ("rear", -0.14)):
        c = UsdGeom.Sphere.Define(stage, f"{robot_path}/{tag}_caster")
        c.CreateRadiusAttr(0.048)
        UsdGeom.Xformable(c).AddTranslateOp().Set(Gf.Vec3d(x_pos, 0.0, 0.05))
        UsdPhysics.RigidBodyAPI.Apply(c.GetPrim())
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(caster_mat, UsdShade.Tokens.weakerThanDescendants, "physics")
        UsdPhysics.MassAPI.Apply(c.GetPrim()).CreateMassAttr(0.2)
        fj = UsdPhysics.FixedJoint.Define(stage, f"{robot_path}/{tag}_caster_joint")
        fj.CreateBody0Rel().SetTargets([f"{robot_path}/base_link"])
        fj.CreateBody1Rel().SetTargets([f"{robot_path}/{tag}_caster"])
        fj.CreateLocalPos0Attr().Set(Gf.Vec3f(x_pos, 0.0, 0.05 - 0.14))
        fj.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))

    # LiDAR mount on top of chassis (unscaled base_link -> z = +0.20 m above base_link = 0.34 m world)
    lidar_path = f"{robot_path}/base_link/base_scan"
    lidar = UsdGeom.Xform.Define(stage, lidar_path)
    UsdGeom.Xformable(lidar).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.20))
    lidar.GetPrim().CreateAttribute("omni:sensor:Core:nearRangeM", Sdf.ValueTypeNames.Float).Set(0.22)
    lidar.GetPrim().CreateAttribute("omni:sensor:Core:farRangeM", Sdf.ValueTypeNames.Float).Set(8.0)
    lidar.GetPrim().CreateAttribute("omni:sensor:Core:scanRateBaseHz", Sdf.ValueTypeNames.Float).Set(10.0)

    sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
    sun.CreateIntensityAttr(2.0)
    return robot_path, lidar_path


def main() -> int:
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "renderer": "pxr"})
    report: dict[str, object] = {"nav2_closed_loop_pass": False}

    try:
        import isaacsim.core.experimental.utils.app as app_utils
        import numpy as np
        import omni.graph.core as og
        import omni.timeline
        import omni.usd
        import usdrt.Sdf

        app_utils.enable_extension("isaacsim.ros2.bridge")
        app.update()

        import rclpy
        import rclpy.context
        from geometry_msgs.msg import Twist
        from nav_msgs.msg import Odometry
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import LaserScan

        ctx = omni.usd.get_context()
        ctx.new_stage()
        stage = ctx.get_stage()
        robot_path, lidar_path = _build_diff_drive_arena(stage)

        # Standard NVIDIA ROS 2 Nav2 ActionGraph (native ROS 2 + RTX LiDAR auto-routed to Vulkan P17)
        og.Controller.edit(
            {"graph_path": "/World/Nav2Graph", "evaluator_name": "execution"},
            {
                og.Controller.Keys.CREATE_NODES: [
                    ("OnTick", "omni.graph.action.OnPlaybackTick"),
                    ("SimTime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
                    ("RosCtx", "isaacsim.ros2.bridge.ROS2Context"),
                    ("PubClock", "isaacsim.ros2.bridge.ROS2PublishClock"),
                    ("ComputeOdom", "isaacsim.core.nodes.IsaacComputeOdometry"),
                    ("PubOdom", "isaacsim.ros2.bridge.ROS2PublishOdometry"),
                    ("SubTwist", "isaacsim.ros2.bridge.ROS2SubscribeTwist"),
                    ("BreakLin", "omni.graph.nodes.BreakVector3"),
                    ("BreakAng", "omni.graph.nodes.BreakVector3"),
                    ("DiffCtrl", "isaacsim.robot.wheeled_robots.DifferentialController"),
                    ("ArtCtrl", "isaacsim.core.nodes.IsaacArticulationController"),
                ],
                og.Controller.Keys.SET_VALUES: [
                    ("ComputeOdom.inputs:chassisPrim", [usdrt.Sdf.Path(f"{robot_path}/base_link")]),
                    ("PubOdom.inputs:topicName", "/nav2_test/odom"),
                    ("PubOdom.inputs:odomFrameId", "odom"),
                    ("PubOdom.inputs:chassisFrameId", "base_link"),
                    ("SubTwist.inputs:topicName", "/nav2_test/cmd_vel"),
                    ("DiffCtrl.inputs:wheelRadius", 0.08),
                    ("DiffCtrl.inputs:wheelDistance", 0.32),
                    ("DiffCtrl.inputs:maxWheelSpeed", 25.0),
                    ("ArtCtrl.inputs:targetPrim", [usdrt.Sdf.Path(robot_path)]),
                    ("ArtCtrl.inputs:jointNames", ["left_wheel_joint", "right_wheel_joint"]),
                ],
                og.Controller.Keys.CONNECT: [
                    ("OnTick.outputs:tick", "PubClock.inputs:execIn"),
                    ("OnTick.outputs:tick", "ComputeOdom.inputs:execIn"),
                    ("OnTick.outputs:tick", "SubTwist.inputs:execIn"),
                    ("OnTick.outputs:tick", "ArtCtrl.inputs:execIn"),
                    ("RosCtx.outputs:context", "PubClock.inputs:context"),
                    ("RosCtx.outputs:context", "PubOdom.inputs:context"),
                    ("RosCtx.outputs:context", "SubTwist.inputs:context"),
                    ("SimTime.outputs:simulationTime", "PubClock.inputs:timeStamp"),
                    ("SimTime.outputs:simulationTime", "PubOdom.inputs:timeStamp"),
                    ("ComputeOdom.outputs:execOut", "PubOdom.inputs:execIn"),
                    ("ComputeOdom.outputs:position", "PubOdom.inputs:position"),
                    ("ComputeOdom.outputs:orientation", "PubOdom.inputs:orientation"),
                    ("ComputeOdom.outputs:linearVelocity", "PubOdom.inputs:linearVelocity"),
                    ("ComputeOdom.outputs:angularVelocity", "PubOdom.inputs:angularVelocity"),
                    ("SubTwist.outputs:execOut", "DiffCtrl.inputs:execIn"),
                    ("SubTwist.outputs:linearVelocity", "BreakLin.inputs:tuple"),
                    ("SubTwist.outputs:angularVelocity", "BreakAng.inputs:tuple"),
                    ("BreakLin.outputs:x", "DiffCtrl.inputs:linearVelocity"),
                    ("BreakAng.outputs:z", "DiffCtrl.inputs:angularVelocity"),
                    ("DiffCtrl.outputs:velocityCommand", "ArtCtrl.inputs:velocityCommand"),
                ],
            },
        )
        og.Controller.edit(
            {"graph_path": "/World/ROS2_Lidar", "evaluator_name": "execution"},
            {
                og.Controller.Keys.CREATE_NODES: [
                    ("OnTick", "omni.graph.action.OnPlaybackTick"),
                    ("LidarRP", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
                    ("PubScan", "isaacsim.ros2.bridge.ROS2RtxLidarHelper"),
                ],
                og.Controller.Keys.SET_VALUES: [
                    ("LidarRP.inputs:cameraPrim", [lidar_path]),
                    ("PubScan.inputs:topicName", "/nav2_test/scan"),
                    ("PubScan.inputs:frameId", "base_scan"),
                    ("PubScan.inputs:type", "laser_scan"),
                ],
                og.Controller.Keys.CONNECT: [
                    ("OnTick.outputs:tick", "LidarRP.inputs:execIn"),
                    ("LidarRP.outputs:execOut", "PubScan.inputs:execIn"),
                    ("LidarRP.outputs:renderProductPath", "PubScan.inputs:renderProductPath"),
                ],
            },
        )
        app.update()

        # External closed-loop Nav2-style reactive navigator over isolated rclpy context
        from rclpy.executors import SingleThreadedExecutor

        rcl_ctx = rclpy.context.Context()
        rcl_ctx.init(args=[])
        nav_node = rclpy.create_node("radeon_nav2_closed_loop_probe", context=rcl_ctx)
        executor = SingleThreadedExecutor(context=rcl_ctx)
        executor.add_node(nav_node)
        state = {
            "clock_msgs": 0,
            "odom_msgs": 0,
            "scan_msgs": 0,
            "x": 0.0,
            "y": 0.0,
            "yaw": 0.0,
            "start_xy": None,
            "initial_front_m": None,
            "min_front_seen_m": 99.0,
            "latest_front_m": 99.0,
            "cmd_sent": 0,
        }

        def _on_clock(_msg: Clock) -> None:
            state["clock_msgs"] += 1

        def _on_odom(msg: Odometry) -> None:
            state["odom_msgs"] += 1
            p = msg.pose.pose.position
            q = msg.pose.pose.orientation
            yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
            state["x"] = float(p.x)
            state["y"] = float(p.y)
            state["yaw"] = float(yaw)
            if state["start_xy"] is None:
                state["start_xy"] = (float(p.x), float(p.y))

        def _on_scan(msg: LaserScan) -> None:
            state["scan_msgs"] += 1
            ranges = np.asarray(msg.ranges, dtype=np.float32)
            n = ranges.size
            if n == 0:
                return
            angles = msg.angle_min + np.arange(n, dtype=np.float32) * msg.angle_increment
            # Front +/- 20 deg cone
            front_mask = (np.abs(angles) <= math.radians(20.0)) & np.isfinite(ranges) & (ranges >= msg.range_min) & (ranges <= msg.range_max)
            front_min = float(np.min(ranges[front_mask])) if np.any(front_mask) else float(msg.range_max)
            state["latest_front_m"] = front_min
            if state["initial_front_m"] is None:
                state["initial_front_m"] = front_min
            state["min_front_seen_m"] = min(state["min_front_seen_m"], front_min)

        nav_node.create_subscription(Clock, "/clock", _on_clock, 10)
        nav_node.create_subscription(Odometry, "/nav2_test/odom", _on_odom, 10)
        nav_node.create_subscription(LaserScan, "/nav2_test/scan", _on_scan, 10)
        pub_cmd = nav_node.create_publisher(Twist, "/nav2_test/cmd_vel", 10)

        from isaacsim.core.simulation_manager import SimulationManager

        SimulationManager.setup_simulation(dt=1.0 / 60.0)
        tl = omni.timeline.get_timeline_interface()
        tl.play()

        # Run 220 simulation ticks (~3.6s sim time): detect front wall via /scan, turn left (+Z), advance clear
        for step in range(220):
            app.update()
            executor.spin_once(timeout_sec=0.002)
            if step >= 10:
                cmd = Twist()
                if state["latest_front_m"] < 1.6:
                    # Wall ahead detected by Vulkan P17 LiDAR -> turn left cleanly away from wall
                    cmd.linear.x = 0.08
                    cmd.angular.z = 1.2
                else:
                    # Path clear -> advance smoothly
                    cmd.linear.x = 0.45
                    cmd.angular.z = 0.0
                pub_cmd.publish(cmd)
                state["cmd_sent"] += 1

        tl.stop()
        executor.shutdown()
        nav_node.destroy_node()
        rcl_ctx.try_shutdown()

        sx, sy = state["start_xy"] or (0.0, 0.0)
        travel_m = math.hypot(state["x"] - sx, state["y"] - sy)
        yaw_deg = math.degrees(state["yaw"])
        init_front = state["initial_front_m"]
        cleared_front = state["latest_front_m"]

        report.update(
            {
                "clock_msgs": state["clock_msgs"],
                "odom_msgs": state["odom_msgs"],
                "scan_msgs": state["scan_msgs"],
                "cmd_sent": state["cmd_sent"],
                "initial_front_wall_m": round(float(init_front), 3) if init_front is not None else None,
                "final_front_clear_m": round(float(cleared_front), 3),
                "min_front_seen_m": round(float(state["min_front_seen_m"]), 3),
                "final_xy": [round(state["x"], 3), round(state["y"], 3)],
                "travel_dist_m": round(travel_m, 3),
                "final_yaw_deg": round(yaw_deg, 2),
            }
        )
        report["nav2_closed_loop_pass"] = bool(
            state["clock_msgs"] > 20
            and state["odom_msgs"] > 20
            and state["scan_msgs"] >= 5
            and init_front is not None
            and 0.9 < float(init_front) < 1.5
            and float(cleared_front) > float(init_front) + 0.8
            and travel_m > 0.30
            and abs(yaw_deg) > 25.0
            and float(state["min_front_seen_m"]) > 0.35
        )
    except Exception as exc:
        report["error"] = repr(exc)
    finally:
        print("NAV2_CLOSED_LOOP_PROBE=" + json.dumps(report, sort_keys=True), flush=True)
        app.close()

    return 0 if report.get("nav2_closed_loop_pass") else 1


if __name__ == "__main__":
    sys.exit(main())
