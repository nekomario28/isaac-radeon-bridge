# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Turnkey Nav2 + slam_toolbox + Radeon Perception launch preset.

Usage (in a ROS 2 Humble/Jazzy/Lyrical shell alongside run-isaac-radeon.sh --with-ros2):
    ros2 launch ros2/launch/nav2_radeon_bridge.launch.py \\
        use_sim_time:=true enable_slam:=true enable_nav2:=true enable_perception:=true
"""

from __future__ import annotations

import os
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BRIDGE_CONFIG = REPO_ROOT / "ros2" / "configs" / "nav2_isaac_ros_bridge.yaml"
PERCEPTION_NODE_SCRIPT = REPO_ROOT / "ros2" / "nodes" / "radeon_perception_node.py"


def describe_launch_plan() -> dict[str, object]:
    """Return static launch contract metadata for inspection & unit testing."""
    return {
        "name": "nav2_radeon_bridge",
        "use_sim_time_default": True,
        "bridge_config": str(DEFAULT_BRIDGE_CONFIG),
        "perception_node": str(PERCEPTION_NODE_SCRIPT),
        "expected_topics": [
            "/clock",
            "/tf",
            "/tf_static",
            "/odom",
            "/cmd_vel",
            "/scan",
            "/points",
            "/imu/data",
            "/detections_2d",
            "/obstacle_markers",
        ],
        "optional_packages": ["slam_toolbox", "nav2_bringup"],
    }


def _find_pkg_share(package_name: str) -> str | None:
    try:
        from ament_index_python.packages import get_package_share_directory  # type: ignore

        return str(get_package_share_directory(package_name))
    except Exception:
        return None


def generate_launch_description():  # type: ignore[no-untyped-def]
    from launch import LaunchDescription  # type: ignore
    from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, LogInfo  # type: ignore
    from launch.conditions import IfCondition  # type: ignore
    from launch.launch_description_sources import PythonLaunchDescriptionSource  # type: ignore
    from launch.substitutions import LaunchConfiguration  # type: ignore

    use_sim_time = LaunchConfiguration("use_sim_time")
    enable_slam = LaunchConfiguration("enable_slam")
    enable_nav2 = LaunchConfiguration("enable_nav2")
    enable_perception = LaunchConfiguration("enable_perception")
    nav2_params_file = LaunchConfiguration("nav2_params_file")
    slam_params_file = LaunchConfiguration("slam_params_file")

    actions: list[object] = [
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        DeclareLaunchArgument("enable_slam", default_value="true"),
        DeclareLaunchArgument("enable_nav2", default_value="true"),
        DeclareLaunchArgument("enable_perception", default_value="true"),
        DeclareLaunchArgument("nav2_params_file", default_value=""),
        DeclareLaunchArgument("slam_params_file", default_value=""),
        LogInfo(
            msg=(
                "Launching isaac-radeon-bridge Nav2 stack "
                f"(bridge config: {DEFAULT_BRIDGE_CONFIG})"
            )
        ),
        ExecuteProcess(
            condition=IfCondition(enable_perception),
            cmd=[
                sys.executable,
                str(PERCEPTION_NODE_SCRIPT),
                "--points-topic",
                "/points",
                "--detections-topic",
                "/detections_2d",
                "--markers-topic",
                "/obstacle_markers",
            ],
            output="screen",
        ),
    ]

    slam_share = _find_pkg_share("slam_toolbox")
    if slam_share is not None:
        slam_launch = os.path.join(slam_share, "launch", "online_async_launch.py")
        if os.path.isfile(slam_launch):
            actions.append(
                IncludeLaunchDescription(
                    PythonLaunchDescriptionSource(slam_launch),
                    condition=IfCondition(enable_slam),
                    launch_arguments={
                        "use_sim_time": use_sim_time,
                        "slam_params_file": slam_params_file,
                    }.items(),
                )
            )
    else:
        actions.append(
            LogInfo(
                condition=IfCondition(enable_slam),
                msg="slam_toolbox package not found in ROS 2 environment; skipping SLAM launch.",
            )
        )

    nav2_share = _find_pkg_share("nav2_bringup")
    if nav2_share is not None:
        nav2_launch = os.path.join(nav2_share, "launch", "navigation_launch.py")
        if os.path.isfile(nav2_launch):
            actions.append(
                IncludeLaunchDescription(
                    PythonLaunchDescriptionSource(nav2_launch),
                    condition=IfCondition(enable_nav2),
                    launch_arguments={
                        "use_sim_time": use_sim_time,
                        "params_file": nav2_params_file,
                    }.items(),
                )
            )
    else:
        actions.append(
            LogInfo(
                condition=IfCondition(enable_nav2),
                msg="nav2_bringup package not found in ROS 2 environment; skipping Nav2 launch.",
            )
        )

    return LaunchDescription(actions)
