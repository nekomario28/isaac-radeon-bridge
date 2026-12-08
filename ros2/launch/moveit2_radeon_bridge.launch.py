# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Turnkey MoveIt 2 + FollowJointTrajectory bridge launch preset.

Usage:
    ros2 launch ros2/launch/moveit2_radeon_bridge.launch.py \\
        use_sim_time:=true \\
        action_name:=/arm_controller/follow_joint_trajectory \\
        moveit_config_package:=panda_moveit_config
"""

from __future__ import annotations

import os
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
FJT_BRIDGE_SCRIPT = REPO_ROOT / "ros2" / "nodes" / "follow_joint_trajectory_bridge.py"


def describe_launch_plan() -> dict[str, object]:
    """Return static launch contract metadata for inspection & unit testing."""
    return {
        "name": "moveit2_radeon_bridge",
        "use_sim_time_default": True,
        "bridge_script": str(FJT_BRIDGE_SCRIPT),
        "default_action_name": "/arm_controller/follow_joint_trajectory",
        "expected_topics": [
            "/joint_states",
            "joint_command",
            "/joint_trajectory",
            "/moveit/joint_trajectory",
            "/follow_joint_trajectory/status",
        ],
    }


def _find_pkg_share(package_name: str) -> str | None:
    try:
        from ament_index_python.packages import get_package_share_directory  # type: ignore

        return str(get_package_share_directory(package_name))
    except Exception:
        return None


def generate_launch_description():  # type: ignore[no-untyped-def]
    from launch import LaunchDescription  # type: ignore
    from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, LogInfo, OpaqueFunction  # type: ignore
    from launch.launch_description_sources import PythonLaunchDescriptionSource  # type: ignore
    from launch.substitutions import LaunchConfiguration  # type: ignore

    use_sim_time = LaunchConfiguration("use_sim_time")
    action_name = LaunchConfiguration("action_name")
    joint_command_topic = LaunchConfiguration("joint_command_topic")
    joint_states_topic = LaunchConfiguration("joint_states_topic")
    rate_hz = LaunchConfiguration("rate_hz")
    moveit_config_package = LaunchConfiguration("moveit_config_package")
    enable_move_group = LaunchConfiguration("enable_move_group")

    def _maybe_include_move_group(context):  # type: ignore[no-untyped-def]
        if str(enable_move_group.perform(context)).lower() not in ("1", "true", "yes"):
            return []
        pkg = str(moveit_config_package.perform(context)).strip()
        if not pkg:
            return []
        share = _find_pkg_share(pkg)
        if share is None:
            return [
                LogInfo(
                    msg=f"MoveIt 2 package '{pkg}' not installed; running FollowJointTrajectory bridge standalone."
                )
            ]
        launch_path = os.path.join(share, "launch", "move_group.launch.py")
        if not os.path.isfile(launch_path):
            return [LogInfo(msg=f"'{launch_path}' not found; skipping move_group include.")]
        return [
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(launch_path),
                launch_arguments={"use_sim_time": use_sim_time}.items(),
            )
        ]

    return LaunchDescription(
        [
            DeclareLaunchArgument("use_sim_time", default_value="true"),
            DeclareLaunchArgument("action_name", default_value="/arm_controller/follow_joint_trajectory"),
            DeclareLaunchArgument("joint_command_topic", default_value="joint_command"),
            DeclareLaunchArgument("joint_states_topic", default_value="/joint_states"),
            DeclareLaunchArgument("rate_hz", default_value="50.0"),
            DeclareLaunchArgument("moveit_config_package", default_value=""),
            DeclareLaunchArgument("enable_move_group", default_value="true"),
            ExecuteProcess(
                cmd=[
                    sys.executable,
                    str(FJT_BRIDGE_SCRIPT),
                    "--action-name",
                    action_name,
                    "--joint-command-topic",
                    joint_command_topic,
                    "--joint-states-topic",
                    joint_states_topic,
                    "--rate-hz",
                    rate_hz,
                ],
                output="screen",
            ),
            OpaqueFunction(function=_maybe_include_move_group),
        ]
    )
