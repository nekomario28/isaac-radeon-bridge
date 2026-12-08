#!/usr/bin/env python3
"""MoveIt 2 FollowJointTrajectory adapter for isaac-radeon-bridge.

Bridges MoveIt 2 trajectory execution to Isaac Sim's Radeon ROS 2 bridge:
  - Exposes `control_msgs/action/FollowJointTrajectory` action server when
    `control_msgs` is installed in the ROS 2 environment (standard MoveIt 2).
  - Always exposes topic-based fallback (`trajectory_msgs/JointTrajectory` on
    `--input-trajectory-topic` -> interpolated `sensor_msgs/JointState` on
    `joint_command` + `/joint_trajectory` passthrough + JSON status topic),
    so it also runs in Isaac Sim's bundled Humble `rclpy`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
import time
from typing import Any


@dataclass(frozen=True)
class TrajectoryWaypoint:
    time_from_start_s: float
    positions: tuple[float, ...]
    velocities: tuple[float, ...] = ()


@dataclass
class ActiveTrajectory:
    joint_names: tuple[str, ...]
    waypoints: tuple[TrajectoryWaypoint, ...]
    start_time_s: float
    goal_tolerance_rad: float = 0.02
    finished: bool = False
    canceled: bool = False
    last_command_positions: tuple[float, ...] = field(default_factory=tuple)


class TrajectoryExecutor:
    """Deterministic piecewise-linear joint trajectory interpolator & tracker."""

    def __init__(self, default_tolerance_rad: float = 0.02) -> None:
        self.default_tolerance_rad = max(1e-4, float(default_tolerance_rad))
        self.active: ActiveTrajectory | None = None

    def start(
        self,
        joint_names: list[str] | tuple[str, ...],
        waypoints: list[TrajectoryWaypoint] | tuple[TrajectoryWaypoint, ...],
        now_s: float,
        goal_tolerance_rad: float | None = None,
    ) -> ActiveTrajectory:
        if not joint_names:
            raise ValueError("joint_names must not be empty")
        if not waypoints:
            raise ValueError("waypoints must not be empty")
        n_joints = len(joint_names)
        ordered = tuple(sorted(waypoints, key=lambda w: w.time_from_start_s))
        for wp in ordered:
            if len(wp.positions) != n_joints:
                raise ValueError(
                    f"waypoint position count {len(wp.positions)} != joint count {n_joints}"
                )
            if wp.time_from_start_s < 0.0 or not math.isfinite(wp.time_from_start_s):
                raise ValueError("waypoint time_from_start_s must be finite and >= 0")

        traj = ActiveTrajectory(
            joint_names=tuple(joint_names),
            waypoints=ordered,
            start_time_s=float(now_s),
            goal_tolerance_rad=(
                self.default_tolerance_rad
                if goal_tolerance_rad is None
                else max(1e-4, float(goal_tolerance_rad))
            ),
            last_command_positions=ordered[0].positions,
        )
        self.active = traj
        return traj

    def cancel(self) -> None:
        if self.active is not None:
            self.active.canceled = True
            self.active.finished = True

    def sample(
        self,
        now_s: float,
        actual_positions: dict[str, float] | None = None,
    ) -> dict[str, Any] | None:
        traj = self.active
        if traj is None or traj.finished:
            return None

        elapsed = max(0.0, float(now_s) - traj.start_time_s)
        wps = traj.waypoints
        end_t = wps[-1].time_from_start_s

        if len(wps) == 1 or elapsed >= end_t:
            desired = wps[-1].positions
            reached_time = True
        elif elapsed <= wps[0].time_from_start_s:
            desired = wps[0].positions
            reached_time = False
        else:
            desired = wps[-1].positions
            reached_time = False
            for idx in range(len(wps) - 1):
                w0 = wps[idx]
                w1 = wps[idx + 1]
                if w0.time_from_start_s <= elapsed <= w1.time_from_start_s:
                    dt = max(1e-9, w1.time_from_start_s - w0.time_from_start_s)
                    alpha = min(1.0, max(0.0, (elapsed - w0.time_from_start_s) / dt))
                    desired = tuple(
                        p0 + alpha * (p1 - p0)
                        for p0, p1 in zip(w0.positions, w1.positions)
                    )
                    break

        traj.last_command_positions = desired
        errors: list[float] = []
        actual_vec: list[float] = []
        for name, target in zip(traj.joint_names, desired):
            act = target if actual_positions is None or name not in actual_positions else float(actual_positions[name])
            actual_vec.append(act)
            errors.append(target - act)

        max_abs_err = max((abs(e) for e in errors), default=0.0)
        within_tol = max_abs_err <= traj.goal_tolerance_rad
        done = reached_time and (within_tol or elapsed >= end_t + 0.5)
        if done:
            traj.finished = True

        progress = 1.0 if end_t <= 1e-9 else min(1.0, elapsed / end_t)
        return {
            "joint_names": list(traj.joint_names),
            "desired_positions": list(desired),
            "actual_positions": actual_vec,
            "errors": errors,
            "max_abs_error": max_abs_err,
            "elapsed_s": elapsed,
            "duration_s": end_t,
            "progress": progress,
            "done": done,
            "within_tolerance": within_tol,
        }


def _duration_to_sec(dur: Any) -> float:
    return float(getattr(dur, "sec", 0)) + float(getattr(dur, "nanosec", 0)) * 1e-9


def run_node(args: argparse.Namespace) -> int:
    import rclpy  # type: ignore
    from rclpy.node import Node  # type: ignore
    from sensor_msgs.msg import JointState  # type: ignore
    from std_msgs.msg import String  # type: ignore
    from trajectory_msgs.msg import JointTrajectory  # type: ignore

    follow_action_cls = None
    try:
        from control_msgs.action import FollowJointTrajectory  # type: ignore
        from rclpy.action import ActionServer, CancelResponse, GoalResponse  # type: ignore

        follow_action_cls = FollowJointTrajectory
    except Exception:
        ActionServer = None  # type: ignore
        CancelResponse = None  # type: ignore
        GoalResponse = None  # type: ignore

    class FollowJointTrajectoryBridgeNode(Node):
        def __init__(self) -> None:
            super().__init__("isaac_radeon_follow_joint_trajectory_bridge")
            self._executor = TrajectoryExecutor(default_tolerance_rad=args.goal_tolerance)
            self._latest_joint_pos: dict[str, float] = {}
            self._joint_cmd_pub = self.create_publisher(JointState, args.joint_command_topic, 10)
            self._traj_fwd_pub = self.create_publisher(JointTrajectory, args.output_trajectory_topic, 10)
            self._status_pub = self.create_publisher(String, args.status_topic, 10)
            self.create_subscription(JointState, args.joint_states_topic, self._on_joint_states, 10)
            self.create_subscription(
                JointTrajectory, args.input_trajectory_topic, self._on_topic_trajectory, 10
            )
            self.create_timer(1.0 / max(1.0, float(args.rate_hz)), self._on_timer)

            self._action_server = None
            if follow_action_cls is not None and ActionServer is not None:
                self._action_server = ActionServer(
                    self,
                    follow_action_cls,
                    args.action_name,
                    execute_callback=self._execute_action_goal,
                    goal_callback=lambda _req: GoalResponse.ACCEPT,
                    cancel_callback=self._on_cancel_goal,
                )
                self.get_logger().info(
                    f"FollowJointTrajectory action server ready on {args.action_name}"
                )
            else:
                self.get_logger().info(
                    "control_msgs not installed; running in JointTrajectory topic bridge mode "
                    f"({args.input_trajectory_topic} -> {args.joint_command_topic})"
                )

        def _now_s(self) -> float:
            return self.get_clock().now().nanoseconds * 1e-9

        def _on_joint_states(self, msg: Any) -> None:
            for name, pos in zip(msg.name, msg.position):
                self._latest_joint_pos[str(name)] = float(pos)

        def _publish_command(self, joint_names: list[str], positions: list[float]) -> None:
            cmd = JointState()
            cmd.header.stamp = self.get_clock().now().to_msg()
            cmd.name = list(joint_names)
            cmd.position = [float(p) for p in positions]
            self._joint_cmd_pub.publish(cmd)

        def _publish_status(self, payload: dict[str, Any]) -> None:
            msg = String()
            msg.data = json.dumps(payload, separators=(",", ":"))
            self._status_pub.publish(msg)

        def _start_from_ros_trajectory(self, traj_msg: Any) -> None:
            wps = [
                TrajectoryWaypoint(
                    time_from_start_s=_duration_to_sec(pt.time_from_start),
                    positions=tuple(float(x) for x in pt.positions),
                    velocities=tuple(float(x) for x in pt.velocities),
                )
                for pt in traj_msg.points
            ]
            self._executor.start(list(traj_msg.joint_names), wps, self._now_s())
            self._traj_fwd_pub.publish(traj_msg)

        def _on_topic_trajectory(self, msg: Any) -> None:
            try:
                self._start_from_ros_trajectory(msg)
            except ValueError as exc:
                self.get_logger().warning(f"Rejected JointTrajectory: {exc}")

        def _on_timer(self) -> None:
            step = self._executor.sample(self._now_s(), self._latest_joint_pos)
            if step is None:
                return
            self._publish_command(step["joint_names"], step["desired_positions"])
            self._publish_status(step)

        def _on_cancel_goal(self, _goal_handle: Any) -> Any:
            self._executor.cancel()
            return CancelResponse.ACCEPT

        def _execute_action_goal(self, goal_handle: Any) -> Any:
            result = follow_action_cls.Result()
            try:
                self._start_from_ros_trajectory(goal_handle.request.trajectory)
            except ValueError as exc:
                result.error_code = follow_action_cls.Result.INVALID_GOAL
                result.error_string = str(exc)
                goal_handle.abort()
                return result

            period = 1.0 / max(1.0, float(args.rate_hz))
            while rclpy.ok():
                if goal_handle.is_cancel_requested:
                    self._executor.cancel()
                    goal_handle.canceled()
                    result.error_code = follow_action_cls.Result.SUCCESSFUL
                    return result
                step = self._executor.sample(self._now_s(), self._latest_joint_pos)
                if step is None:
                    break
                self._publish_command(step["joint_names"], step["desired_positions"])
                fb = follow_action_cls.Feedback()
                fb.header.stamp = self.get_clock().now().to_msg()
                fb.joint_names = step["joint_names"]
                fb.desired.positions = step["desired_positions"]
                fb.actual.positions = step["actual_positions"]
                fb.error.positions = step["errors"]
                goal_handle.publish_feedback(fb)
                if step["done"]:
                    break
                time.sleep(period)

            goal_handle.succeed()
            result.error_code = follow_action_cls.Result.SUCCESSFUL
            return result

    rclpy.init()
    node = FollowJointTrajectoryBridgeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MoveIt 2 FollowJointTrajectory bridge for isaac-radeon-bridge.")
    p.add_argument("--action-name", default="/arm_controller/follow_joint_trajectory")
    p.add_argument("--input-trajectory-topic", default="/moveit/joint_trajectory")
    p.add_argument("--output-trajectory-topic", default="/joint_trajectory")
    p.add_argument("--joint-command-topic", default="joint_command")
    p.add_argument("--joint-states-topic", default="/joint_states")
    p.add_argument("--status-topic", default="/follow_joint_trajectory/status")
    p.add_argument("--rate-hz", type=float, default=50.0)
    p.add_argument("--goal-tolerance", type=float, default=0.02)
    return p.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run_node(parse_args()))
