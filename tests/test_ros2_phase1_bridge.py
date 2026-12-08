from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "phase1_bridge",
    ROOT / "extensions" / "isaac.radeon.ros2.cpu" / "isaac_radeon_ros2_cpu" / "phase1_bridge.py",
)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules["phase1_bridge"] = _MOD
_SPEC.loader.exec_module(_MOD)

JointTrajectoryRunner = _MOD.JointTrajectoryRunner
KinematicsTracker = _MOD.KinematicsTracker
TrajectoryPoint = _MOD.TrajectoryPoint
build_laserscan_local_dirs = _MOD.build_laserscan_local_dirs
build_pointcloud_local_dirs = _MOD.build_pointcloud_local_dirs
load_bridge_config = _MOD.load_bridge_config
pack_laserscan_ranges = _MOD.pack_laserscan_ranges
pack_pointcloud2_xyzi = _MOD.pack_pointcloud2_xyzi
twist_body_to_world_vel = _MOD.twist_body_to_world_vel


def test_load_yaml_bridge_config_and_namespace_rules() -> None:
    yaml_path = ROOT / "ros2" / "configs" / "nav2_isaac_ros_bridge.yaml"
    cfg = load_bridge_config(yaml_path, environ={})
    assert cfg.world_frame == "odom"
    assert cfg.base_frame == "base_link"
    assert cfg.lidar_frame == "lidar_link"
    assert cfg.scan_rays == 360
    assert cfg.points_rings == 16
    assert cfg.points_azimuths == 180
    assert cfg.lidar_offset_xyz == (0.0, 0.0, 0.35)
    assert cfg.topic("scan") == "/scan"
    assert cfg.topic("points") == "/points"

    # Namespace prefixes robot-scoped topics while keeping /clock, /tf, /tf_static global.
    cfg_ns = load_bridge_config(yaml_path, environ={"ISAAC_RADEON_ROS2_NAMESPACE": "carter1"})
    assert cfg_ns.topic("clock") == "/clock"
    assert cfg_ns.topic("tf") == "/tf"
    assert cfg_ns.topic("tf_static") == "/tf_static"
    assert cfg_ns.topic("scan") == "/carter1/scan"
    assert cfg_ns.topic("points") == "/carter1/points"
    assert cfg_ns.topic("cmd_vel") == "/carter1/cmd_vel"
    assert cfg_ns.topic("joint_command") == "/carter1/joint_command"


def test_load_json_bridge_config_and_env_override(tmp_path: Path) -> None:
    cfg_file = tmp_path / "bridge.json"
    cfg_file.write_text(
        json.dumps(
            {
                "frames": {"world_frame": "map", "base_frame": "chassis"},
                "lidar": {"scan_rays": 180, "hz": 15.0},
            }
        ),
        encoding="utf-8",
    )
    cfg = load_bridge_config(cfg_file, environ={"ISAAC_RADEON_ROS2_SCAN_RAYS": "720"})
    assert cfg.world_frame == "map"
    assert cfg.base_frame == "chassis"
    assert cfg.lidar_hz == 15.0
    assert cfg.scan_rays == 720  # env override wins over file


def test_kinematics_tracker_gravity_and_rotated_body_velocity() -> None:
    tracker = KinematicsTracker(gravity_world=(0.0, 0.0, -9.81))
    # Stationary upright -> specific force = +9.81 m/s^2 on +Z
    s0 = tracker.update(0.0, (0.0, 0.0, 0.5), (0.0, 0.0, 0.0, 1.0))
    ax, ay, az = s0["imu_linear_accel_body"]
    assert abs(ax) < 1e-6 and abs(ay) < 1e-6 and abs(az - 9.81) < 1e-6

    # Rotated +90 deg around Z: body +X points along world +Y.
    q90 = (0.0, 0.0, math.sin(math.pi / 4.0), math.cos(math.pi / 4.0))
    tracker.reset()
    tracker.update(0.0, (0.0, 0.0, 0.5), q90)
    s1 = tracker.update(0.5, (0.0, 1.0, 0.5), q90)  # +2.0 m/s along world +Y = body +X
    vx_b, vy_b, vz_b = s1["vel_body"]
    assert abs(vx_b - 2.0) < 1e-5
    assert abs(vy_b) < 1e-5
    assert abs(vz_b) < 1e-5

    # Body /cmd_vel (+1.5 m/s forward) at yaw=+90 deg -> world (0, +1.5, vz)
    v_w, w_w = twist_body_to_world_vel(1.5, 0.0, 0.4, q90, preserve_vz=-0.2)
    assert abs(v_w[0]) < 1e-5 and abs(v_w[1] - 1.5) < 1e-5 and abs(v_w[2] + 0.2) < 1e-5
    assert abs(w_w[2] - 0.4) < 1e-5


def test_vulkan_lidar_laserscan_and_pointcloud2_packers() -> None:
    dirs, inc = build_laserscan_local_dirs(360, -math.pi, math.pi)
    assert len(dirs) == 360
    assert abs(inc - (2.0 * math.pi / 360.0)) < 1e-9

    hits = [
        {"hit": True, "distance": 3.8},
        {"hit": False, "distance": 0.0},
        {"hit": True, "distance": 50.0},  # beyond range_max
    ]
    ranges = pack_laserscan_ranges(hits, meters_per_unit=1.0, range_min_m=0.2, range_max_m=30.0)
    assert abs(ranges[0] - 4.0) < 1e-6
    assert math.isinf(ranges[1])
    assert math.isinf(ranges[2])

    pdirs = build_pointcloud_local_dirs(rings=4, azimuths=8, elev_min_deg=-15.0, elev_max_deg=15.0)
    assert len(pdirs) == 32
    phits = [{"hit": (i % 2 == 0), "distance": 2.3} for i in range(32)]
    payload, count = pack_pointcloud2_xyzi(
        phits, pdirs, meters_per_unit=1.0, range_min_m=0.2, range_max_m=30.0
    )
    assert count == 16
    assert len(payload) == 16 * 16
    x, y, z, inten = struct.unpack_from("<ffff", payload, 0)
    assert abs(math.sqrt(x * x + y * y + z * z) - 2.5) < 1e-5
    assert inten == 1.0


def test_joint_trajectory_runner_interpolation() -> None:
    runner = JointTrajectoryRunner()
    ok = runner.load(
        ["j1", "j2"],
        [
            TrajectoryPoint(0.0, [0.0, 0.0]),
            TrajectoryPoint(1.0, [1.0, -2.0]),
        ],
        start_sim_s=10.0,
    )
    assert ok and runner.active
    sampled = runner.sample(10.25)
    assert sampled is not None
    names, pos = sampled
    assert names == ["j1", "j2"]
    assert abs(pos[0] - 0.25) < 1e-6 and abs(pos[1] + 0.5) < 1e-6

    end = runner.sample(11.5)
    assert end is not None
    assert abs(end[1][0] - 1.0) < 1e-6 and abs(end[1][1] + 2.0) < 1e-6
    assert not runner.active
