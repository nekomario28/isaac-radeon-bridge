"""Pure-Python Phase 1 ROS 2 ecosystem helpers for isaac.radeon.ros2.cpu.

Provides offline-testable configuration loading (YAML/JSON + env overrides),
quaternion & rigid-body kinematics for /tf, /odom, /imu/data, and /cmd_vel,
hardware Vulkan ray-query generators/packers for /scan (LaserScan) and
/points (PointCloud2), and JointTrajectory waypoint interpolation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import struct
from typing import Any


Vec3 = tuple[float, float, float]
QuatXYZW = tuple[float, float, float, float]


@dataclass
class BridgeConfig:
    namespace: str = ""
    world_frame: str = "odom"
    base_frame: str = "base_link"
    lidar_frame: str = "lidar_link"
    imu_frame: str = "imu_link"
    stereo_left_frame: str = "camera_left_optical"
    stereo_right_frame: str = "camera_right_optical"
    base_prim: str = ""
    lidar_prim: str = ""
    imu_prim: str = ""
    lidar_offset_xyz: Vec3 = (0.0, 0.0, 0.35)
    imu_offset_xyz: Vec3 = (0.0, 0.0, 0.15)
    stereo_offset_xyz: Vec3 = (0.25, 0.0, 0.30)
    topics: dict[str, str] = field(
        default_factory=lambda: {
            "clock": "/clock",
            "tf": "/tf",
            "tf_static": "/tf_static",
            "odom": "/odom",
            "cmd_vel": "/cmd_vel",
            "scan": "/scan",
            "points": "/points",
            "imu": "/imu/data",
            "joint_states": "/joint_states",
            "joint_command": "joint_command",
            "joint_trajectory": "/joint_trajectory",
            "camera_rgb": "/camera/image_raw",
            "camera_compressed": "/camera/image/compressed",
            "camera_info": "/camera/camera_info",
            "depth": "/camera/depth/image_raw",
            "depth_info": "/camera/depth/camera_info",
            "stereo_left_image": "/left/image_raw",
            "stereo_left_info": "/left/camera_info",
            "stereo_right_image": "/right/image_raw",
            "stereo_right_info": "/right/camera_info",
        }
    )
    lidar_hz: float = 10.0
    scan_rays: int = 360
    angle_min_rad: float = -math.pi
    angle_max_rad: float = math.pi
    points_rings: int = 16
    points_azimuths: int = 180
    elev_min_deg: float = -15.0
    elev_max_deg: float = 15.0
    range_min_m: float = 0.2
    range_max_m: float = 30.0
    stereo_hz: float = 10.0
    stereo_width: int = 160
    stereo_height: int = 120
    stereo_hfov_deg: float = 90.0
    stereo_baseline_m: float = 0.12
    stereo_max_range_m: float = 30.0
    tf_hz: float = 20.0
    publish_static_tf: bool = True
    cmd_vel_timeout_s: float = 0.5

    def topic(self, key: str) -> str:
        raw = self.topics[key]
        ns = self.namespace.strip("/")
        if not ns or key in ("clock", "tf", "tf_static"):
            return raw
        if raw.startswith("/"):
            return f"/{ns}{raw}"
        return f"/{ns}/{raw}"


def _parse_scalar(val: str) -> Any:
    s = val.strip()
    if not s:
        return ""
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none", "~"):
        return None
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part) for part in inner.split(",")]
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        return s


def parse_simple_yaml(text: str) -> dict[str, Any]:
    """Parse flat and 2-level nested YAML mappings without requiring PyYAML."""
    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(text)
        return loaded if isinstance(loaded, dict) else {}
    except Exception:
        pass

    root: dict[str, Any] = {}
    section: dict[str, Any] | None = None
    for raw_line in text.splitlines():
        # Strip comments outside quotes.
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        if ":" not in stripped:
            continue
        key, rest = stripped.split(":", 1)
        key = key.strip()
        rest = rest.strip()
        if indent == 0:
            if rest == "":
                section = {}
                root[key] = section
            else:
                section = None
                root[key] = _parse_scalar(rest)
        elif section is not None:
            section[key] = _parse_scalar(rest)
    return root


def _vec3(val: Any, fallback: Vec3) -> Vec3:
    if isinstance(val, (list, tuple)) and len(val) == 3:
        try:
            out = (float(val[0]), float(val[1]), float(val[2]))
            if all(math.isfinite(x) for x in out):
                return out
        except (TypeError, ValueError):
            pass
    return fallback


def load_bridge_config(
    config_path: str | Path | None = None,
    environ: dict[str, str] | None = None,
) -> BridgeConfig:
    env = os.environ if environ is None else environ
    cfg = BridgeConfig()
    path_str = str(config_path) if config_path is not None else env.get("ISAAC_RADEON_ROS2_CONFIG", "").strip()
    data: dict[str, Any] = {}
    if path_str:
        p = Path(path_str)
        if p.is_file():
            raw = p.read_text(encoding="utf-8")
            if p.suffix.lower() == ".json":
                loaded = json.loads(raw)
                data = loaded if isinstance(loaded, dict) else {}
            else:
                data = parse_simple_yaml(raw)

    if isinstance(data.get("namespace"), str):
        cfg.namespace = data["namespace"]

    frames = data.get("frames")
    if isinstance(frames, dict):
        for attr in (
            "world_frame",
            "base_frame",
            "lidar_frame",
            "imu_frame",
            "stereo_left_frame",
            "stereo_right_frame",
        ):
            if isinstance(frames.get(attr), str) and frames[attr]:
                setattr(cfg, attr, frames[attr])

    prims = data.get("prims")
    if isinstance(prims, dict):
        for attr in ("base_prim", "lidar_prim", "imu_prim"):
            if isinstance(prims.get(attr), str):
                setattr(cfg, attr, prims[attr])
        cfg.lidar_offset_xyz = _vec3(prims.get("lidar_offset_xyz"), cfg.lidar_offset_xyz)
        cfg.imu_offset_xyz = _vec3(prims.get("imu_offset_xyz"), cfg.imu_offset_xyz)
        cfg.stereo_offset_xyz = _vec3(prims.get("stereo_offset_xyz"), cfg.stereo_offset_xyz)

    topics = data.get("topics")
    if isinstance(topics, dict):
        for k, v in topics.items():
            if k in cfg.topics and isinstance(v, str) and v:
                cfg.topics[k] = v

    lidar = data.get("lidar")
    if isinstance(lidar, dict):
        if "hz" in lidar:
            cfg.lidar_hz = max(0.5, float(lidar["hz"]))
        if "scan_rays" in lidar:
            cfg.scan_rays = max(8, int(lidar["scan_rays"]))
        if "angle_min_rad" in lidar:
            cfg.angle_min_rad = float(lidar["angle_min_rad"])
        if "angle_max_rad" in lidar:
            cfg.angle_max_rad = float(lidar["angle_max_rad"])
        if "points_rings" in lidar:
            cfg.points_rings = max(1, int(lidar["points_rings"]))
        if "points_azimuths" in lidar:
            cfg.points_azimuths = max(8, int(lidar["points_azimuths"]))
        if "elev_min_deg" in lidar:
            cfg.elev_min_deg = float(lidar["elev_min_deg"])
        if "elev_max_deg" in lidar:
            cfg.elev_max_deg = float(lidar["elev_max_deg"])
        if "range_min_m" in lidar:
            cfg.range_min_m = max(0.01, float(lidar["range_min_m"]))
        if "range_max_m" in lidar:
            cfg.range_max_m = max(cfg.range_min_m + 0.1, float(lidar["range_max_m"]))

    stereo_cfg = data.get("stereo")
    if isinstance(stereo_cfg, dict):
        if "hz" in stereo_cfg:
            cfg.stereo_hz = max(0.5, float(stereo_cfg["hz"]))
        if "width" in stereo_cfg:
            cfg.stereo_width = max(16, int(stereo_cfg["width"]))
        if "height" in stereo_cfg:
            cfg.stereo_height = max(16, int(stereo_cfg["height"]))
        if "hfov_deg" in stereo_cfg:
            cfg.stereo_hfov_deg = max(20.0, min(150.0, float(stereo_cfg["hfov_deg"])))
        if "baseline_m" in stereo_cfg:
            cfg.stereo_baseline_m = max(0.01, float(stereo_cfg["baseline_m"]))
        if "max_range_m" in stereo_cfg:
            cfg.stereo_max_range_m = max(1.0, float(stereo_cfg["max_range_m"]))

    tf_cfg = data.get("tf")
    if isinstance(tf_cfg, dict):
        if "hz" in tf_cfg:
            cfg.tf_hz = max(1.0, float(tf_cfg["hz"]))
        if "publish_static" in tf_cfg:
            cfg.publish_static_tf = bool(tf_cfg["publish_static"])

    cmd_cfg = data.get("cmd_vel")
    if isinstance(cmd_cfg, dict) and "timeout_s" in cmd_cfg:
        cfg.cmd_vel_timeout_s = max(0.05, float(cmd_cfg["timeout_s"]))

    # Explicit environment variable overrides (always win over config file).
    if env.get("ISAAC_RADEON_ROS2_NAMESPACE"):
        cfg.namespace = env["ISAAC_RADEON_ROS2_NAMESPACE"]
    if env.get("ISAAC_RADEON_ROS2_BASE_PRIM"):
        cfg.base_prim = env["ISAAC_RADEON_ROS2_BASE_PRIM"]
    if env.get("ISAAC_RADEON_ROS2_LIDAR_PRIM"):
        cfg.lidar_prim = env["ISAAC_RADEON_ROS2_LIDAR_PRIM"]
    if env.get("ISAAC_RADEON_ROS2_IMU_PRIM"):
        cfg.imu_prim = env["ISAAC_RADEON_ROS2_IMU_PRIM"]
    if env.get("ISAAC_RADEON_ROS2_LIDAR_HZ"):
        cfg.lidar_hz = max(0.5, float(env["ISAAC_RADEON_ROS2_LIDAR_HZ"]))
    if env.get("ISAAC_RADEON_ROS2_SCAN_RAYS"):
        cfg.scan_rays = max(8, int(env["ISAAC_RADEON_ROS2_SCAN_RAYS"]))
    if env.get("ISAAC_RADEON_ROS2_POINTS_RINGS"):
        cfg.points_rings = max(1, int(env["ISAAC_RADEON_ROS2_POINTS_RINGS"]))
    if env.get("ISAAC_RADEON_ROS2_POINTS_AZIMUTHS"):
        cfg.points_azimuths = max(8, int(env["ISAAC_RADEON_ROS2_POINTS_AZIMUTHS"]))
    if env.get("ISAAC_RADEON_ROS2_TF_HZ"):
        cfg.tf_hz = max(1.0, float(env["ISAAC_RADEON_ROS2_TF_HZ"]))

    return cfg


# --- Quaternion & Rigid-Body Kinematics (REP-103) ---

def quat_normalize(q: QuatXYZW) -> QuatXYZW:
    x, y, z, w = q
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12 or not math.isfinite(n):
        return (0.0, 0.0, 0.0, 1.0)
    inv = 1.0 / n
    return (x * inv, y * inv, z * inv, w * inv)


def quat_conjugate(q: QuatXYZW) -> QuatXYZW:
    return (-q[0], -q[1], -q[2], q[3])


def quat_mul(a: QuatXYZW, b: QuatXYZW) -> QuatXYZW:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def quat_rotate(q: QuatXYZW, v: Vec3) -> Vec3:
    qx, qy, qz, qw = quat_normalize(q)
    vx, vy, vz = v
    # v' = v + 2*q_xyz x (q_xyz x v + qw * v)
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return (
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx),
    )


def quat_rotate_inv(q: QuatXYZW, v: Vec3) -> Vec3:
    return quat_rotate(quat_conjugate(q), v)


def angular_velocity_body(q_prev: QuatXYZW, q_curr: QuatXYZW, dt: float) -> Vec3:
    """Compute body-frame angular velocity (rad/s) from consecutive world orientations."""
    if dt <= 1e-9 or not math.isfinite(dt):
        return (0.0, 0.0, 0.0)
    dq = quat_mul(quat_conjugate(quat_normalize(q_prev)), quat_normalize(q_curr))
    x, y, z, w = quat_normalize(dq)
    if w < 0.0:
        x, y, z, w = -x, -y, -z, -w
    sin_half = math.sqrt(x * x + y * y + z * z)
    if sin_half < 1e-10:
        return (0.0, 0.0, 0.0)
    angle = 2.0 * math.atan2(sin_half, w)
    scale = angle / (dt * sin_half)
    return (x * scale, y * scale, z * scale)


class KinematicsTracker:
    """Tracks pose history to produce consistent Odometry twist and IMU specific force."""

    def __init__(self, gravity_world: Vec3 = (0.0, 0.0, -9.81)) -> None:
        self.gravity_world = gravity_world
        self._prev_t: float | None = None
        self._prev_pos: Vec3 | None = None
        self._prev_quat: QuatXYZW | None = None
        self._prev_vel_world: Vec3 | None = None

    def reset(self) -> None:
        self._prev_t = None
        self._prev_pos = None
        self._prev_quat = None
        self._prev_vel_world = None

    def update(self, sim_time_s: float, pos_world: Vec3, quat_world: QuatXYZW) -> dict[str, Vec3 | QuatXYZW]:
        q = quat_normalize(quat_world)
        vel_world: Vec3 = (0.0, 0.0, 0.0)
        acc_world: Vec3 = (0.0, 0.0, 0.0)
        omega_body: Vec3 = (0.0, 0.0, 0.0)

        if self._prev_t is not None and self._prev_pos is not None and self._prev_quat is not None:
            dt = sim_time_s - self._prev_t
            if dt > 1e-6 and math.isfinite(dt):
                vel_world = (
                    (pos_world[0] - self._prev_pos[0]) / dt,
                    (pos_world[1] - self._prev_pos[1]) / dt,
                    (pos_world[2] - self._prev_pos[2]) / dt,
                )
                omega_body = angular_velocity_body(self._prev_quat, q, dt)
                if self._prev_vel_world is not None:
                    acc_world = (
                        (vel_world[0] - self._prev_vel_world[0]) / dt,
                        (vel_world[1] - self._prev_vel_world[1]) / dt,
                        (vel_world[2] - self._prev_vel_world[2]) / dt,
                    )

        vel_body = quat_rotate_inv(q, vel_world)
        # Accelerometer measures proper acceleration (a_world - g_world) in sensor frame.
        # When stationary upright with g=(0,0,-9.81), this reads (0,0,+9.81) m/s^2.
        specific_world = (
            acc_world[0] - self.gravity_world[0],
            acc_world[1] - self.gravity_world[1],
            acc_world[2] - self.gravity_world[2],
        )
        specific_body = quat_rotate_inv(q, specific_world)

        self._prev_t = sim_time_s
        self._prev_pos = pos_world
        self._prev_quat = q
        self._prev_vel_world = vel_world

        return {
            "pos_world": pos_world,
            "quat_world": q,
            "vel_world": vel_world,
            "vel_body": vel_body,
            "omega_body": omega_body,
            "imu_linear_accel_body": specific_body,
        }


def twist_body_to_world_vel(
    linear_x: float,
    linear_y: float,
    angular_z: float,
    base_quat: QuatXYZW,
    preserve_vz: float = 0.0,
) -> tuple[Vec3, Vec3]:
    """Convert ROS body-frame /cmd_vel Twist into world linear vel (m/s) & angular vel (rad/s)."""
    v_w = quat_rotate(base_quat, (linear_x, linear_y, 0.0))
    w_w = quat_rotate(base_quat, (0.0, 0.0, angular_z))
    return ((v_w[0], v_w[1], preserve_vz), w_w)


# --- Hardware Vulkan Ray-Query LiDAR Builders (/scan & /points) ---

def build_laserscan_local_dirs(
    num_rays: int,
    angle_min_rad: float,
    angle_max_rad: float,
) -> tuple[list[Vec3], float]:
    n = max(2, int(num_rays))
    span = angle_max_rad - angle_min_rad
    # For a full 2*pi sweep, avoid duplicating the wrap-around ray at +pi == -pi.
    if abs(abs(span) - 2.0 * math.pi) < 1e-4:
        inc = span / n
    else:
        inc = span / (n - 1)
    dirs = []
    for i in range(n):
        ang = angle_min_rad + i * inc
        dirs.append((math.cos(ang), math.sin(ang), 0.0))
    return dirs, inc


def build_pointcloud_local_dirs(
    rings: int,
    azimuths: int,
    elev_min_deg: float,
    elev_max_deg: float,
) -> list[Vec3]:
    r_cnt = max(1, int(rings))
    a_cnt = max(4, int(azimuths))
    dirs: list[Vec3] = []
    for r in range(r_cnt):
        if r_cnt == 1:
            elev_deg = 0.5 * (elev_min_deg + elev_max_deg)
        else:
            elev_deg = elev_min_deg + (elev_max_deg - elev_min_deg) * (r / (r_cnt - 1))
        elev = math.radians(elev_deg)
        ce = math.cos(elev)
        se = math.sin(elev)
        for a in range(a_cnt):
            az = -math.pi + (2.0 * math.pi) * (a / a_cnt)
            dirs.append((ce * math.cos(az), ce * math.sin(az), se))
    return dirs


def pack_laserscan_ranges(
    hits: list[dict[str, Any]],
    meters_per_unit: float,
    range_min_m: float,
    range_max_m: float,
) -> list[float]:
    ranges: list[float] = []
    for hit in hits:
        if not hit.get("hit"):
            ranges.append(float("inf"))
            continue
        dist_m = range_min_m + float(hit.get("distance", float("nan"))) * meters_per_unit
        if math.isfinite(dist_m) and range_min_m <= dist_m <= range_max_m:
            ranges.append(dist_m)
        else:
            ranges.append(float("inf"))
    return ranges


def pack_pointcloud2_xyzi(
    hits: list[dict[str, Any]],
    local_dirs: list[Vec3],
    meters_per_unit: float,
    range_min_m: float,
    range_max_m: float,
) -> tuple[bytes, int]:
    """Pack hits into contiguous little-endian float32 (x, y, z, intensity) PointCloud2 bytes."""
    buf = bytearray()
    count = 0
    for hit, ldir in zip(hits, local_dirs):
        if not hit.get("hit"):
            continue
        dist_m = range_min_m + float(hit.get("distance", float("nan"))) * meters_per_unit
        if not math.isfinite(dist_m) or dist_m < range_min_m or dist_m > range_max_m:
            continue
        px = dist_m * ldir[0]
        py = dist_m * ldir[1]
        pz = dist_m * ldir[2]
        intensity = 1.0
        buf.extend(struct.pack("<ffff", px, py, pz, intensity))
        count += 1
    return bytes(buf), count


# --- JointTrajectory Waypoint Interpolator (MoveIt 2 / arm controllers) ---

@dataclass
class TrajectoryPoint:
    time_from_start_s: float
    positions: list[float]
    velocities: list[float] = field(default_factory=list)


class JointTrajectoryRunner:
    """Time-parameterized linear waypoint interpolator for trajectory_msgs/JointTrajectory."""

    def __init__(self) -> None:
        self._joint_names: list[str] = []
        self._points: list[TrajectoryPoint] = []
        self._start_sim_s: float | None = None
        self._active: bool = False

    @property
    def active(self) -> bool:
        return self._active

    def cancel(self) -> None:
        self._joint_names = []
        self._points = []
        self._start_sim_s = None
        self._active = False

    def load(
        self,
        joint_names: list[str],
        points: list[TrajectoryPoint],
        start_sim_s: float,
    ) -> bool:
        if not joint_names or not points:
            self.cancel()
            return False
        n = len(joint_names)
        valid_pts = [
            pt for pt in points
            if len(pt.positions) == n and all(math.isfinite(v) for v in pt.positions)
        ]
        if not valid_pts:
            self.cancel()
            return False
        valid_pts.sort(key=lambda pt: pt.time_from_start_s)
        self._joint_names = list(joint_names)
        self._points = valid_pts
        self._start_sim_s = start_sim_s
        self._active = True
        return True

    def sample(self, sim_time_s: float) -> tuple[list[str], list[float]] | None:
        if not self._active or self._start_sim_s is None or not self._points:
            return None
        elapsed = max(0.0, sim_time_s - self._start_sim_s)
        pts = self._points
        if elapsed <= pts[0].time_from_start_s or len(pts) == 1:
            if len(pts) == 1 and elapsed >= pts[0].time_from_start_s:
                self._active = False
            return self._joint_names, list(pts[0].positions)
        if elapsed >= pts[-1].time_from_start_s:
            self._active = False
            return self._joint_names, list(pts[-1].positions)
        for i in range(len(pts) - 1):
            p0, p1 = pts[i], pts[i + 1]
            if p0.time_from_start_s <= elapsed <= p1.time_from_start_s:
                span = p1.time_from_start_s - p0.time_from_start_s
                alpha = (elapsed - p0.time_from_start_s) / span if span > 1e-9 else 1.0
                pos = [
                    a + (b - a) * alpha for a, b in zip(p0.positions, p1.positions)
                ]
                return self._joint_names, pos
        return self._joint_names, list(pts[-1].positions)


# --- Phase 2: Rectified Stereo Pair for Isaac ROS Visual SLAM / ESS ---

def stereo_camera_info_pair(
    width: int,
    height: int,
    hfov_deg: float,
    baseline_m: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute rectified left/right ROS CameraInfo intrinsics (P_right.tx = -fx * baseline)."""
    fx = (width * 0.5) / math.tan(0.5 * math.radians(hfov_deg))
    fy = fx
    cx = width * 0.5
    cy = height * 0.5
    k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
    r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    p_left = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
    p_right = [fx, 0.0, cx, -fx * baseline_m, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
    left = {"distortion_model": "plumb_bob", "d": [0.0] * 5, "k": k, "r": r, "p": p_left}
    right = {"distortion_model": "plumb_bob", "d": [0.0] * 5, "k": k, "r": r, "p": p_right}
    return left, right


def build_stereo_pinhole_dirs(width: int, height: int, hfov_deg: float) -> list[Vec3]:
    """Build unit pinhole ray directions in robot base frame (+X forward, +Y left, +Z up)."""
    fx = (width * 0.5) / math.tan(0.5 * math.radians(hfov_deg))
    fy = fx
    cx = width * 0.5
    cy = height * 0.5
    dirs: list[Vec3] = []
    for row in range(height):
        # Image row 0 is top (+Z in base frame).
        dz = (cy - (row + 0.5)) / fy
        for col in range(width):
            # Image col 0 is left (+Y in base frame).
            dy = (cx - (col + 0.5)) / fx
            dx = 1.0
            inv = 1.0 / math.sqrt(dx * dx + dy * dy + dz * dz)
            dirs.append((dx * inv, dy * inv, dz * inv))
    return dirs


def pack_stereo_shaded_mono8(
    hits: list[dict[str, Any]],
    ray_dirs_world: list[Vec3],
    origin_world: Vec3,
    meters_per_unit: float,
    max_range_m: float,
) -> bytes:
    """Shade Vulkan ray hits with world-locked 3D checkerboard texture for stereo feature matching.

    Because texture contrast is locked to world-space 3D hit coordinates, left and right
    rectified images exhibit exact geometric stereo disparity d = fx * B / Z for cuVSLAM/ESS.
    """
    out = bytearray(len(hits))
    for i, (hit, wdir) in enumerate(zip(hits, ray_dirs_world)):
        if not hit.get("hit"):
            out[i] = 16
            continue
        dist_u = float(hit.get("distance", float("nan")))
        dist_m = dist_u * meters_per_unit
        if not math.isfinite(dist_m) or dist_m <= 0.0 or dist_m > max_range_m:
            out[i] = 16
            continue
        hx = (origin_world[0] + wdir[0] * dist_u) * meters_per_unit
        hy = (origin_world[1] + wdir[1] * dist_u) * meters_per_unit
        hz = (origin_world[2] + wdir[2] * dist_u) * meters_per_unit
        # World-locked multi-frequency pattern gives rich stereo correspondence features.
        cell = (int(math.floor(hx * 2.0)) ^ int(math.floor(hy * 2.0)) ^ int(math.floor(hz * 2.0))) & 1
        fine = (int(math.floor(hx * 8.0)) ^ int(math.floor(hy * 8.0)) ^ int(math.floor(hz * 8.0))) & 1
        atten = max(0.25, 1.0 - dist_m / (max_range_m * 1.2))
        base = (210 if cell else 115) + (28 if fine else -20)
        out[i] = max(24, min(250, int(base * atten)))
    return bytes(out)
