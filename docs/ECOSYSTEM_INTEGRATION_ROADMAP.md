# Robotics Ecosystem & Isaac ROS Integration Roadmap

This roadmap defines how `isaac-radeon-bridge` connects **NVIDIA Isaac Sim 6.0.1 on AMD Radeon Linux** (Hydra Storm dynamic shadows, Stock GPU-PhysX, Newton 1.2.1 GPU physics/RL, Vulkan hardware ray-query LiDAR) with **Isaac ROS**, **Nav2**, **MoveIt 2**, **RViz2 / Foxglove**, and **RL / VLA training stacks**.

---

## Architectural Principle: Honest Isaac ROS Compatibility

NVIDIA Isaac ROS consists of two distinct layers:
1. **Standard ROS 2 Contracts**: `sensor_msgs`, `tf2_msgs`, `nav_msgs`, `geometry_msgs`, `trajectory_msgs`, `rosgraph_msgs`, standard frame trees (`odom -> base_link -> sensor_link`), and DDS QoS profiles. These are **100% vendor-neutral**.
2. **NVIDIA-Specific Accelerators (NITROS / GXF / TensorRT / VPI)**: Tightly bound to proprietary NVIDIA TensorRT/VPI binaries. `isaac-radeon-bridge` does **not** spoof NVIDIA TensorRT/VPI capabilities.

Instead, we support two clean integration paths:
- **Hybrid HITL (Sim on Radeon ↔ Isaac ROS on Jetson Orin / NVIDIA)**: Run Isaac Sim 6.0.1 on an AMD Radeon workstation and stream standard ROS 2 DDS topics directly to an Isaac ROS target (cuVSLAM, Nvblox, cuMotion, TensorRT perception).
- **Radeon-Native Open Stack**: Pair the same standard ROS 2 topics with **Nav2**, **MoveIt 2**, **RTAB-Map / SLAM Toolbox / Kiss-ICP**, **ONNX Runtime (ROCm / MIGraphX)**, **PyTorch ROCm**, and our upstream-aligned **`vulkan-radeon` `rosidl::BufferBackend`** DMA-BUF zero-copy transport.

---

## Phase 1 — Standard ROS 2 Sensor, TF & Control Contract (`isaac.radeon.ros2.cpu`)

**Status: Implemented on `main`**

Extends [`extensions/isaac.radeon.ros2.cpu`](../extensions/isaac.radeon.ros2.cpu/isaac_radeon_ros2_cpu/__init__.py) with demand-driven publishers, controllers, and external YAML/JSON configuration (`ISAAC_RADEON_ROS2_CONFIG`):

| Interface | ROS 2 Type | Backend Source | Consumer Compatibility |
|---|---|---|---|
| `/clock` | `rosgraph_msgs/Clock` | `SimulationManager` sim time | All ROS 2 (`use_sim_time:=true`) |
| `/tf`, `/tf_static` | `tf2_msgs/TFMessage` | Live USD world & link transforms (`TRANSIENT_LOCAL` for static mounts) | Isaac ROS, Nav2, MoveIt 2, RViz2, Foxglove |
| `/scan` | `sensor_msgs/LaserScan` | Hardware Vulkan Ray-Query (`VK_KHR_ray_query`, P17) | Nav2, SLAM Toolbox, Isaac ROS |
| `/points` | `sensor_msgs/PointCloud2` | Multi-ring Hardware Vulkan Ray-Query (`x,y,z,intensity` float32) | Nav2, Nvblox, Kiss-ICP, RTAB-Map, RViz2 |
| `/imu/data` | `sensor_msgs/Imu` | Live pose/velocity + gravity-compensated body-frame specific force | Isaac ROS cuVSLAM, `robot_localization`, Cartographer |
| `/odom` | `nav_msgs/Odometry` | Base prim pose + body-frame twist | Nav2, Isaac ROS, Foxglove |
| `/cmd_vel` | `geometry_msgs/Twist` | Body-frame velocity controller with dead-man timeout | Nav2, teleop_twist_keyboard |
| `/camera/image_raw`, `/camera/image/compressed`, `/camera/camera_info` | `sensor_msgs/{Image,CompressedImage,CameraInfo}` | Hydra Storm viewport capture + USD intrinsics | Isaac ROS, OpenCV, Foxglove |
| `/camera/depth/image_raw`, `/camera/depth/camera_info` | `sensor_msgs/{Image,CameraInfo}` | Hardware Vulkan Ray-Query (`32FC1`) | Isaac ROS Nvblox, RTAB-Map, depth perception |
| `/joint_states`, `joint_command`, `joint_trajectory` | `sensor_msgs/JointState`, `trajectory_msgs/JointTrajectory` | CPU Provider `JointStateSensor` + `Articulation` controller + time-interpolated waypoints | MoveIt 2, `ros2_control`, Isaac ROS cuMotion |

Sample configuration template: [`ros2/configs/nav2_isaac_ros_bridge.yaml`](../ros2/configs/nav2_isaac_ros_bridge.yaml).

---

## Phase 2 — Isaac ROS HITL & Radeon-Native Perception Presets

**Status: Planned**

- **Sim-to-Jetson HITL Profiles**: Multi-host FastDDS / CycloneDDS XML templates and stereo camera pair publishing (`/left/image_raw`, `/right/image_raw`, `/left/camera_info`, `/right/camera_info`) matching **Isaac ROS Visual SLAM** and **Isaac ROS ESS**.
- **Radeon-Native Perception Reference Nodes**: Lightweight ROS 2 nodes powered by **ONNX Runtime (ROCm / MIGraphX)** or **PyTorch ROCm** emitting standard `vision_msgs/Detection2DArray` and depth/segmentation outputs on the exact same topics as Isaac ROS.
- **Turnkey Nav2 & MoveIt 2 Demos**: Ready-to-run launch files pairing a mobile AMR (`Nav2` + `/scan` + `/points` + `/odom` + `/cmd_vel`) and a manipulator (`MoveIt 2` + `/joint_states` + `joint_trajectory`).

---

## Phase 3 — Radeon Zero-Copy Transport (`vulkan-radeon` `rosidl::BufferBackend`)

**Status: Hardware Primitives Verified (P20–P22); Colcon Packaging Planned**

Builds on the verified RX 7800 XT Vulkan external-memory (`OPAQUE_FD` / `DMA_BUF`) + DRM timeline semaphore + deferred-retirement authority ([`ros2/vulkan_rosidl_buffer_backend/`](../ros2/vulkan_rosidl_buffer_backend/README.md)):
- Split prototype into standard ROS 2 Colcon packages (`vulkan_buffer_backend_msgs`, `vulkan_buffer`, `vulkan_buffer_backend`).
- Zero-copy same-host GPU `PointCloud2` / `Image` handoff between Radeon-aware nodes via `rosidl::BufferBackend`, with automatic CPU DDS fallback for remote hosts (such as Jetson Orin).

---

## Phase 4 — RL, Imitation Learning (VLA) & Visualization Ecosystem

**Status: Planned**

- **Gymnasium / `RadeonVecEnv` Wrapper**: Expose Newton 1.2.1 (1M+ env-steps/s on RX 7800 XT) and stock GPU-PhysX directly to **RSL-RL**, **SKRL**, and **Stable-Baselines3** using **PyTorch ROCm** tensors (DLPack / HIP zero-copy).
- **Imitation Learning / VLA Data Pipelines**: Synchronized recorder exporting Storm PBR/shadow RGB + Vulkan depth + `/joint_states` + actions to **MCAP (rosbag2)** and **LeRobot** dataset format (ACT / Diffusion Policy / VLA).
- **Foxglove Studio Layouts**: Bundled layout JSON for instant browser visualization of RGB, depth, LiDAR pointcloud, TF tree, IMU, and joint trajectories over `foxglove_bridge`.
