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

**Status: Implemented & Verified on RX 7800 XT**

- **Rectified Stereo Camera Pair (`/left/image_raw`, `/left/camera_info`, `/right/image_raw`, `/right/camera_info`)**: Hardware Vulkan Ray-Query stereo stream with world-locked 3D texture contrast (`d = fx * B / Z`), exact `P_right.tx = -fx * baseline_m`, and `/tf_static` `base_link -> camera_left_optical -> camera_right_optical` matching **Isaac ROS Visual SLAM (`cuVSLAM`)** and **Isaac ROS ESS** contracts.
- **Sim-to-Jetson HITL Multi-Host Profiles**:
  - [`ros2/configs/isaac_ros_hitl_bridge.yaml`](../ros2/configs/isaac_ros_hitl_bridge.yaml)
  - [`ros2/dds/fastdds_hitl_unicast.xml`](../ros2/dds/fastdds_hitl_unicast.xml) & [`ros2/dds/cyclonedds_hitl.xml`](../ros2/dds/cyclonedds_hitl.xml)
- **Radeon-Native Open Perception Node**: [`ros2/nodes/radeon_perception_node.py`](../ros2/nodes/radeon_perception_node.py) — publishes standard `vision_msgs/Detection2DArray` (`/detections_2d`) and `visualization_msgs/MarkerArray` (`/obstacle_markers`) from live Vulkan `/points` (with automatic ONNX Runtime `MIGraphXExecutionProvider` / `ROCMExecutionProvider` detection and zero-dep 3D voxel clustering).
- **Turnkey Nav2 & MoveIt 2 Launch Presets & Controller Adapter**:
  - [`ros2/launch/nav2_radeon_bridge.launch.py`](../ros2/launch/nav2_radeon_bridge.launch.py) — launches `slam_toolbox`, `nav2_bringup`, and `radeon_perception_node.py` with `use_sim_time:=true`.
  - [`ros2/launch/moveit2_radeon_bridge.launch.py`](../ros2/launch/moveit2_radeon_bridge.launch.py) + [`ros2/nodes/follow_joint_trajectory_bridge.py`](../ros2/nodes/follow_joint_trajectory_bridge.py) — exposes `control_msgs/action/FollowJointTrajectory` (when `control_msgs` is installed) plus a zero-dependency `trajectory_msgs/JointTrajectory` -> `joint_command` interpolator for bundled Humble.
- **Live RX 7800 XT Receipt**: [`scripts/probe-radeon-ros2-phase2-stereo-perception.py`](../scripts/probe-radeon-ros2-phase2-stereo-perception.py) — 5/5 ALL PASS (`37,993` stereo disparity px, exact `P_right.tx`, `stereo_tf_ok=true`, live obstacle clustering + 2D projection PASS).

---

## Phase 3 — Radeon Zero-Copy Transport (`vulkan-radeon` `rosidl::BufferBackend`)

**Status: Implemented & Verified Live on RX 7800 XT (Two-Process `dma-buf` + Timeline IPC)**

Builds on the verified RX 7800 XT Vulkan external-memory (`DMA_BUF` / `OPAQUE_FD`) + timeline semaphore + deferred-retirement authority ([`ros2/vulkan_rosidl_buffer_backend/`](../ros2/vulkan_rosidl_buffer_backend/README.md)):
- **Split ROS 2 Colcon Packages (`ros2/packages/`)**:
  - [`ros2/packages/vulkan_buffer_backend_msgs`](../ros2/packages/vulkan_buffer_backend_msgs/package.xml) (`VulkanBufferDescriptor.msg`)
  - [`ros2/packages/vulkan_buffer`](../ros2/packages/vulkan_buffer/package.xml) (`AF_UNIX` `SCM_RIGHTS` + `SO_PEERCRED` rendezvous server/client, P21 `retire_loan`, endpoint compatibility matcher — builds standalone via `cmake` and under `colcon`)
  - [`ros2/packages/vulkan_buffer_backend`](../ros2/packages/vulkan_buffer_backend/package.xml) (`rosidl::BufferBackend` `pluginlib` plugin with automatic `nullptr` CPU DDS fallback for remote hosts such as Jetson Orin)
- **Live Two-Process RX 7800 XT Oracle**: [`scripts/run-p22-two-process-ipc.sh`](../scripts/run-p22-two-process-ipc.sh) (`tools/p22-two-process-vulkan-ros-ipc.cpp`) — **ALL PASS** across two distinct OS PIDs & independent `VkDevice`s (`memory_handle_kind="dma-buf"`, `117 B` descriptor on wire, `0 B` payload copied, `4,096 / 4,096` bit-exact float32 `xyzi` VRAM points, timeline `1 -> 2` roundtrip, remote-host & mismatched-GPU CPU fallback verified, P21 loan retirement verified).

---

## Phase 4 — RL, Imitation Learning (VLA) & Visualization Ecosystem

**Status: Implemented & Verified on RX 7800 XT**

- **Gymnasium / RSL-RL / SKRL Compatible GPU VectorEnv**: [`rl/radeon_vec_env.py`](../rl/radeon_vec_env.py) (`RadeonCartPoleVecEnv`) wraps Newton 1.2.1 + Warp on `cuda:0` (ZLUDA) with standard `reset()` / `step()` / auto-reset / `to_torch()` API. Verified live on RX 7800 XT ([`scripts/probe-radeon-vec-env.py`](../scripts/probe-radeon-vec-env.py)): **256 parallel GPU envs at 778,227 env-steps/sec** (`pass: true`).
- **LeRobot + Native MCAP v0 Synchronized Episode Recorder**: [`ros2/tools/radeon_dataset_recorder.py`](../ros2/tools/radeon_dataset_recorder.py) records live ROS 2 `/odom`, `/imu/data`, `/cmd_vel`, and camera frames into both LeRobot (`meta/info.json`, `meta/episodes.jsonl`, `data/episode_*.npz`, PNG frames) AND spec-compliant pure-Python **MCAP v0 binary files** (`mcap/episode_*.mcap` with IEEE CRC32 DataEnd/Footer, directly openable in Foxglove Studio).
- **Foxglove Studio Turnkey Layout**: [`ros2/foxglove/isaac_radeon_bridge_layout.json`](../ros2/foxglove/isaac_radeon_bridge_layout.json) pre-wired to `/points`, `/scan`, `/obstacle_markers`, `/detections_2d`, `/camera/image_raw`, `/left/image_raw`, `/camera/depth/image_raw`, `/odom`, and `/imu/data`.
