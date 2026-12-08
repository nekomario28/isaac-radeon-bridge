# Changelog

All notable changes to `isaac-radeon-bridge` are documented in this file.

This project follows [Semantic Versioning 2.0.0](https://semver.org/):
- Single source of truth: [`VERSION`](VERSION).
- During `0.x.y` pre-1.0 development:
  - `0.x.0` (minor) is reserved for major verified capability milestones.
  - `0.x.y` (patch) is used for bug fixes, docs, and non-breaking polish between milestones.
  - `1.0.0` will be tagged once all target workflows are stable across RDNA2/RDNA3/RDNA4.

## [0.2.0] - 2026-12-08

Major verified capability milestone covering **unmodified NVIDIA Isaac Lab v3.0.0 RL training**, **GPU Vulkan Ray-Query drop-in Camera/LiDAR adapters**, **live PhysX convex-hull + PBD fluid particle numerical verification**, **2-process ROS 2 Rolling `rclcpp` zero-copy `PointCloud2` E2E benchmarking**, and **modernized CI + OSS community infrastructure**.

### Added
- **Official NVIDIA Isaac Lab `v3.0.0` End-to-End Support on AMD Radeon**:
  - Added [`scripts/run-isaaclab-radeon.sh`](scripts/run-isaaclab-radeon.sh) (`--bootstrap`, `--verify`, `train`, `list_envs`, `zero_agent`) and [`docs/ISAACLAB_ON_RADEON.md`](docs/ISAACLAB_ON_RADEON.md).
  - Verified zero-copy shared VRAM interop (`wp.from_torch()`) between native **PyTorch `2.11.0+rocm7.1`** and **Warp `1.17.0` [ZLUDA]** on RX 7800 XT.
  - Verified unmodified `rsl_rl` PPO training live on RX 7800 XT: **`Isaac-Cartpole-Direct`** (`20,628 steps/s`, 30 iters in `7.36 s`, mean reward `+1.83`) and **`Isaac-Ant-Direct`** (`17,579 steps/s`, 15 iters in `11.77 s`, episode length `138.5 → 307.5`).
- **GPU-Accelerated Drop-In `Camera` & `LidarRtx` Adapters + Opt-In Auto-Import Hook**:
  - Upgraded [`compat/python/isaac_radeon_sensors.py`](compat/python/isaac_radeon_sensors.py) to execute `RadeonCamera` depth and `RadeonLidar` 3D scans directly on the persistent **P17 hardware Vulkan Ray-Query** backend (`vulkan-ray-query-p17` / `vulkan-ray-query-p17-gpu-lidar`) with live Hydra Storm RGBA capture support (`capture_storm_rgba_async`) and strictly honest backend reporting.
  - Added [`compat/python/sitecustomize.py`](compat/python/sitecustomize.py) opt-in `sys.meta_path` hook (`ISAAC_RADEON_SENSOR_COMPAT=1`) that intercepts only NVIDIA-RTX-dependent sensor modules without shadowing real `isaacsim.sensors.experimental.physics`.
  - Verified live on RX 7800 XT via [`scripts/probe-gpu-sensor-adapters.py`](scripts/probe-gpu-sensor-adapters.py) (`2.500 m` camera depth, `3.500 m` LiDAR pillar mean X, `2,799` points in `9.15 ms`).
- **Live GPU-PhysX Convex Hull & `PxPBDParticleSystem` Runtime Numerical Verification**:
  - Added [`scripts/probe-zluda-physx-convex-and-particles.py`](scripts/probe-zluda-physx-convex-and-particles.py) verifying real runtime execution of the devirtualized PhysX GPU kernels on RX 7800 XT: custom convex-hull octahedra settle at `z = 0.2021 m` (matching analytical inradius `0.20207 m` to `0.03 mm`), and 216 GPU PBD fluid particles drop and spread cleanly at `mean_z = 0.0300 m` (`0` NaN, `0` missing kernels).
- **Live 2-Process ROS 2 Rolling `rclcpp` Zero-Copy `PointCloud2` E2E Benchmark**:
  - Added [`ros2/tools/ros2_rolling_zerocopy_bench.cpp`](ros2/tools/ros2_rolling_zerocopy_bench.cpp) and [`scripts/benchmark-ros2-rolling-zerocopy-e2e.sh`](scripts/benchmark-ros2-rolling-zerocopy-e2e.sh), plus `ament_export_targets` in `ros2/packages/vulkan_buffer_backend/CMakeLists.txt`.
  - Measured live on RX 7800 XT inside `ros:rolling-ros-base` across 2 OS PIDs / 2 `VkDevice`s for 65,536 XYZI points (`1.00 MiB`/frame): **`0.053 ms` median vs `0.113 ms` CPU DDS (`2.12×` faster)**, **`147 B` vs `1,048,576 B` DDS wire (`7,133×` reduction, `0 B` payload copied)**, bit-exact FNV-1a checksum PASS.
- **CI Modernization & OSS Community Infrastructure**:
  - Modernized [`.github/workflows/ci.yml`](.github/workflows/ci.yml) (full `pytest` + self-contained `static-audit.sh` + ROS 2 Rolling Docker `colcon build` + `pluginlib` job, pinned `actions/setup-python@v7.1.0`).
  - Added [`CONTRIBUTING.md`](CONTRIBUTING.md), GitHub Issue templates (`.github/ISSUE_TEMPLATE/`), [`docs/HARDWARE_COMPATIBILITY_MATRIX.md`](docs/HARDWARE_COMPATIBILITY_MATRIX.md), and reproducible [`docker/Dockerfile.radeon-dev`](docker/Dockerfile.radeon-dev) + [`docker/compose.yml`](docker/compose.yml).

## [0.1.0] - 2026-12-08

Initial public Apache-2.0 release of **`isaac-radeon-bridge`** — clean-room compatibility bridge for running NVIDIA Isaac Sim 6.0.1 / Kit 110 workflows on AMD Radeon Linux (Mesa RADV Vulkan + ROCm/HIP + bounded ZLUDA), verified live on **AMD Radeon RX 7800 XT**.

### Added
- **100% Official Isaac Sim CLI & Standalone Script Parity**:
  - Official-parity root scripts: `./isaac-sim.sh`, `./isaac-sim.newton.sh`, `./isaac-sim.fabric.sh`, `./isaac-sim.streaming.sh`, `./isaac-sim.compatibility_check.sh`, `./jupyter_notebook.sh`, `./warmup.sh`, `./clear_caches.sh`, `./python.sh`, `source ./setup_python_env.sh`, `source ./setup_ros_env.sh`.
  - Non-colliding drop-in Radeon experience files (`compat/apps/*.kit`) and reversible installer (`scripts/install-official-compat.sh`).
  - Official-signature Camera & LiDAR drop-in Python adapters (`compat/python/isaac_radeon_sensors.py`).
  - Verified **11/11** unmodified official NVIDIA Isaac Sim 6.0.1 workflows live on RX 7800 XT (`scripts/probe-official-compat-suite.sh`), including official C++ `isaacsim.ros2.bridge` + OmniGraph + `rclpy`.
- **100% Stock GPU-PhysX (485/485 Kernels) & Hardware CUDA Graph Newton RL via Patched ZLUDA**:
  - `compat/zluda-v7-preview.3-physx-sm-selection.patch`: 5-bit `shfl.sync` lane mask, `red.global.add.f32` rewrite, PTX `.callprototype` indirect-call devirtualizer (`devirtualize_callprototypes`), `cuMemcpy` (`hipMemcpyDefault`), `cuMemHostRegister{,_v2}` / `cuMemHostUnregister`, and 14 `cuGraph*` → `hipGraph*` hardware CUDA Graph APIs.
  - **61/61** PhysX GPU modules load, **485/485 (100.0%)** kernels resolve (`MISSING_KERNEL_ERRORS=0`), `0` `CUDA error 801` in `Buffer.h:614`.
  - Newton 1.2.1 5-domain GPU physics (`XPBD`, `Featherstone`, `VBD` cloth, `ImplicitMPM` fluid) + 256-env hardware CUDA Graph RL at **1,781,406.8 env-steps/sec** (`1.46×` speedup over eager).
- **Native OpenUSD 25.11 Hydra Storm Dynamic Shadow-Map Bridge**:
  - `compat/pxr-storm-shadow-shim.cpp`: 2048×2048 soft-PCF shadows, live scene BBox auto-fit with texel snapping, simultaneous `DistantLight` + positional (`SphereLight`/`RectLight`/`DiskLight`) multi-light shadows, stage-only lighting, and `ISAAC_RADEON_STORM_SHADOW_QUALITY=low|medium|high|ultra`.
- **ROS 2, Isaac ROS HITL, Zero-Copy Transport & RL/VLA Ecosystem (Phase 1–4)**:
  - Demand-driven ROS 2 bridge (`extensions/isaac.radeon.ros2.cpu`): `/clock`, `/tf`, `/tf_static`, `/odom`, `/cmd_vel`, `/imu/data`, Vulkan Ray-Query `/scan` & `/points`, rectified stereo `/left/*` & `/right/*`, and `/joint_trajectory`.
  - Sim-to-Jetson HITL DDS profiles (`ros2/dds/`), `radeon_perception_node.py`, turnkey Nav2 & MoveIt 2 launch presets (`ros2/launch/`), and `follow_joint_trajectory_bridge.py`.
  - 3-package `vulkan-radeon` `rosidl::BufferBackend` (`ros2/packages/`) verified via live **ROS 2 Rolling Docker `colcon build` (3/3) + `pluginlib` roundtrip** AND live **two-process RX 7800 XT `dma-buf` + timeline semaphore IPC** (`4,096/4,096` bit-exact points, `0 B` payload copied).
  - Gymnasium-compatible `rl/radeon_vec_env.py`, LeRobot + zero-dependency native **MCAP v0** episode recorder (`ros2/tools/radeon_dataset_recorder.py`), and Foxglove Studio layout.
- **Cross-Distro RDNA2/RDNA3/RDNA3.5/RDNA4 Setup & Documentation**:
  - `scripts/setup-radeon-env.sh` (`--doctor`, `--install-deps`, `--bootstrap`) and `docs/INSTALL_AND_TROUBLESHOOTING.md`.
