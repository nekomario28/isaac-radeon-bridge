# Changelog

All notable changes to `isaac-radeon-bridge` are documented in this file.

This project follows [Semantic Versioning 2.0.0](https://semver.org/):
- Single source of truth: [`VERSION`](VERSION).
- During `0.x.y` pre-1.0 development:
  - `0.x.0` (minor) is reserved for major verified capability milestones, not per-commit bumps.
  - `0.x.y` (patch) is used for bug fixes, docs, and non-breaking polish between milestones.
  - `1.0.0` will be tagged once all target workflows are stable across RDNA2/RDNA3/RDNA4.

## [0.6.0] - 2026-12-08

### Added
- **485 / 485 (100%) Stock NVIDIA GPU-PhysX Kernels on AMD Radeon**: Added PTX `.callprototype` indirect-call devirtualizer (`devirtualize_callprototypes`) to `compat/zluda-v7-preview.3-physx-sm-selection.patch`, resolving the final 12/485 `convexCore*` and `ps_*` kernels (`0` missing kernel errors).
- **Real Hardware CUDA Graph Capture & Replay (`hipGraph*`)**: Wired `cuGraphGetEdges{,_v2}`, `cuGraphGetRootNodes`, `cuGraphNodeGetDependencies{,_v2}`, `cuGraphNodeGetDependentNodes{,_v2}`, `cuGraphInstantiate{,_v2,WithParams,WithParams_ptsz}`, `cuGraphUpload{,_ptsz}`, and `cuGraphLaunch_ptsz` in ZLUDA. Verified on RX 7800 XT with Warp `wp.ScopedCapture()` and Newton `SolverFeatherstone` 256-env RL at **1,781,406.8 env-steps/sec** (`1.46×` speedup over eager).
- **Zero `CUDA error 801` in `Buffer.h:614`**: Wired `cuMemcpy` (`hipMemcpyDefault`) and `cuMemHostRegister{,_v2}` / `cuMemHostUnregister` (`hipHostRegister` / `hipHostUnregister`) in ZLUDA (`imu_sensor.py` dropped from `24,072` errors to `0`).
- **Complete Official Root Script Parity**: Added `isaac-sim.fabric.sh`, `isaac-sim.streaming.sh`, `jupyter_notebook.sh`, `warmup.sh`, `clear_caches.sh`, plus `compat/apps/isaacsim.exp.full.{fabric,streaming}.kit`.
- **Official Camera & LiDAR Drop-In Python Adapters**: Added `compat/python/isaac_radeon_sensors.py` (`RadeonCamera`, `RadeonLidar`, `install_official_sensor_aliases()`), verified live in Isaac Sim (`min_z = 2.500 m`, `900` depth px, `30` LiDAR points).
- **ROS 2 Rolling Docker `colcon build` + `pluginlib` Verification**: Fixed `ros2/packages/` CMake exports for ROS 2 Rolling `ament_cmake` 2.9.3 and `rosidl::CpuBufferImpl::get_storage()`, and added `scripts/verify-ros2-rolling-colcon-docker.sh` proving 3/3 packages build cleanly and roundtrip via `pluginlib::ClassLoader<rosidl::BufferBackend>`.
- **SemVer Governance**: Added `VERSION` and `CHANGELOG.md`.

## [0.5.0] - 2026-12-08
- Official-parity root scripts (`isaac-sim.sh`, `isaac-sim.newton.sh`, `isaac-sim.compatibility_check.sh`, `python.sh`, `setup_python_env.sh`, `setup_ros_env.sh`), drop-in `compat/apps/*.kit` experiences, reversible `scripts/install-official-compat.sh`, and 11/11 live unmodified official Isaac Sim workflow verification.

## [0.4.0] - 2026-12-08
- Split Phase 3 `vulkan-radeon` `rosidl::BufferBackend` into 3 Colcon packages (`ros2/packages/`) + live two-process RX 7800 XT `dma-buf` + timeline IPC oracle (`4,096/4,096` bit-exact points, `0 B` payload copy), Nav2/MoveIt 2 launch presets + `FollowJointTrajectory` bridge, and zero-dependency native MCAP v0 writer.

## [0.3.0] - 2026-12-08
- Ecosystem integration roadmap (`docs/ECOSYSTEM_INTEGRATION_ROADMAP.md`), Phase 1–2 ROS 2 bridge (`/tf`, `/odom`, `/cmd_vel`, `/imu/data`, `/scan`, `/points`, rectified `/left` & `/right` stereo), HITL DDS profiles, `radeon_perception_node.py`, `RadeonCartPoleVecEnv` (778k env-steps/s), LeRobot dataset recorder, and Foxglove layout.

## [0.2.0] - 2026-12-08
- Stock GPU-PhysX live pass (473/485 kernels, `shfl.sync` 5-bit mask & `red.global.add.f32` ZLUDA patch), upgraded Hydra Storm shadow shim (live scene BBox auto-fit, multi-light `DistantLight` + `SphereLight`, soft PCF), cross-distro `setup-radeon-env.sh`.

## [0.1.0] - 2026-12-08
- Initial clean public Apache-2.0 release of `isaac-radeon-bridge` with multi-physics showcase, Hydra Storm shadows, Newton GPU physics, and P13–P22 Vulkan Ray-Query LiDAR primitives.
