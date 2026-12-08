# Changelog

All notable changes to `isaac-radeon-bridge` are documented in this file.

This project follows [Semantic Versioning 2.0.0](https://semver.org/):
- Single source of truth: [`VERSION`](VERSION).
- During `0.x.y` pre-1.0 development:
  - `0.x.0` (minor) is reserved for major verified capability milestones.
  - `0.x.y` (patch) is used for bug fixes, docs, and non-breaking polish between milestones.
  - `1.0.0` will be tagged once all target workflows are stable across RDNA2/RDNA3/RDNA4.

## [0.3.1] - 2026-12-08

Performance tuning & RDNA4 workstation/consumer PCI ID accuracy patch release.

### Added & Improved
- **AMD Radeon AI PRO R9700 (32 GB) & RDNA4 Exact PCI ID Classification**:
  - Separated Navi 48 (`gfx1201`: **`1002:7551`** Radeon AI PRO R9700 32 GB, **`1002:7550`** RX 9070 / 9070 XT / 9070 GRE) from Navi 44 (**`gfx1200`**, **`1002:7590`** RX 9060 / 9060 XT) across [`scripts/common-env.sh`](scripts/common-env.sh), [`scripts/setup-radeon-env.sh`](scripts/setup-radeon-env.sh), [`docs/HARDWARE_COMPATIBILITY_MATRIX.md`](docs/HARDWARE_COMPATIBILITY_MATRIX.md), and [`tests/test_rdna_arch_matrix.py`](tests/test_rdna_arch_matrix.py).
- **27×–63× Faster GPU Camera & 3D LiDAR Drop-In Adapters (Zero-Loop NumPy/ctypes Bridge)**:
  - Added vectorized `cast_batch_numpy()` and `lidar_scan_gpu_numpy()` on `VulkanSceneBackendP17` ([`experiments/sensory_lite/vulkan_scene_cache_p17.py`](experiments/sensory_lite/vulkan_scene_cache_p17.py)) and wired [`compat/python/isaac_radeon_sensors.py`](compat/python/isaac_radeon_sensors.py) directly to contiguous float32 buffers with zero per-ray Python loops.
  - Live RX 7800 XT measurements: Camera depth (64×48, 3,072 rays) **`26.97 ms → 0.428 ms` (63.0× speedup)**; 16-channel 3D LiDAR (5,760 rays) **`9.15 ms → 0.337 ms` (27.1× speedup)** with zero CUDA errors.
- **ZLUDA HIP Stream-Ordered Memory Pools (`hipMallocAsync` / `hipFreeAsync`) & `cuGraphNodeGetType`**:
  - Wired `CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED`, `cuDevice{GetDefault,Get,Set}MemPool`, `cuMemAlloc{,FromPool}Async{,_ptsz}`, `cuMemFreeAsync{,_ptsz}`, `cuMemPool{GetAttribute,SetAttribute,TrimTo}`, and `cuGraphNodeGetType` to ROCm HIP (`compat/zluda-v7-preview.3-physx-sm-selection.patch` and 6-patch upstream series in [`compat/zluda-upstream-patches/`](compat/zluda-upstream-patches/README.md)).
  - Verified Warp `mempool enabled` + 50× CUDA Graph replay with in-capture `wp.empty()` allocations (`in_graph_alloc_50x_ok=true`) and **11.1× Isaac Lab `v3.0.0` throughput scaling** (`Isaac-Cartpole-Direct` @ 4,096 envs: **228,370 steps/sec**, 20 PPO iters / 1.31M steps in `9.34 s`).

## [0.3.0] - 2026-12-08

Major engineering milestone hardening multi-generation AMD Radeon support (**RDNA2 / RDNA3 / RDNA3.5 / RDNA4**), refining **Hydra Storm `SpotLight` / `RectLight` / `DiskLight` shadow projection**, and decomposing our ZLUDA fixes into **5 clean, upstream-PR-ready patches**.

### Added & Improved
- **Cross-Generation AMD Radeon Auto-Selection & ROCm Architecture Matrix**:
  - Upgraded [`scripts/common-env.sh`](scripts/common-env.sh), [`scripts/radeon-compat-env.sh`](scripts/radeon-compat-env.sh), and [`scripts/setup-radeon-env.sh`](scripts/setup-radeon-env.sh) with tiered PCI detection (`isaac_radeon_classify_pci_device` / `isaac_radeon_detect_best_amd_gpu` / `isaac_radeon_apply_rocm_arch_overrides`) covering **RDNA4 (`gfx1201`)**, **RDNA3 (`gfx1100`/`1101`/`1102`)**, **RDNA2 (`gfx1030`/`1031`/`1032`)**, and **RDNA3.5 / RDNA3 APUs (`gfx1151` Strix Halo, `gfx1150` Strix Point, `gfx1103`)**.
  - Automatically prioritizes discrete Radeon dGPUs over Ryzen iGPUs regardless of PCI bus enumeration order and applies required `HSA_OVERRIDE_GFX_VERSION` defaults (`10.3.0` for `gfx1031`/`gfx1032`, `11.0.0` for `gfx1103`) without ever overriding explicit user environment variables.
  - Added [`tests/test_rdna_arch_matrix.py`](tests/test_rdna_arch_matrix.py) (12 parameterized unit tests covering all 4 RDNA generations, multi-GPU ordering, and user override preservation).
- **Hydra Storm `SpotLight` / `RectLight` / `DiskLight` Shadow-Frustum & Bias Refinement**:
  - Upgraded [`compat/pxr-storm-shadow-shim.cpp`](compat/pxr-storm-shadow-shim.cpp) so directional area emitters (`RectLight`/`DiskLight`, `spotCutoff == 90°`) honor emitter orientation while fitting scene bounds, focused `SpotLight` (`UsdLux.ShapingAPI`) computes near/far planes along projected cone depth, and positional shadow bias scales with shadow-map resolution and cone tightness.
  - Verified live on RX 7800 XT (`./scripts/run-radeon-visual-fidelity.sh`: `all_pass: true`, `0` brightened px, `177.9 px` dynamic sun sweep) and added `RectLight`/`DiskLight` matrix unit coverage in [`tests/test_pxr_storm_shadow_shim.py`](tests/test_pxr_storm_shadow_shim.py).
- **Upstream-PR-Ready ZLUDA Patch Series (`compat/zluda-upstream-patches/`)**:
  - Decomposed [`compat/zluda-v7-preview.3-physx-sm-selection.patch`](compat/zluda-v7-preview.3-physx-sm-selection.patch) into **5 atomic `git format-patch` commits** (`0001`–`0005`) targeting upstream ZLUDA `af8a3b185660460a6ea1f4c7925bdafd30dcefcd`, with [`compat/zluda-upstream-patches/README.md`](compat/zluda-upstream-patches/README.md) and [`scripts/verify-zluda-upstream-patch-series.sh`](scripts/verify-zluda-upstream-patch-series.sh).
  - Verified patches `0001`–`0004` apply independently via `git apply --check` and `0001`–`0005` applied sequentially match the monolithic patch byte-for-byte.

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
