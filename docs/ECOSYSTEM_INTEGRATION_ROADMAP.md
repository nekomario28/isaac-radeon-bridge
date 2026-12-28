# Project & Robotics Ecosystem Roadmap

This roadmap tracks how `isaac-radeon-bridge` brings **NVIDIA Isaac Sim 6.2.0** (`Kit 110.4`, `HdRadeonPathTracer v8.1`, GPU PhysX 5 `110.4.4`, Newton) and **Isaac Lab `v3.0.0` / `v3.1.0+`** natively to **AMD Radeon Linux**, connects cleanly to **Isaac ROS**, **Nav2**, **MoveIt 2**, **RViz2 / Foxglove**, and **RL / VLA stacks**, and charts the forward path toward **Isaac Lab 3.2+**, **Isaac Sim 7.0**, upstream ZLUDA convergence, and **`v1.0.0`**.

---

## Architectural Principle: Honest Vendor-Neutral Compatibility

1. **Standard Contracts Stay Standard**: ROS 2 (`sensor_msgs`, `tf2_msgs`, `nav_msgs`, `geometry_msgs`, `trajectory_msgs`, `rosgraph_msgs`), OpenUSD / MaterialX / MDL presets, Gymnasium / RSL-RL / SKRL / SB3, and Vulkan 1.2 (`VK_KHR_ray_query`, `VK_KHR_cooperative_matrix`, `VK_KHR_external_memory_fd`) are vendor-neutral.
2. **Never Spoof Proprietary NVIDIA-Only APIs**: Proprietary NVIDIA binaries (OptiX, `omni.hydra.rtx`, DLSS, TensorRT, NVENC, NITROS/VPI, CUDA VMM) are explicitly reported as unsupported and replaced by clean-room Vulkan / ROCm / Hydra equivalents — never fabricated.
3. **Two Clean Deployment Paths**:
   - **Hybrid HITL (Sim on Radeon ↔ Isaac ROS on Jetson Orin / NVIDIA)**: Run Isaac Sim 6.2.0 on an AMD Radeon workstation and stream standard ROS 2 DDS topics directly to an Isaac ROS target (cuVSLAM, Nvblox, cuMotion, TensorRT perception).
   - **Radeon-Native Open Stack**: Pair the same standard topics with **Nav2**, **MoveIt 2**, **RTAB-Map / SLAM Toolbox / Kiss-ICP**, **ONNX Runtime (ROCm / MIGraphX)**, **PyTorch ROCm**, and our upstream-aligned **`vulkan-radeon` `rosidl::BufferBackend`** DMA-BUF zero-copy transport.

---

## Phase 1 — Core Isaac Sim 6.2.0, Vulkan Path Tracing (`v8.1`) & ROS 2 Contract

**Status: Shipped & Verified on RX 7800 XT + Radeon 8060S (`17/17` Full Regression Suite PASS)**

- **Official-Parity Isaac Sim 6.2.0 GA (`Kit 110.4`, `PhysX 110.4.4`, `Warp 1.17.0`)**: One-command `./install.sh` (~10 s with Arch ROCm 7 & Ubuntu 24.04 ROCm 6.4 prebuilt bundles), `61/61` PhysX GPU modules / `485/485` kernels, `6/6` GPU-vs-local-CPU parity (`0.0` determinism drift), `6/6` non-convex mesh collisions (`convexHull`/`convexDecomposition`/`triangleMesh`/`sdf`), `11/11` unmodified official standalone examples (`official-compat`).
- **Clean-Room `HdRadeonPathTracer v8.1` (`VK_KHR_ray_query` + `VK_KHR_cooperative_matrix`)**: Omniverse MDL/UE4/MaterialX/Multi-UV/`<UDIM>` (1,024 bindless slots), World-Space SHaRC Radiance Hash-Grid Cache (early termination + off-screen bounce-1 seeding), 6-stage Wavefront SER sorting, ReSTIR-DI/GI/Specular, Hybrid Cascaded Split-NRD → FP16 WMMA Neural Denoiser (with portable RDNA2 ALU fallback), native 1:1 Halton(2,3) DLAA & Motion-Vector TAAU (`80.6 FPS` @ 1080p 4-bounce), GPU Post-FX (Auto-Exposure, Physical Bloom, Motion Blur), OpenCV pinhole/fisheye distortion, `full_warehouse.usd` **`54.80 FPS`** & `small_warehouse_digital_twin.usd` **`48.70 FPS`** on 6.2.0, plus 256-SPP unbiased MC Ground-Truth quality gating (`./scripts/dev.sh quality`).
- **Standard ROS 2 Sensor, TF & Control Contract (`isaac.radeon.ros2.cpu` & official `isaacsim.ros2.bridge`)**:

| Interface | ROS 2 Type | Backend Source | Consumer Compatibility |
|---|---|---|---|
| `/clock` | `rosgraph_msgs/Clock` | `SimulationManager` sim time | All ROS 2 (`use_sim_time:=true`) |
| `/tf`, `/tf_static` | `tf2_msgs/TFMessage` | Live USD world & link transforms (`TRANSIENT_LOCAL` for static mounts) | Isaac ROS, Nav2, MoveIt 2, RViz2, Foxglove |
| `/scan` | `sensor_msgs/LaserScan` | Hardware Vulkan Ray-Query (`VK_KHR_ray_query`, P17) | Nav2, SLAM Toolbox, Isaac ROS |
| `/points`, `/point_cloud` | `sensor_msgs/PointCloud2` | Multi-ring Hardware Vulkan Ray-Query (`x,y,z,intensity` float32) | Nav2, Nvblox, Kiss-ICP, RTAB-Map, RViz2 |
| `/imu/data` | `sensor_msgs/Imu` | Live pose/velocity + gravity-compensated body-frame specific force | Isaac ROS cuVSLAM, `robot_localization`, Cartographer |
| `/odom` | `nav_msgs/Odometry` | Base prim pose + body-frame twist | Nav2, Isaac ROS, Foxglove |
| `/cmd_vel` | `geometry_msgs/Twist` | Body-frame velocity controller with dead-man timeout | Nav2, `teleop_twist_keyboard` |
| `/rgb`, `/camera/image_raw`, `/camera_info` | `sensor_msgs/{Image,CompressedImage,CameraInfo}` | `HdRadeonPathTracer` / Hydra Storm capture + USD intrinsics | Isaac ROS, OpenCV, Foxglove |
| `/depth`, `/camera/depth/image_raw` | `sensor_msgs/{Image,CameraInfo}` | Hardware Vulkan Ray-Query (`32FC1`) | Isaac ROS Nvblox, RTAB-Map, depth perception |
| `/joint_states`, `joint_command`, `joint_trajectory` | `sensor_msgs/JointState`, `trajectory_msgs/JointTrajectory` | PhysX/CPU `JointStateSensor` + `Articulation` controller + waypoint interpolator | MoveIt 2, `ros2_control`, Isaac ROS cuMotion |

Sample configuration template: [`ros2/configs/nav2_isaac_ros_bridge.yaml`](../ros2/configs/nav2_isaac_ros_bridge.yaml).

---

## Phase 2 — Isaac ROS HITL, Drop-In SDG & Radeon-Native Perception Presets

**Status: Shipped & Verified on RX 7800 XT**

- **Unmodified Official SDG & Experimental RTX Sensors**: `isaacsim.sensors.experimental.rtx` (Warp `cuda:0` + `out=` parity, OpenCV pinhole/fisheye, tiled cameras), `omni.replicator.core` SDG (`BasicWriter`/`DiskBackend`, real Session-Layer `UsdRender.Product` prims), and `isaacsim.ros2.bridge` live separate-process `rclpy` Camera & 3D LiDAR delivery.
- **Rectified Stereo Camera Pair (`/left/*`, `/right/*`)**: Hardware Vulkan Ray-Query stereo stream with exact `P_right.tx = -fx * baseline_m` and `/tf_static` optical frames matching **Isaac ROS Visual SLAM (`cuVSLAM`)** and **ESS**.
- **Sim-to-Jetson HITL Multi-Host Profiles**: [`ros2/configs/isaac_ros_hitl_bridge.yaml`](../ros2/configs/isaac_ros_hitl_bridge.yaml), [`ros2/dds/fastdds_hitl_unicast.xml`](../ros2/dds/fastdds_hitl_unicast.xml), [`ros2/dds/cyclonedds_hitl.xml`](../ros2/dds/cyclonedds_hitl.xml).
- **Radeon-Native Open Perception, Nav2 & MoveIt 2**: [`ros2/nodes/radeon_perception_node.py`](../ros2/nodes/radeon_perception_node.py), [`ros2/launch/nav2_radeon_bridge.launch.py`](../ros2/launch/nav2_radeon_bridge.launch.py), [`ros2/launch/moveit2_radeon_bridge.launch.py`](../ros2/launch/moveit2_radeon_bridge.launch.py), [`ros2/nodes/follow_joint_trajectory_bridge.py`](../ros2/nodes/follow_joint_trajectory_bridge.py). Live closed-loop Nav2 reactive wall avoidance verified (`probe-nav2-closed-loop-radeon.py` PASS).

---

## Phase 3 — Radeon Zero-Copy Transport (`vulkan-radeon` `rosidl::BufferBackend`)

**Status: Shipped & Verified Live on RX 7800 XT + Hosted ROS 2 Rolling CI**

Builds on the verified RX 7800 XT Vulkan external-memory (`DMA_BUF` / `OPAQUE_FD`) + timeline semaphore + P21 deferred-retirement authority ([`ros2/vulkan_rosidl_buffer_backend/`](../ros2/vulkan_rosidl_buffer_backend/README.md)):
- **Split ROS 2 Colcon Packages (`ros2/packages/`)**: [`vulkan_buffer_backend_msgs`](../ros2/packages/vulkan_buffer_backend_msgs/package.xml), [`vulkan_buffer`](../ros2/packages/vulkan_buffer/package.xml) (`AF_UNIX` `SCM_RIGHTS` + `SO_PEERCRED`, P21 `retire_loan`), and [`vulkan_buffer_backend`](../ros2/packages/vulkan_buffer_backend/package.xml) (`rosidl::BufferBackend` `pluginlib` plugin with automatic CPU DDS fallback for remote hosts such as Jetson Orin).
- **Live Two-Process RX 7800 XT & Hosted CI Receipts**: [`scripts/run-p22-two-process-ipc.sh`](../scripts/run-p22-two-process-ipc.sh) (`dma-buf`, `118 B` wire descriptor, `0 B` payload copy, `4,096/4,096` bit-exact points, timeline `1 → 2` roundtrip, stale-token rejection PASS) and Hosted ROS 2 Rolling `colcon` + `fork()` two-process `rosidl::BufferBackend` CI PASS.

---

## Phase 4 — Official Isaac Lab `v3.0.0` / `v3.1.0` Kitless RL, VLA & Visualization

**Status: Shipped & Verified Live on RX 7800 XT (All 5 `v3.1.0` Suites + 9/9 `v3.0.0` Task Matrix PASS)**

- **Official Unmodified Isaac Lab `v3.1.0` & `v3.0.0` Kitless Training (`scripts/run-isaaclab-radeon.sh`)**:
  - Native **PyTorch ROCm** ↔ **Warp / Newton** (ZLUDA) zero-copy `cuda:0` VRAM sharing with **hardware CUDA Graphs ON by default** (ZLUDA Patch `0012` + `m.opt.graph_conditional = False`), reaching `302,811 steps/s` on 8,192-env Cartpole and passing Shadow Hand, Franka, Rough Go2/ANYmal-D, G1 Humanoid, and coupled MJWarp+VBD soft/cable/cloth tasks.
  - **`v3.1.0` (`warp-lang==1.20.1` / CUDA 13.4, `newton==1.9.0`, `mujoco-warp==4.1.0`, `rsl-rl-lib-extras==6.0.0.2`)** unlocked cleanly via scoped CUDA 13.4 `cuGetExportTable` empty-header fallback, `hipFuncGetAttribute` sticky-error guard (`compat/zluda-radv-uuid-shim.c`), direct-PTX loader (`sitecustomize.py`), and `newton_optix` Radeon redirect.
  - **Kitless Vulkan Hardware Path Tracer (`RadeonPathTracerRendererCfg`, C ABI v5)**: 100% Kit-free `VK_KHR_ray_query` + `VK_KHR_cooperative_matrix` RGB-D/Normal/Albedo/Instance-ID/Semantic renderer with zero-copy Vulkan → HIP → PyTorch AOV export, `33.6%` BLAS compaction, `0.81–0.88 ms` deformable BLAS refit, zero-rebuild Domain Randomization, 8/8 Replicator SDG annotators, and v8.1 cfg knobs (`denoiser_mode`, `upscaler`, `wavefront`, `radiance_cache`).
- **LeRobot + Native MCAP v0 Recorder & Foxglove Layout**: [`ros2/tools/radeon_dataset_recorder.py`](../ros2/tools/radeon_dataset_recorder.py) and [`ros2/foxglove/isaac_radeon_bridge_layout.json`](../ros2/foxglove/isaac_radeon_bridge_layout.json).

---

## Phase 5 — Forward Roadmap (2027 · Toward `v1.0.0`)

| Track | Priority | Concrete Goals & Tracking Boundary |
|---|---|---|
| **1. Isaac Lab `v3.2+` Kitless-Only Readiness** | High | Isaac Lab `v3.1.0` deprecated Kit (`isaacsim_physx` / `isaacsim_rtx`) for removal in `3.2`. Our kitless `Newton` + `RadeonPathTracerRendererCfg` path already has zero Kit dependency; keep `v3.1.x`/`3.2` API parity, expand multi-env batched vision-RL throughput, and add direct GPU-resident USD/Newton visual material sync as `isaaclab_isaacsim` winds down. |
| **2. Upstream `vosen/ZLUDA` Consolidation & CUDA 13.4** | High | Track merges of open PRs `#711`, `#712`, `#716`, `#720`, `#721`, `#723`, `#724`, `#725`, `#731` ([`docs/ZLUDA_UPSTREAM_PATCHES.md`](ZLUDA_UPSTREAM_PATCHES.md)), coordinate upstream LLVM 21 `noundef`/uninitialized-`.reg` fix, and retire local CUDA 13.4 export-table / `hipFuncGetAttribute` / external-event / direct-PTX workarounds once upstream ZLUDA ships native CUDA 13.4 driver support & ROCm HIP adds conditional graph nodes. |
| **3. Isaac Sim 7.0 (`ovstage` / `ovphysx` / `RendererConfig` Provider)** | Medium | **Early RX 7800 XT 4-tier proof verified** (`scripts/probe-isaac7-ovstage-ovphysx.py`): `ovstage 0.4.0` + `ovphysx 0.8.1` (`61/61` modules, **`488/488` GPU kernels**, 16-env Ant DirectGPU RL with `max_obs_err=0.0`, **unmodified official `rl_step_capture.py` hardware CUDA Graph capture + 20 replays PASS** via explicit HIP Graph `EventRecord`/`EventWait` capture nodes) + clean-room Vulkan `libradeon_pathtracer_engine.so` (`11.55–11.99 ms` / `83–87 FPS` @ 720p, zero `ovrtx`/OptiX 9). Next steps once 7.0 reaches beta: evaluate `isaacsim.rendering.lite.vk` (native Vulkan 1.3), build a clean-room `RendererConfig.provider_config` (`ISAACSIM_FULL_RTX_LIBRARY`) adapter over `libradeon_pathtracer_engine.so`, and track upstream PR [`vosen/ZLUDA#731`](https://github.com/vosen/ZLUDA/pull/731) for external-event graph capture nodes. |
| **4. Multi-Gen Radeon Community Matrix (RDNA2 / RDNA3.5 / RDNA4)** | Medium | Collect live `--report` + regression receipts across RDNA2 (`RX 6800/6900 XT`), RDNA3 (`RX 7900 XTX`), RDNA3.5 (`890M`/`8060S` Strix Halo — already verified), and RDNA4 (`RX 9070 XT`, `Radeon AI PRO R9700` 32 GB) in [`HARDWARE_COMPATIBILITY_MATRIX.md`](HARDWARE_COMPATIBILITY_MATRIX.md), plus track upstream Intel OIDN [`RenderKit/oidn#312`](https://github.com/RenderKit/oidn/issues/312) for RDNA3 HIP denoising. |
| **5. `v1.0.0` Graduation Criteria** | Milestone | Tag `v1.0.0` once: (a) green 17/17 hardware receipts exist on at least RDNA3 + RDNA3.5 + RDNA4, (b) upstream ZLUDA PR queue settles onto a stable release base, (c) Isaac Lab `v3.1/3.2` kitless RL + `HdRadeonPathTracer` C ABI v5 remain stable with zero breaking CLI/config changes, and (d) Ubuntu 24.04 + Arch prebuilt bundles and GHCR Docker images publish reproducibly from CI. |
