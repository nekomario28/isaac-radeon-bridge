# isaac-radeon-bridge

[![CI](https://github.com/nekomario28/isaac-radeon-bridge/actions/workflows/ci.yml/badge.svg)](https://github.com/nekomario28/isaac-radeon-bridge/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/nekomario28/isaac-radeon-bridge)](https://github.com/nekomario28/isaac-radeon-bridge/releases/latest)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
![Platform: Linux x86_64 · AMD Radeon](https://img.shields.io/badge/Platform-Linux%20x86__64%20%C2%B7%20AMD%20Radeon-ED1C24)

Run **NVIDIA Isaac Sim 6.0.1** (GUI Editor, **Vulkan Hardware Path Tracing**, **GPU PhysX 5**, Newton, ROS 2, and **Isaac Lab v3.0.0**) natively on **AMD Radeon Linux** using Mesa RADV Vulkan (`VK_KHR_ray_query`), ROCm/HIP, and patched ZLUDA — without an NVIDIA GPU and without spoofing unsupported RTX/DLSS/TensorRT capabilities.

| Real CAD USD + HDRI (`HdRadeonRendererPlugin`, RX 7800 XT) | Advanced MDL / MaterialX BSDFs (Aniso Metal · SSS · Clearcoat · Sheen) |
|---|---|
| ![TurtleBot3 Lime CAD USD rendered live in Isaac Sim 6.0.1 on RX 7800 XT](docs/assets/radeon-pathtracer-v3-turtlebot3-lime-rx7800xt.png) | ![Anisotropic metal, backlit SSS, dual-lobe clearcoat, and Charlie sheen on RX 7800 XT](docs/assets/radeon-pathtracer-mdl-advanced-rx7800xt.png) |

<details>
<summary>More live RX 7800 XT renders (Omniverse Warehouse MDL Path Tracing, v7.2 MaterialX/Multi-UV/UDIM, Kitless Isaac Lab Vulkan Path Tracer, Multi-Cam RL, Textured HDRI Lab, Animated 2-SPP, Studio Optics, Robotics Lab, Multi-Physics & Storm Shadows)</summary>

| Official Omniverse `full_warehouse.usd` (`3,471` MDL / `131` S3 textures / `141` BLASes, `~55 FPS` @ `realtime`) | Official Omniverse `small_warehouse_digital_twin.usd` (`100` MDL / `125` S3 textures / `117` BLASes, `~46 FPS` @ `realtime`) |
|---|---|
| ![Official Omniverse full_warehouse.usd path-traced with MDL textures on RX 7800 XT](docs/assets/radeon-pathtracer-full-warehouse-mdl-rx7800xt.png) | ![Official Omniverse small_warehouse_digital_twin.usd path-traced with MDL textures on RX 7800 XT](docs/assets/radeon-pathtracer-digital-twin-warehouse-rx7800xt.png) |

| `HdRadeonPathTracer v7.2` (MaterialX Graph · Multi-UV `st0`/`st1` · `<UDIM>` 4-Tile) | Kitless Isaac Lab v3.0.0 `RadeonPathTracerRenderer` (Zero-Copy Vulkan→HIP 4-AOV) |
|---|---|
| ![MaterialX multi-hop node graph, Multi-UV st0/st1 OpenPBR, and UDIM 4-tile lookup on RX 7800 XT](docs/assets/radeon-pathtracer-v72-materialx-udim-rx7800xt.png) | ![Kitless Isaac Lab v3.0.0 RadeonPathTracerRenderer 4-AOV showcase on RX 7800 XT](docs/assets/isaaclab-radeon-pathtracer-renderer-rx7800xt.png) |

| Multi-Camera Zero-Copy Vision-RL (`4 cams × 5 AOVs`, `5/5` ptr match, ROCm CNN) | 16-Env PhysX 5 GPU Complex-Mesh Manipulation RL (`convexDecomposition` vs concave `triangleMesh`) |
|---|---|
| ![4-camera zero-copy Vision-RL over HdRadeonPathTracer v7.1 on RX 7800 XT](docs/assets/multicam-zerocopy-vision-rl-rx7800xt.png) | ![16-env PhysX 5 GPU complex-mesh manipulation RL on RX 7800 XT](docs/assets/physx-mesh-manipulation-rl-rx7800xt.png) |

| Textured + Normal-Mapped HDRI Lab (`128 SPP` + OIDN, `0.94 s`, `0` FP16 spikes) | Animated 2-SPP + Split Diffuse/Specular NRD SVGF + Virtual MV + FXAA (`0` BLAS rebuilds, `39.2 FPS` Kit) |
|---|---|
| ![Textured normal-mapped HDRI showcase on RX 7800 XT](docs/assets/radeon-pathtracer-v2-textured-hdri-rx7800xt.png) | ![Animated 2-SPP Split NRD SVGF denoised frame on RX 7800 XT](docs/assets/radeon-pathtracer-v2-denoised-2spp.png) |

| 24-Light Animated Warehouse (`2 SPP` + Bounded ReSTIR-DI + Split SVGF, `28.6 FPS` / `556 FPS` conv) | Studio Optics (`1.33 s` — Chrome, Glass, Gold + OIDN) |
|---|---|
| ![24-light animated warehouse with spatiotemporal ReSTIR-DI on RX 7800 XT](docs/assets/radeon-pathtracer-v5-warehouse-24lights-2spp.png) | ![Studio optics showcase on RX 7800 XT](docs/assets/radeon-pathtracer-studio-rx7800xt.png) |

| Robotics Lab Manipulator (`1.12 s` — 128 SPP + OIDN) | Multi-Physics `step 75` (Hydra Storm + Newton) |
|---|---|
| ![Robotics manipulator showcase on RX 7800 XT](docs/assets/radeon-pathtracer-robot-rx7800xt.png) | ![Step 75](docs/assets/showcase-multiphysics-step75.png) |

| Multi-Physics `step 0` | `step 20` (cloth + fluid) | Storm `ShadowAPI` ON + Normal Map |
|---|---|---|
| ![Step 0](docs/assets/showcase-multiphysics-step0.png) | ![Step 20](docs/assets/showcase-multiphysics-step20.png) | ![Shadows ON](docs/assets/storm-shadows-on-normal-map.png) |

| Storm `ShadowAPI` OFF | Sun Rotated (`+38° → -38°`) |
|---|---|
| ![Shadows OFF](docs/assets/storm-shadows-off.png) | ![Sun rotated](docs/assets/storm-shadows-sun-rotated.png) |

</details>

---

## Quick Start

### 1. Prerequisite: NVIDIA Isaac Sim 6.0.1
`isaac-radeon-bridge` does not redistribute NVIDIA binaries. Install Isaac Sim 6.0.1 via any official method:
- **Standalone archive (recommended):** extract NVIDIA's Linux archive to `~/isaacsim` (or pass `--isaac-root /path/to/isaacsim` below),
- **Python pip (Python 3.12 venv):** `pip install "isaacsim[all,extscache]==6.0.1.*" --extra-index-url https://pypi.nvidia.com`, or
- **[Docker](#docker)** (no host ROCm or Vulkan user-space libraries needed).

### 2. One-Command Setup
```bash
git clone https://github.com/nekomario28/isaac-radeon-bridge.git
cd isaac-radeon-bridge
./install.sh
```
`./install.sh` checks your AMD GPU/drivers, installs missing host build/Vulkan packages, fetches the verified prebuilt Radeon bundle (~10 s on Arch/CachyOS ROCm 7 and Ubuntu 24.04 ROCm 6.4; falls back to local build otherwise), exposes `isaacsim` / `isaac-sim` / `isaac-python` in `~/.local/bin`, and wires reversible drop-in scripts inside `~/isaacsim` (originals are backed up as `*.nvidia-orig` and restored cleanly with `./install.sh --uninstall`).

### 3. Launch (Identical to Official NVIDIA Isaac Sim)
```bash
cd ~/isaacsim
./isaac-sim.sh                                                   # Full GUI Editor (Radeon Path Tracer ON; --storm for raster)
./python.sh standalone_examples/api/isaacsim.core.experimental.api/add_cubes.py
./isaac-sim.newton.sh --radeon-pathtracer                        # Full GUI Editor with Newton GPU Physics + Vulkan Path Tracer (`--storm` for raster)
source setup_python_env.sh                                       # Enable plain `python my_script.py` in this shell

# Or launch from any directory:
isaacsim                                                         # Launch GUI Editor
isaac-python path/to/your_script.py                              # Run unmodified scripts (--newton / --storm supported)
```

For **official NVIDIA Isaac Lab v3.0.0** RL training on Radeon, run `./scripts/run-isaaclab-radeon.sh --bootstrap` (see [`docs/ISAACLAB_ON_RADEON.md`](docs/ISAACLAB_ON_RADEON.md)).

---

## System Requirements & Capability Matrix

- **OS:** Linux x86_64 (Ubuntu 22.04/24.04, Arch/CachyOS, Fedora 40+). Windows and macOS are not supported.
- **GPU:** AMD Radeon RX 6000 (RDNA2), RX 7000 (RDNA3), RX 9000 / AI PRO R9700 (RDNA4), Ryzen 7000/8000/AI APUs (hardware-verified on RX 7800 XT; see [`docs/HARDWARE_COMPATIBILITY_MATRIX.md`](docs/HARDWARE_COMPATIBILITY_MATRIX.md)).
- **Drivers:** Mesa RADV (kernel/Mesa built-in) + ROCm HIP (optional; required for GPU-PhysX, Warp, Newton, and Isaac Lab).

| Subsystem | Status | Implementation |
|---|---|---|
| **Hardware Path Tracing** | Supported | Clean-room Hydra delegate (`HdRadeonRendererPlugin`, Vulkan `VK_KHR_ray_query` v7.3) + standalone zero-USD C ABI v5 (`libradeon_pathtracer_engine.so`): **1080p Catmull-Rom + contrast/noise-gated RCAS spatial upscaling (`~100–104 FPS`, `1.91–1.95×` over native)**, **GPU OpenCV Pinhole & Equidistant Fisheye camera distortion, `clippingRange`, spotlight `shaping:focus`, `leftHanded` winding, & live GUI Render Settings (`realtime`/`fast`/`balanced`/`production`/`cinematic`)**, **Omniverse Warehouse MDL/UE4/OmniPBR/OmniGlass direct extraction (`full_warehouse.usd` `~52 FPS` / `small_warehouse_digital_twin.usd` `~42 FPS` @ `realtime`) with `1024` bindless texture slots, stage-switch texture reclamation & 64-bit content-hash BLAS deduplication**, **`33.6%` RADV Vulkan BLAS compaction**, **`0.81 ms` deformable/UsdSkel BLAS refit**, double-buffered ping-pong zero-copy `GetResource()`, 5-AOV Vulkan→HIP/ZLUDA zero-copy `OPAQUE_FD` export with fail-closed PCI BDF coherence & monotonic AOV generations, MaterialX multi-hop node graphs (`StandardSurface`/`OpenPBR`, `ND_tiledimage`/`ND_place2d`/`ND_multiply`/`ND_normalmap`/`ND_separate`), Multi-UV (`st0`/`st1`), `<UDIM>` multi-tile textures, NRD-style Split Diffuse/Specular 5-pass SVGF (projective `1/z` oblique-floor tangent-plane depth, Pass-0 moment variance + neighbor firefly clamping, macro-blended normal G-buffer, mirror/clear-glass preservation, frosted-glass & glossy-floor filtering) + Virtual Motion Vectors + scaled FXAA 3.11 + converged `>= 64 SPP` auto OIDN 2.x (trace-resolution scratch + Catmull-Rom upscale + 2-run determinism guard + quality selector), zero-collision `hashU32` RNG, bounded spatiotemporal ReSTIR-DI (512-light CDF, emissive dedup) & unbiased ReSTIR-GI with Bitterli Eq. 49 Pairwise-MIS Spatial Reuse, Emissive Mesh Light NEE, `CylinderLight`/`PortalLight`, Ortho/DoF, `BasisCurves`/`Points`, **8/8 AMD-native Replicator SDG annotators** |
| **Rasterizer & Shadows** | Supported | OpenUSD Hydra Storm + 2048×2048 Soft-PCF shadow maps + Session-Layer photometric normalization (`--storm`) |
| **GPU-PhysX & Newton** | Supported | **Tier 1 (Kernel/ABI):** 485/485 stock PhysX 5 GPU kernels compiled/resolved across 61 modules, 50/50 `libPhysXGpu_64.so` symbols · **Tier 2 (Subsystem):** 6/6 PhysX 5 GPU (ZLUDA) vs local CPU parity + `0.0` GPU determinism drift, 6/6 GPU mesh-to-mesh collisions (`convexHull`/`convexDecomposition`/`triangleMesh`/`sdf`), `omni.physx.tensors` (`ArticulationView`/`RigidContactView`), `PxPBDParticleSystem` · **Tier 3 (App E2E):** 16-env GPU mesh-manipulation RL (`1,740 env-steps/s`), Kit + PhysX + PointInstancer + PathTracer viewport soaks, Newton GPU cloth/MPM/CUDA Graph + Session-Layer zero-extent collider auto-sanitization |
| **Sensors, Replicator & ROS 2** | Supported | Official C++ `isaacsim.ros2.bridge` + upgraded OmniGraph router (`PointCloud2`, PathTracer RGB, distortion `CameraInfo`, `SDGPipeline` gate), **Isaac Sim 6.0.1 `isaacsim.sensors.experimental.rtx` (`RtxCamera`/`CameraSensor`/`TiledCameraSensor`/`Lidar`/`LidarSensor`, Warp `cuda:0` & `out=`) & `omni.replicator.core` SDG (`DiskBackend`/`BasicWriter`/`rep.functional`, real Session-Layer `UsdRender.Product` prims)**, Vulkan Ray-Query Camera/LiDAR routing, reusable zero-copy multi-camera `HdRadeonPathTracer` → ROCm PyTorch tensor bridge (`4 cams × 5 AOVs`), ROS 2 Rolling `dma-buf` zero-copy IPC, Nav2 & MoveIt 2 |
| **Isaac Lab v3.0.0 RL** | Supported | Native PyTorch ROCm ↔ Warp ZLUDA zero-copy VRAM (`rsl_rl`, `skrl`, `rl_games`, `stable-baselines3`) with **hardware CUDA Graph replay ON by default** (**`302,811 steps/s`** @ 8,192-env Cartpole, 9/9 live task matrix including Rough Go2/ANYmal-D, G1 Humanoid, Shadow Hand, Coupled MJWarp+VBD Soft/Cable/Cloth via ZLUDA Patch `0012`) plus both `NewtonWarpRendererCfg` (default) and native kitless Vulkan **`RadeonPathTracerRendererCfg`** (`ISAAC_RADEON_RENDERER=pathtracer`) |
| **NVIDIA OptiX / `omni.hydra.rtx` / DLSS / TensorRT / NVENC** | Unsupported | Replaced by Vulkan/Hydra equivalents above; never spoofed |

---

## Architecture

```mermaid
flowchart LR
  App["Isaac Sim 6.0.1 / Isaac Lab v3.0.0<br/>(unmodified scripts & GUI)"]
  App --> Render["Rendering<br/>HdRadeonPathTracer (VK_KHR_ray_query + OIDN)<br/>or Hydra Storm + Shadow Shim"]
  App --> Physics["GPU Physics & RL<br/>Patched ZLUDA (13 patches) → ROCm HIP<br/>PhysX 5 (485/485) · Newton CUDA Graph · PyTorch ROCm"]
  App --> Sensors["Sensors & ROS 2<br/>Vulkan Ray-Query P17 (Camera / LiDAR / AOVs)<br/>isaacsim.ros2.bridge + DMA-BUF Zero-Copy"]
  Render --> GPU["AMD Radeon Linux<br/>Mesa RADV Vulkan + ROCm/KFD"]
  Physics --> GPU
  Sensors --> GPU
```

---

## Docker

Run headless or GUI Isaac Sim inside Ubuntu 24.04 without host ROCm or Vulkan user-space libraries (only standard Linux `/dev/dri` and `/dev/kfd` passthrough):

```bash
# Pull prebuilt overlay image (or build locally with docker/Dockerfile.isaac-radeon-overlay)
docker pull ghcr.io/nekomario28/isaac-radeon-bridge:latest

# One-line wrapper (auto-passes /dev/dri, /dev/kfd, caches, $PWD -> /workspace, and X11 GUI)
./scripts/docker-isaac.sh isaac-sim.sh
./scripts/docker-isaac.sh isaac-python /isaac-sim/standalone_examples/api/isaacsim.ros2.bridge/clock.py --headless
./scripts/docker-isaac.sh                                        # Interactive container shell
```

See [`docker/compose.yml`](docker/compose.yml) for `docker compose` workflows and persistent Kit/ZLUDA cache volumes.

---

## Measured RX 7800 XT Benchmarks & Validation Tiers

All results below were measured on an **AMD Radeon RX 7800 XT** (`16 GiB`, RDNA3 `gfx1101`, `1002:747e`) + Ryzen 7 9800X3D, Linux `7.3.9`, Mesa `26.3.1–26.3.2` RADV, ROCm `10.2.0` (`torch 2.11.0+rocm7.1`), against **Isaac Sim 6.0.1** and **Isaac Lab v3.0.0**.

Results are separated into three explicit tiers — **Tier 1 (Kernel/ABI compile & symbol resolution)**, **Tier 2 (Subsystem & numerical parity)**, and **Tier 3 (Application-level E2E)** — with full scene/robot/collision/physics/VRAM/methodology details in **[`docs/BENCHMARKS_AND_METHODOLOGY.md`](docs/BENCHMARKS_AND_METHODOLOGY.md)**. Wrap any reproducer with `python3 scripts/bench-telemetry.py -- <cmd>` to capture live AMD DRM `gpu_busy_percent`, peak VRAM, SCLK, temperature, and power JSON receipts on your machine.

| Tier | Workload & Scene Complexity | Exact Config (`Res / SPP / Envs / dt / Mode`) | Measured Result & VRAM | Reproducer |
|---|---|---|---|---|
| **T1 · Kernel/ABI** | **Stock PhysX 5 GPU Modules & Symbols** (`libPhysXGpu_64.so`, `61` fatbins) | Standalone `cuModuleLoadDataEx` + `cuModuleGetFunction`, `--strict-functions`, **Headless** *(proves PTX→RDNA3 compile & bind, not full-scene execution)* | **`61/61` modules**, **`485/485` kernels resolved**, **`50/50` `cu*` symbols** | [`scripts/probe-zluda-physx-modules.py`](scripts/probe-zluda-physx-modules.py) |
| **T2 · Subsystem** | **PhysX 5 GPU (ZLUDA) vs Local CPU Parity & Determinism** (6 scenes: sphere bounce, sliding box, 4-box stack + `RigidContactView`, 2-DoF PD arm + passive pendulum, `480-tri` `convexDecomposition` torus vs concave `triangleMesh` bowl, 2× GPU repeat) | `enableGPUDynamics=True`, `broadphase=GPU` vs `MBP`, `solver=TGS`, `dt=1/60 s`, `CCD=False`, `90–120` steps, `1` env, **Headless** *(CPU ref, not NVIDIA GPU)* | **6/6 PASS**: ballistics `2e-6 m` max err; stack force `39.323 N` vs CPU `39.249 N` (`0.188%`); arm `q0` RMSE `1.2e-4 rad`; mesh final `z` err `1e-5 m`; repeat **`0.0` drift** | [`scripts/probe-physx-gpu-vs-cpu-parity.py`](scripts/probe-physx-gpu-vs-cpu-parity.py) |
| **T2 · Subsystem** | **PhysX 5 GPU Mesh-to-Mesh Collisions** (6 non-convex cases: `convexHull`, `convexDecomposition`, `sdf@64`, `triangleMesh`, 36 mixed bodies into `1,152-tri` bowl) | `TGS + GPU broadphase`, `dt=1/60 s`, `90–180` updates/case, isolated subprocesses, **Headless** | **6/6 PASS**, `0` contact buffer overflows, `0` GPU page faults | [`scripts/probe-zluda-physx-mesh-collisions.py`](scripts/probe-zluda-physx-mesh-collisions.py) |
| **T2 · Subsystem** | **Path Tracer `v7.3` 1080p Upscaling, BLAS Compaction & Refit** (`8,608 tris`: 6,144-tri sphere + 2,450-tri deformable cloth + PBR box + floor, 4 tex + HDRI, 1 light) | `1920×1080` (`1.0×` vs `0.67×` trace `1286×724` + Catmull-Rom + RCAS), `1 SPP`, `3` bounces, SVGF, kitless C ABI, **Headless** | Native **`18.82 ms` (`53.1 FPS`)** → Upscaled **`9.63 ms` (`103.8 FPS`, `1.95×`)**; BLAS compaction **`33.61%` BVH VRAM saved** (`1.37→0.91 MB`); cloth refit **`0.808 ms`** | [`scripts/probe-pathtracer-v73-and-kitless-v2.py`](scripts/probe-pathtracer-v73-and-kitless-v2.py) |
| **T2 · Subsystem** | **Path Tracer `v7.2` 1080p Multi-Light + Glass & ReSTIR-GI Spatial Parity** (`12` area/sphere lights + glass/chrome + moving cube; 2-room `6 cm` partition Cornell scene) | `1920×1080` (`1.0×`), `2`/`4 SPP`, `6` bounces, SVGF (OIDN OFF), `40` frames; ReSTIR-GI @ `512×384` `4 SPP` raw MC (`denoiser=off`), **Headless** | 1080p GPU **`25.02 ms` (`40.0 FPS`)** @ 2 SPP / **`36.98 ms` (`27.0 FPS`)** @ 4 SPP (`0` BLAS rebuilds); ReSTIR-GI **`−68.5%`** HF noise, **`+6.63 dB`** PSNR, **`1.027`** energy ratio, **`0.000`** light leak (`+0.09 ms`) | [`scripts/probe-radeon-pathtracer-v72-materialx-udim-1080p.py`](scripts/probe-radeon-pathtracer-v72-materialx-udim-1080p.py) · [`probe-radeon-pathtracer-restir-gi-spatial.py`](scripts/probe-radeon-pathtracer-restir-gi-spatial.py) |
| **T3 · App E2E** | **Official Omniverse Warehouse MDL Path Tracing + Newton GPU** (`full_warehouse.usd`: `3,471` MDL / `131` S3 tex / `141` BLASes; `small_warehouse_digital_twin.usd`: `100` MDL / `125` tex / `117` BLASes + `0.6 m` Newton drop) | `1047×580`, `realtime` (`0.67×`, `2 SPP`, `4` bounces, SVGF+RCAS+FXAA, auto-OIDN `>=64 SPP`), `40` moving-cam frames, **Headless Kit viewport** | `full_warehouse` **`52.15 FPS`** (`19.17 ms`), `digital_twin` **`42.05 FPS`** (`23.78 ms`), Newton drop `z=0.2999 m` & Reset `2.0 m`; `v0.7.15` `digital_twin` `floor_right_specular` `sp>10` **`96.8→0.0` (`−100%`)**, `hp2` **`−60.6%`** | [`scripts/probe-warehouse-mdl-pathtracer.py`](scripts/probe-warehouse-mdl-pathtracer.py) |
| **T3 · App E2E** | **Kit + GPU PhysX 5 + Articulations + PointInstancer + Path Tracer Soaks** (`8` articulations + `256` inst; `1,024` rotated warehouse inst + `8` AMRs; `2,048` inst / `3.10M` tris C ABI) | `1280×720`, `balanced` (`4 SPP`, `1.0×`, `300` frames) / `2 SPP` C ABI (`200` TLAS updates), **Headless Kit viewport** | 300-frame soak **`77.0 avg FPS`** (**`2929.95→2926.22 MB` VRAM**); 1,024-inst **`32.7–34.3 ms`** (**`2541.62→2541.62 MB` VRAM**); 2,048-inst **`19.28 ms`** (`0.219 ms` TLAS, **`2868.1 MB` flat VRAM**) | [`docs/BENCHMARKS_AND_METHODOLOGY.md`](docs/BENCHMARKS_AND_METHODOLOGY.md#52-full-kit--physx-5-gpu--articulations--pointinstancer--path-tracer-viewport-soaks) |
| **T3 · App E2E** | **16-Env PhysX 5 GPU Complex-Mesh Manipulation RL** (`16`× `200-tri` concave `triangleMesh` tray + `320-tri` `convexDecomposition` torus + **rigid cylindrical pusher** + PyTorch ROCm MLP — *non-articulated pusher; see Isaac Lab row for Franka/Shadow Hand/Go2/G1*) | `TGS + GPU broadphase`, `dt=1/60 s`, `16` envs, `24` eps × `45` steps (`17,280` env-steps) + `640×360` `4 SPP` showcase, **Headless** | **`1,740.3 env-steps/s`** (`9.93 s`), reward `−0.4716 → −0.2047`, goal dist `0.3768 → 0.053 m`, `0` GPU faults | [`scripts/probe-physx-mesh-manipulation-rl.py`](scripts/probe-physx-mesh-manipulation-rl.py) · [Card 1](docs/BENCHMARKS_AND_METHODOLOGY.md#benchmark-card-1-gpu-physx-5-complex-mesh-manipulation-rl) |
| **T3 · App E2E** | **Official NVIDIA Isaac Lab `v3.0.0` RL Matrix** (`Cartpole`, `Shadow Hand`, `Franka`, `Rough Go2`/`ANYmal-D`, `G1`, `MJWarp+VBD` Soft/Cable/Cloth, `Cartpole-Camera` Vulkan Path Tracer) | `newton_mjwarp` / `newton_vbd`, **CUDA Graph ON** (`use_cuda_graph=True`), `16`–`8,192` envs, `rsl_rl`/`rl_games`/`skrl`/`sb3`, **Headless** | **9/9 PASS**: Cartpole **`302,811 steps/s`** (`8,192` envs); Shadow Hand **`8,696`**, Go2 **`6,132`**, G1 **`4,485`** (`256` envs); 16-env `160×160` Vulkan Vision-RL **`1,259.5 env-steps/s`** (`1.217 ms` atlas, **`2299.46 MB` flat VRAM**) | [`docs/ISAACLAB_ON_RADEON.md`](docs/ISAACLAB_ON_RADEON.md) |
| **T3 · App E2E** | **Unmodified Official Isaac Sim SDG, Sensors, ROS 2, & Nav2** (`camera_annotator_devices`, `camera_opencv_*`, `sdg_getting_started_01`, `camera_periodic`, `rtx_lidar`, Nav2) | Unmodified official scripts + separate-process `rclpy` subscribers; P17 Vulkan Ray-Query + P22 `dma-buf` 2-process IPC, **Headless** | **PASS**: `/rgb` `1280×720`, `/depth` `32FC1`, `/point_cloud` `5,760` pts, `/scan` `360` rays delivered live; P22 `1 MiB` `dma-buf` **`0.053 ms`**; Nav2 closed-loop **PASS** | [`scripts/probe-nav2-closed-loop-radeon.py`](scripts/probe-nav2-closed-loop-radeon.py) · [`scripts/run-p22-two-process-ipc.sh`](scripts/run-p22-two-process-ipc.sh) |

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `/dev/kfd` permission denied | User not in `video`/`render` groups | `sudo usermod -aG video,render "$USER"` and re-login |
| `Isaac Sim installation not found` | Custom path or inactive venv | `./install.sh --isaac-root /path/to/isaacsim` or `source .venv/bin/activate` |
| `cudaErrorSymbolNotFound` in `isaac-python` `torch` | Bundled `torch+cu128` is SASS-only (0 PTX) | Run `./scripts/setup-radeon-env.sh --install-rocm-torch` (auto-loaded in-process by `isaac-python` / `./python.sh`; opt out with `ISAAC_RADEON_DISABLE_ROCM_TORCH=1`) |
| iGPU picked instead of dGPU | Multiple AMD GPUs present | Override with `ISAAC_RADEON_VK_DEVICE=1002:XXXX` (single-GPU is default; `ISAAC_RADEON_ALLOW_MULTI_GPU=1` to opt out) |
| RDNA2 skipped by ROCm | ISA target mismatch | Auto-set by `common-env.sh`; manually `export HSA_OVERRIDE_GFX_VERSION=10.3.0` |
| Run without ROCm / ZLUDA | CPU-only physics desired | `ISAAC_RADEON_DISABLE_ZLUDA=1 ./isaac-sim.sh` |
| Restore untouched NVIDIA scripts | Reverting in-place drop-in wrappers | `./install.sh --uninstall` |

---

## Documentation & Verification

- [`docs/BENCHMARKS_AND_METHODOLOGY.md`](docs/BENCHMARKS_AND_METHODOLOGY.md) — Three-tier validation taxonomy (Kernel / Subsystem / Application), exact scene/physics/render parameters, VRAM receipts & reproducibility guide
- [`docs/INSTALL_AND_TROUBLESHOOTING.md`](docs/INSTALL_AND_TROUBLESHOOTING.md) — Distro setup (Ubuntu, Fedora, Arch/CachyOS) & troubleshooting
- [`docs/HARDWARE_COMPATIBILITY_MATRIX.md`](docs/HARDWARE_COMPATIBILITY_MATRIX.md) — RDNA2 / RDNA3 / RDNA3.5 / RDNA4 hardware verification matrix
- [`docs/ISAACLAB_ON_RADEON.md`](docs/ISAACLAB_ON_RADEON.md) — Official NVIDIA Isaac Lab v3.0.0 training guide
- [`docs/ZLUDA_UPSTREAM_PATCHES.md`](docs/ZLUDA_UPSTREAM_PATCHES.md) — 13 atomic upstream-ready ZLUDA patches & `vosen/ZLUDA` PR queue
- [`docs/CURRENT_STATUS.md`](docs/CURRENT_STATUS.md) — Full hardware receipts & capability boundaries
- [`CHANGELOG.md`](CHANGELOG.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md)

One-command verification (offline or live AMD Radeon hardware):
```bash
# Zero-GPU offline/static/unit/ZLUDA patch-series gates (~8s)
./scripts/run-radeon-regression-suite.sh --offline

# Offline + core live Radeon hardware gates (Kitless PathTracer, Isaac Lab CUDA Graph, GPU PhysX mesh, PathTracer v7.2)
./scripts/run-radeon-regression-suite.sh --quick

# Full suite (adds Official Compat, Storm Visual Fidelity, ReSTIR-GI Spatial, Multi-Cam Zero-Copy RL)
./scripts/run-radeon-regression-suite.sh --full --json-summary /tmp/radeon-receipt.json

# Wrap any single probe to log live AMD DRM GPU utilization %, peak VRAM MiB, SCLK, temp & power
python3 scripts/bench-telemetry.py -- ./python.sh -B scripts/probe-warehouse-mdl-pathtracer.py
```

## License

Original source code and documentation are licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)). NVIDIA Isaac Sim, OpenUSD, Newton, and Warp remain subject to their respective upstream licenses and are not redistributed here.
