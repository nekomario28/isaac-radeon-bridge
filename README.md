# isaac-radeon-bridge

[![CI](https://github.com/nekomario28/isaac-radeon-bridge/actions/workflows/ci.yml/badge.svg)](https://github.com/nekomario28/isaac-radeon-bridge/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/nekomario28/isaac-radeon-bridge)](https://github.com/nekomario28/isaac-radeon-bridge/releases/latest)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
![Platform: Linux x86_64 · AMD Radeon](https://img.shields.io/badge/Platform-Linux%20x86__64%20%C2%B7%20AMD%20Radeon-ED1C24)

Run **NVIDIA Isaac Sim 6.2.0** (GUI Editor, **Vulkan Hardware Path Tracing**, **GPU PhysX 5**, Newton, ROS 2) and **Isaac Lab v3.0.0 / v3.1.0** natively on **AMD Radeon Linux** using Mesa RADV Vulkan (`VK_KHR_ray_query` + `VK_KHR_cooperative_matrix`), ROCm/HIP, and patched ZLUDA. **No NVIDIA GPU required, and no spoofing of unsupported OptiX/RTX/DLSS/TensorRT APIs.**

<p align="center">
  <img src="docs/assets/demo-preview-rx7800xt.gif" alt="Live RX 7800 XT capture: official Omniverse full_warehouse.usd path tracing, 16x Unitree Go2 quadrupeds, and 16x Franka Panda arms in Isaac Lab v3.1.0" width="760">
  <br>
  <sub>Live unedited capture on AMD Radeon RX 7800 XT (Linux): official Omniverse <code>full_warehouse.usd</code> (3,471 MDL materials), 16× Unitree Go2 quadrupeds (6.38M tris), and 16× Franka Panda arms (2.17M tris) running under Newton CUDA Graphs + clean-room Vulkan Ray-Query path tracing.</sub>
</p>

<!-- RECEIPT:hero_kpi_row -->
| **54.8 FPS** | **302,811 steps/s** | **485 / 485 Kernels** | **~10 sec Setup** |
<!-- /RECEIPT -->
|---|---|---|---|
| Official `full_warehouse.usd` (`realtime`, RX 7800 XT) | Unmodified Isaac Lab RL (`8,192` envs, CUDA Graphs ON) | Stock PhysX 5 GPU (`17/17` Isaac Sim 6.2.0 gates PASS) | Prebuilt Ubuntu 24.04 & Arch bundles + Docker |

**Works across AMD Radeon dGPUs & high-RAM APUs (Linux x86_64):**
- **Clean-room Vulkan Path Tracer (`HdRadeonPathTracer v8.1` + kitless C ABI v5):** real-time `VK_KHR_ray_query` rendering with Omniverse MDL/UE4/MaterialX/`<UDIM>` textures, FP16 WMMA neural denoiser v2 (RDNA2 ALU fallback), TAAU/DLAA (`80.6 FPS` @ 1080p), opt-in `wmma-rr` Ray Reconstruction (`80.7 FPS` @ 580p / `36.2 FPS` @ 1080p on `full_warehouse.usd`), OpenCV pinhole/fisheye lenses, and zero-copy Vulkan→HIP AOV tensors.
- **Unmodified Isaac Sim 6.2.0 GA & Isaac Lab v3.0 / v3.1:** full GPU PhysX 5 (`6/6` non-convex mesh collisions, `6/6` GPU-vs-CPU parity with `0.0` determinism drift), Newton & MuJoCo-Warp CUDA Graphs (`Unitree Go2`, `G1`, `Franka`, `Shadow Hand`, `Cartpole`), plus drop-in `isaacsim.sensors.experimental.rtx`, `omni.replicator.core` SDG, `isaacsim.ros2.bridge`, and Nav2.
- **Built for RX 6000 / 7000 / 9000 & Ryzen AI MAX+ (Strix Halo 8060S):** unified-memory GTT fallback, tier-aware auto-scaling, and reversible `./install.sh` (never redistributes NVIDIA binaries). **Help expand the GPU matrix:** run `./isaac-sim.compatibility_check.sh --report` and paste the output into a [Hardware Report issue](https://github.com/nekomario28/isaac-radeon-bridge/issues/new?template=hardware_report.yml).

<details>
<summary>More live RX 7800 XT renders (Warehouse Stills, TurtleBot3 CAD USD, Advanced MDL BSDFs, MaterialX/UDIM, Kitless Isaac Lab Path Tracer, Multi-Cam RL, PhysX Mesh RL, Studio Optics & Storm Shadows)</summary>

| Official Omniverse `full_warehouse.usd` (`54.8 FPS` on 6.2.0 @ `realtime`, RX 7800 XT) | Official Omniverse `small_warehouse_digital_twin.usd` (`48.7 FPS` on 6.2.0 @ `realtime`, RX 7800 XT) |
|---|---|
| ![Official Omniverse full_warehouse.usd path-traced with MDL textures on RX 7800 XT](docs/assets/radeon-pathtracer-full-warehouse-mdl-rx7800xt.png) | ![Official Omniverse small_warehouse_digital_twin.usd path-traced with MDL textures on RX 7800 XT](docs/assets/radeon-pathtracer-digital-twin-warehouse-rx7800xt.png) |

| Real CAD USD + HDRI (`HdRadeonRendererPlugin`) | Path Tracer v8.0 (`VK_KHR_cooperative_matrix` WMMA Neural + Post-FX + ReSTIR-Spec) |
|---|---|
| ![TurtleBot3 Lime CAD USD rendered live in Isaac Sim on RX 7800 XT](docs/assets/radeon-pathtracer-v3-turtlebot3-lime-rx7800xt.png) | ![Path Tracer v8.0 WMMA Neural Denoiser and Physical Post-FX on RX 7800 XT](docs/assets/radeon-pathtracer-v8-wmma-postfx-rx7800xt.png) |

| Advanced MDL / MaterialX BSDFs (Aniso · SSS · Clearcoat · Sheen) | MaterialX Node Graph · Multi-UV `st0`/`st1` · `<UDIM>` 4-Tile |
|---|---|
| ![Anisotropic metal, backlit SSS, dual-lobe clearcoat, and Charlie sheen on RX 7800 XT](docs/assets/radeon-pathtracer-mdl-advanced-rx7800xt.png) | ![MaterialX multi-hop node graph, Multi-UV st0/st1 OpenPBR, and UDIM 4-tile lookup on RX 7800 XT](docs/assets/radeon-pathtracer-v72-materialx-udim-rx7800xt.png) |

| Kitless Isaac Lab v3.1 + Official SmolVLA 450M (`16/16 = 100%` Top+Wrist Closed-Loop Lift, [HF Model](https://huggingface.co/nekomario28/isaac-radeon-franka-smolvla-demo)) | Kitless Isaac Lab v3.1 + LeRobot ACT Policy (`16/16 = 100%` RGB-Only Closed-Loop Lift, [HF Model](https://huggingface.co/nekomario28/isaac-radeon-franka-act-demo)) |
|---|---|
| ![Kitless Isaac Lab v3.1 + Official SmolVLA 450M Top+Wrist closed-loop Franka cube lift on RX 7800 XT](docs/assets/isaaclab-smolvla-closed-loop-rx7800xt.png) | ![Kitless Isaac Lab v3.1 + LeRobot ACT closed-loop RGB-only Franka cube lift on RX 7800 XT](docs/assets/isaaclab-lerobot-vla-closed-loop-rx7800xt.png) |

| Kitless Isaac Lab v3.0.0 `RadeonPathTracerRenderer` (4-AOV Zero-Copy) | Multi-Camera Zero-Copy Vision-RL (`4 cams × 5 AOVs`, ROCm CNN) |
|---|---|
| ![Kitless Isaac Lab v3.0.0 RadeonPathTracerRenderer 4-AOV showcase on RX 7800 XT](docs/assets/isaaclab-radeon-pathtracer-renderer-rx7800xt.png) | ![4-camera zero-copy Vision-RL over HdRadeonPathTracer v7.1 on RX 7800 XT](docs/assets/multicam-zerocopy-vision-rl-rx7800xt.png) |

| 16-Env PhysX 5 GPU Complex-Mesh Manipulation RL (`convexDecomposition` vs `triangleMesh`) | Textured + Normal-Mapped HDRI Lab (`128 SPP` + OIDN, `0.94 s`) |
|---|---|
| ![16-env PhysX 5 GPU complex-mesh manipulation RL on RX 7800 XT](docs/assets/physx-mesh-manipulation-rl-rx7800xt.png) | ![Textured normal-mapped HDRI showcase on RX 7800 XT](docs/assets/radeon-pathtracer-v2-textured-hdri-rx7800xt.png) |

| 24-Light Animated Warehouse (`2 SPP` + ReSTIR-DI + Split SVGF) | Studio Optics (`1.33 s` — Chrome, Glass, Gold + OIDN) |
|---|---|
| ![24-light animated warehouse with spatiotemporal ReSTIR-DI on RX 7800 XT](docs/assets/radeon-pathtracer-v5-warehouse-24lights-2spp.png) | ![Studio optics showcase on RX 7800 XT](docs/assets/radeon-pathtracer-studio-rx7800xt.png) |

| Robotics Lab Manipulator (`1.12 s` — 128 SPP + OIDN) | Multi-Physics `step 75` (Hydra Storm + Newton) |
|---|---|
| ![Robotics manipulator showcase on RX 7800 XT](docs/assets/radeon-pathtracer-robot-rx7800xt.png) | ![Step 75](docs/assets/showcase-multiphysics-step75.png) |

| Storm `ShadowAPI` ON + Normal Map | Storm `ShadowAPI` OFF |
|---|---|
| ![Shadows ON](docs/assets/storm-shadows-on-normal-map.png) | ![Shadows OFF](docs/assets/storm-shadows-off.png) |

| Sun Rotated (`+38° → -38°`) | |
|---|---|
| ![Sun rotated](docs/assets/storm-shadows-sun-rotated.png) | |

</details>

---

## Quick Start

### 1. Prerequisite: NVIDIA Isaac Sim 6.2.0
`isaac-radeon-bridge` does not redistribute NVIDIA binaries. Install Isaac Sim 6.2.0 via any official method:
- **Standalone archive (recommended):** extract NVIDIA's Linux archive to `~/isaacsim` (or pass `--isaac-root /path/to/isaacsim`),
- **Python pip (Python 3.12 venv):** `pip install "isaacsim[all,extscache]==6.2.0.*" --extra-index-url https://pypi.nvidia.com`, or
- **[Docker](#docker)** (no host ROCm or Vulkan user-space libraries needed).

### 2. One-Command Setup (~10 s with Prebuilt Bundles)
```bash
git clone https://github.com/nekomario28/isaac-radeon-bridge.git
cd isaac-radeon-bridge
./install.sh
```
`./install.sh` checks your AMD GPU/drivers, fetches the verified prebuilt Radeon bundle (Arch/CachyOS ROCm 7 and Ubuntu 24.04 ROCm 6.4; falls back to local build otherwise), exposes `isaacsim` / `isaac-python` in `~/.local/bin`, and wires reversible wrappers in `~/isaacsim` (restored cleanly via `./install.sh --uninstall`).

### 3. Launch (Identical to Official NVIDIA Isaac Sim)
```bash
cd ~/isaacsim
./isaac-sim.sh                                                   # Full GUI Editor (Vulkan Path Tracer ON; --storm for raster)
./isaac-sim.newton.sh --radeon-pathtracer                        # Full GUI Editor with Newton GPU Physics + Vulkan Path Tracer
./python.sh standalone_examples/api/isaacsim.core.experimental.api/add_cubes.py
source setup_python_env.sh                                       # Enable plain `python my_script.py` in this shell

# Or from any directory:
isaacsim
isaac-python path/to/your_script.py
```

For **official NVIDIA Isaac Lab v3.1.0** (or `ISAACLAB_TAG=v3.0.0`) kitless RL & visuomotor/VLA training on Radeon, run `./scripts/run-isaaclab-radeon.sh --bootstrap`, then `./scripts/run-isaaclab-radeon.sh demo-vla all` for the 1-command LeRobot ACT demo or `--bootstrap-lerobot` + `demo-vla all --policy smolvla --wrist-cam` for official LeRobot `v3.0` Parquet+MP4 + **SmolVLA 450M** fine-tuning & closed-loop evaluation (**`16/16 = 100%`** RX 7800 XT; **`96 ms/step` / `2.3 GB` VRAM** with frozen-VLM cache; see [`docs/ISAACLAB_ON_RADEON.md`](docs/ISAACLAB_ON_RADEON.md)). Pre-trained Radeon checkpoints on Hugging Face: <!-- RECEIPT:hf_models_inline -->[`isaac-radeon-franka-smolvla-demo`](https://huggingface.co/nekomario28/isaac-radeon-franka-smolvla-demo) · [`isaac-radeon-franka-act-demo`](https://huggingface.co/nekomario28/isaac-radeon-franka-act-demo) · [`isaac-radeon-wmma-denoiser`](https://huggingface.co/nekomario28/isaac-radeon-wmma-denoiser)<!-- /RECEIPT -->.

---

## System Requirements & Capability Matrix

- **OS:** Linux x86_64 (Ubuntu 22.04/24.04, Arch/CachyOS, Fedora 40+). Windows and macOS are not supported.
- **GPU:** AMD Radeon RX 6000 (RDNA2), RX 7000 (RDNA3), RX 9000 / AI PRO R9700 (RDNA4), Ryzen 7000/8000/AI APUs (hardware-verified on RX 7800 XT & Ryzen RDNA2 iGPU; see [`docs/HARDWARE_COMPATIBILITY_MATRIX.md`](docs/HARDWARE_COMPATIBILITY_MATRIX.md)).
- **Drivers:** Mesa RADV (built-in on modern Linux) + ROCm HIP (optional; required for GPU PhysX, Warp, Newton, and Isaac Lab).

| Subsystem | Status | Summary (see [`docs/BENCHMARKS_AND_METHODOLOGY.md`](docs/BENCHMARKS_AND_METHODOLOGY.md) for exact specs) |
|---|---|---|
| **Hardware Path Tracing** | Supported | Clean-room Hydra delegate (`HdRadeonRendererPlugin`, `VK_KHR_ray_query`) + kitless C ABI v5 (`libradeon_pathtracer_engine.so`): Omniverse MDL/UE4/MaterialX/Multi-UV/`<UDIM>` (1,024 bindless slots), generic `textureCoordinate` UV discovery, ReSTIR-DI/GI, `3×3` Split-NRD SVGF + `8×8` FP16 WMMA Neural Denoiser v2 + opt-in `wmma-rr`/`alu-rr` Ray Reconstruction + `RL_FAST=1`, OpenCV pinhole/fisheye distortion, `33.6%` BLAS compaction, `0.81 ms` deformable BLAS refit, 5-AOV Vulkan→HIP zero-copy `OPAQUE_FD` export |
| **Rasterizer & Shadows** | Supported | OpenUSD Hydra Storm + 2048×2048 Soft-PCF shadow maps + Session-Layer lighting normalization (`--storm`) |
| **GPU-PhysX & Newton** | Supported | **T1 (Kernel/ABI):** `485/485` stock PhysX 5 GPU kernels compiled/resolved across 61 modules, `50/50` driver symbols · **T2 (Subsystem):** `6/6` GPU-vs-local-CPU parity (`0.0` determinism drift), `6/6` non-convex mesh collisions (`convexHull`/`convexDecomposition`/`triangleMesh`/`sdf`), `omni.physx.tensors`, `PxPBDParticleSystem` · **T3 (App):** 16-env mesh RL, Kit viewport soaks, Newton GPU cloth/MPM/CUDA Graph + Session-Layer zero-extent collider sanitization |
| **Sensors, SDG & ROS 2** | Supported | Unmodified `isaacsim.sensors.experimental.rtx` (Warp `cuda:0` & `out=`), `omni.replicator.core` SDG (`BasicWriter`/`DiskBackend`, real Session-Layer `UsdRender.Product` prims), `isaacsim.ros2.bridge` live Camera/3D LiDAR topics, Vulkan P17 sensors, ROS 2 Rolling `dma-buf` 2-process IPC, Nav2 & MoveIt 2 |
| **Isaac Lab v3.0.0 / v3.1.0 RL** | Supported | Native PyTorch ROCm ↔ Warp ZLUDA zero-copy VRAM (`rsl_rl`, `rl_games`, `skrl`, `sb3`; Warp `1.17.0` on v3.0.0 and Warp `1.20.1`/CUDA 13.4 + Newton `1.9.0` on v3.1.0) with **hardware CUDA Graph replay ON** (`9/9` task matrix), `NewtonWarpRendererCfg` (default; redirects v3.1.0 `newton_optix`) + kitless Vulkan `RadeonPathTracerRendererCfg` (`ISAAC_RADEON_RENDERER=pathtracer`) |
| **OptiX / `omni.hydra.rtx` / DLSS / TensorRT / NVENC / CUDA VMM** | Unsupported | Explicitly unsupported boundaries; replaced by Vulkan/Hydra equivalents above and never spoofed |

---

## Architecture

```mermaid
flowchart LR
  App["Isaac Sim 6.2.0 / Isaac Lab v3.0–v3.1<br/>(unmodified scripts & GUI)"]
  App --> Render["Rendering<br/>HdRadeonPathTracer (VK_KHR_ray_query + OIDN)<br/>or Hydra Storm + Shadow Shim"]
  App --> Physics["GPU Physics & RL<br/>Patched ZLUDA (13 patches) → ROCm HIP<br/>PhysX 5 · Newton CUDA Graph · PyTorch ROCm"]
  App --> Sensors["Sensors & ROS 2<br/>Vulkan Ray-Query P17 (Camera / LiDAR / AOVs)<br/>isaacsim.ros2.bridge + DMA-BUF Zero-Copy"]
  Render --> GPU["AMD Radeon Linux<br/>Mesa RADV Vulkan + ROCm/KFD"]
  Physics --> GPU
  Sensors --> GPU
```

---

## Measured RX 7800 XT Benchmarks & Validation Tiers

Measured on **AMD Radeon RX 7800 XT** (`16 GiB`, `gfx1101`, `1002:747e`) + Ryzen 7 9800X3D, Linux `7.3.9`, Mesa `26.3.1–26.3.2` RADV, ROCm `10.2.0` (`torch 2.11.0+rocm7.1`), **Isaac Sim 6.2.0 GA** (17/17 full suite verified; earlier 6.0.1 cards noted in Methodology) & **Isaac Lab v3.0.0 / v3.1.0**.

Results are split into **T1 (Kernel/ABI)**, **T2 (Subsystem/Parity)**, and **T3 (Application E2E)**. See **[`docs/BENCHMARKS_AND_METHODOLOGY.md`](docs/BENCHMARKS_AND_METHODOLOGY.md)** for full Benchmark Cards (exact scene, robot/body, collision geometry, `dt`/steps, resolution/SPP, VRAM, headless vs GUI). Wrap any probe with `python3 scripts/bench-telemetry.py -- <cmd>` to record live CPU/GPU utilization, VRAM, SCLK, temp, and power JSON receipts.

| Tier | Workload & Scene | Exact Config (`Res / SPP / Envs / dt / Mode`) | Measured Result & VRAM | Reproducer |
|---|---|---|---|---|
| **T1 · Kernel** | **PhysX 5 GPU Modules & Symbols** (`libPhysXGpu_64.so`, `61` fatbins) | `cuModuleLoadDataEx` + `cuModuleGetFunction --strict-functions`, **Headless** *(compile & resolve only)* | **`61/61` modules**, **`485/485` kernels**, **`50/50` symbols** | [`probe-zluda-physx-modules.py`](scripts/probe-zluda-physx-modules.py) |
| **T2 · Subsystem** | **PhysX 5 GPU (ZLUDA) vs Local CPU Parity & Determinism** (6 scenes: bounce, friction, 4-box stack, 2-DoF arm+pendulum, torus vs bowl, 2× GPU repeat) | `TGS`, `GPU` vs `MBP`, `dt=1/60 s`, `90–120` steps, `1` env, **Headless** *(local CPU ref, not NVIDIA)* | **6/6 PASS**: ballistics `2e-6 m`; stack `39.323 N` vs `39.249 N` (`0.19%`); arm `1.2e-4 rad`; repeat **`0.0` drift** | [`probe-physx-gpu-vs-cpu-parity.py`](scripts/probe-physx-gpu-vs-cpu-parity.py) |
| **T2 · Subsystem** | **PhysX 5 GPU Mesh-to-Mesh Collisions** (6 non-convex cases: `convexHull`, `convexDecomposition`, `sdf@64`, `triangleMesh`, 36 bodies into `1,152-tri` bowl) | `TGS + GPU broadphase`, `dt=1/60 s`, `90–180` updates, isolated subprocesses, **Headless** | **6/6 PASS**, `0` contact buffer overflows, `0` GPU faults | [`probe-zluda-physx-mesh-collisions.py`](scripts/probe-zluda-physx-mesh-collisions.py) |
| **T2 · Subsystem** | **Path Tracer 1080p Upscaling, BLAS Compaction & Refit** (`8,608 tris` + deformable cloth, kitless C ABI) & **1080p 12-Light + Glass** (Kit) | `1920×1080` (`1.0×` vs `0.67×` RCAS, `1 SPP`, `3` bounces) / `1080p` `2`/`4 SPP` SVGF, **Headless** | **`18.82→9.63 ms`** (`53.1→103.8 FPS`, `1.95×`), `33.6%` BVH VRAM saved, `0.81 ms` refit; 12-light **`40.0 FPS`** @ 2 SPP / **`27.0 FPS`** @ 4 SPP | [`probe-pathtracer-v73-and-kitless-v2.py`](scripts/probe-pathtracer-v73-and-kitless-v2.py) · [Card 3](docs/BENCHMARKS_AND_METHODOLOGY.md#benchmark-card-3-1080p-vulkan-path-tracing-upscaling--12-light-multi-light) |
| **T3 · App E2E** | **Official Omniverse Warehouse MDL Path Tracing + Newton GPU** (`full_warehouse.usd` `3,471` MDL / `131` tex; `small_warehouse_digital_twin.usd` `100` MDL / `125` tex) | `1047×580`, `realtime` (`0.67×`, `2 SPP`, `4` bounces, SVGF+RCAS+FXAA), `40` moving-cam frames, **Headless Kit (6.2.0 GA)** | `full_warehouse` **`54.80 FPS`** (`18.25 ms`), `digital_twin` **`48.70 FPS`** (`20.54 ms`), Newton drop `z=0.2999 m`; `v0.7.15` floor specular `sp>10` **`96.8→0.0`** | [`probe-warehouse-mdl-pathtracer.py`](scripts/probe-warehouse-mdl-pathtracer.py) · [Card 2](docs/BENCHMARKS_AND_METHODOLOGY.md#benchmark-card-2-official-omniverse-warehouse-mdl-path-tracing--newton-gpu) |
| **T3 · App E2E** | **Kit + PhysX 5 + Articulations + PointInstancer + Path Tracer Soaks** (`8` articulations + `256` inst; `1,024` warehouse inst + `8` AMRs) | `1280×720`, `balanced` (`4 SPP`, `1.0×`), `300` frames, **Headless Kit** | **`77.0 avg FPS`** (**`2929.95→2926.22 MB` VRAM**); 1,024-inst **`32.7–34.3 ms`** (**`2541.62 MB` flat VRAM**) | [Card 4](docs/BENCHMARKS_AND_METHODOLOGY.md#benchmark-card-4-full-kit--physx-5-gpu--articulations--pointinstancer--path-tracer-soak) |
| **T3 · App E2E** | **16-Env PhysX 5 GPU Mesh Manipulation RL** (`200-tri` concave `triangleMesh` tray + `320-tri` `convexDecomposition` torus + **rigid cylindrical pusher**, *not an arm*) | `TGS + GPU broadphase`, `dt=1/60 s`, `16` envs, `24×45` steps (`17,280` env-steps) + ROCm MLP, **Headless** | **`1,740.3 env-steps/s`** (`9.93 s`), reward `−0.47→−0.20`, goal dist `0.377→0.053 m`, `0` faults | [`probe-physx-mesh-manipulation-rl.py`](scripts/probe-physx-mesh-manipulation-rl.py) · [Card 1](docs/BENCHMARKS_AND_METHODOLOGY.md#benchmark-card-1-gpu-physx-5-complex-mesh-manipulation-rl) |
| **T3 · App E2E** | **Official NVIDIA Isaac Lab `v3.0.0` RL Matrix** (`Cartpole`, `Shadow Hand`, `Franka`, `Rough Go2`/`ANYmal-D`, `G1`, Soft/Cable/Cloth, `Cartpole-Camera` Vulkan PT) | `newton_mjwarp`/`vbd`, **CUDA Graph ON**, `16`–`8,192` envs, `rsl_rl`/`rl_games`/`skrl`/`sb3`, **Headless** | **9/9 PASS**: Cartpole **`302,811 steps/s`** (`8,192` envs); Shadow Hand **`8,696`**, Go2 **`6,132`**, G1 **`4,485`** (`256` envs); 16-env Vulkan Vision **`1,259.5 env-steps/s`** (**`2299.46 MB` flat VRAM**) | [`docs/ISAACLAB_ON_RADEON.md`](docs/ISAACLAB_ON_RADEON.md) · [Card 5](docs/BENCHMARKS_AND_METHODOLOGY.md#benchmark-card-5-official-nvidia-isaac-lab-v300-articulated-robotics-rl-cuda-graph-on) |
| **T3 · App E2E** | **Unmodified Official Isaac Sim SDG, Sensors, ROS 2, & Nav2** (`camera_annotator_devices`, `sdg_getting_started_01`, `camera_periodic`, `rtx_lidar`, Nav2) | Unmodified official scripts + separate-process `rclpy`; P17 Vulkan + P22 `dma-buf` IPC, **Headless** | **PASS**: `/rgb` `1280×720`, `/depth`, `/point_cloud` `5,760` pts, `/scan` `360` rays live; `1 MiB` `dma-buf` **`0.053 ms`**; Nav2 **PASS** | [`probe-nav2-closed-loop-radeon.py`](scripts/probe-nav2-closed-loop-radeon.py) · [`run-p22-two-process-ipc.sh`](scripts/run-p22-two-process-ipc.sh) |

---

## Docker

Run headless or GUI Isaac Sim inside Ubuntu 24.04 without host ROCm or Vulkan user-space libraries (only standard Linux `/dev/dri` and `/dev/kfd` passthrough):

```bash
docker pull ghcr.io/nekomario28/isaac-radeon-bridge:latest

./scripts/docker-isaac.sh isaac-sim.sh
./scripts/docker-isaac.sh isaac-python /isaac-sim/standalone_examples/api/isaacsim.ros2.bridge/clock.py --headless
./scripts/docker-isaac.sh
```

See [`docker/compose.yml`](docker/compose.yml) for `docker compose` workflows and persistent caches.

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `/dev/kfd` permission denied | User not in `video`/`render` groups | `sudo usermod -aG video,render "$USER"` and re-login |
| `Isaac Sim installation not found` | Custom path or inactive venv | `./install.sh --isaac-root /path/to/isaacsim` or `source .venv/bin/activate` |
| `cudaErrorSymbolNotFound` in `isaac-python` `torch` | Bundled `torch+cu128` is SASS-only (0 PTX) | Run `./scripts/setup-radeon-env.sh --install-rocm-torch` (opt out: `ISAAC_RADEON_DISABLE_ROCM_TORCH=1`) |
| iGPU picked instead of dGPU | Multiple AMD GPUs present | Override with `ISAAC_RADEON_VK_DEVICE=1002:XXXX` (single-GPU is default; `ISAAC_RADEON_ALLOW_MULTI_GPU=1` to opt out) |
| RDNA2 skipped by ROCm | ISA target mismatch | Auto-set by `common-env.sh`; manually `export HSA_OVERRIDE_GFX_VERSION=10.3.0` |
| Run without ROCm / ZLUDA | CPU-only physics desired | `ISAAC_RADEON_DISABLE_ZLUDA=1 ./isaac-sim.sh` |
| Restore untouched NVIDIA scripts | Reverting in-place drop-in wrappers | `./install.sh --uninstall` |

---

## Documentation & Verification

- [`docs/BENCHMARKS_AND_METHODOLOGY.md`](docs/BENCHMARKS_AND_METHODOLOGY.md) — Three-tier validation taxonomy (Kernel / Subsystem / App), Benchmark Cards, VRAM receipts & reproducibility guide
- [`docs/INSTALL_AND_TROUBLESHOOTING.md`](docs/INSTALL_AND_TROUBLESHOOTING.md) — Distro setup (Ubuntu, Fedora, Arch/CachyOS) & troubleshooting
- [`docs/HARDWARE_COMPATIBILITY_MATRIX.md`](docs/HARDWARE_COMPATIBILITY_MATRIX.md) — RDNA2 / RDNA3 / RDNA3.5 / RDNA4 hardware matrix (submit your GPU report via Issues!)
- [`docs/ECOSYSTEM_INTEGRATION_ROADMAP.md`](docs/ECOSYSTEM_INTEGRATION_ROADMAP.md) — Project & ecosystem roadmap (Isaac Sim 6.2.0, Isaac Lab `v3.1/3.2+`, Isaac ROS / Nav2 / MoveIt 2, Isaac Sim 7.0 watch, and `v1.0.0` criteria)
- [`docs/ISAACLAB_ON_RADEON.md`](docs/ISAACLAB_ON_RADEON.md) — Official NVIDIA Isaac Lab v3.0.0 / v3.1.0 kitless training guide
- [`docs/ZLUDA_UPSTREAM_PATCHES.md`](docs/ZLUDA_UPSTREAM_PATCHES.md) — 13 atomic upstream-ready ZLUDA patches & `vosen/ZLUDA` PR queue (2 merged, 9 open)
- [`docs/CURRENT_STATUS.md`](docs/CURRENT_STATUS.md) — Full hardware receipts & capability boundaries
- [`CHANGELOG.md`](CHANGELOG.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md)

One-command verification (offline or live AMD Radeon hardware):
```bash
./scripts/run-radeon-regression-suite.sh --offline                                  # Zero-GPU offline/static/unit gates (~8s)
./scripts/run-radeon-regression-suite.sh --quick                                    # Offline + core live Radeon gates
./scripts/run-radeon-regression-suite.sh --full --json-summary /tmp/receipt.json    # Full 17-gate hardware regression suite
python3 scripts/bench-telemetry.py -- ./python.sh -B scripts/probe-warehouse-mdl-pathtracer.py  # Capture live CPU/GPU util + VRAM JSON
```

## License

Original source code and documentation are licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)). NVIDIA Isaac Sim, OpenUSD, Newton, and Warp remain subject to their respective upstream licenses and are not redistributed here.
