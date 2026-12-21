# isaac-radeon-bridge

[![CI](https://github.com/nekomario28/isaac-radeon-bridge/actions/workflows/ci.yml/badge.svg)](https://github.com/nekomario28/isaac-radeon-bridge/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/nekomario28/isaac-radeon-bridge)](https://github.com/nekomario28/isaac-radeon-bridge/releases/latest)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
![Platform: Linux x86_64 · AMD Radeon](https://img.shields.io/badge/Platform-Linux%20x86__64%20%C2%B7%20AMD%20Radeon-ED1C24)

Run **NVIDIA Isaac Sim 6.0.1** (GUI Editor, **Vulkan Hardware Path Tracing**, **485/485 GPU PhysX**, Newton, ROS 2, and **Isaac Lab v3.0.0**) natively on **AMD Radeon Linux** using Mesa RADV Vulkan (`VK_KHR_ray_query`), ROCm/HIP, and patched ZLUDA — without an NVIDIA GPU and without spoofing unsupported RTX/DLSS/TensorRT capabilities.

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
| **GPU-PhysX & Newton** | Supported | 485/485 stock PhysX 5 GPU kernels, 50/50 `libPhysXGpu_64.so` symbols, **6/6 PhysX 5 GPU (ZLUDA) vs CPU 1-to-1 trajectory/contact-force parity + bit-exact (`0.0` drift) GPU determinism**, full GPU mesh-to-mesh collisions (`convexDecomposition` / `triangleMesh` / SDF) & 16-env GPU mesh-manipulation RL (`1,740 env-steps/s`), `omni.physx.tensors` (`ArticulationView` / `RigidContactView`), Kit `carb.cudainterop`, Newton GPU cloth/MPM/CUDA Graph + Session-Layer zero-extent collider auto-sanitization |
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

## Measured RX 7800 XT Benchmarks

All figures below were measured directly on an AMD Radeon RX 7800 XT (RADV NAVI32, Mesa 26.3.1, ROCm) against Isaac Sim 6.0.1:

| Workload | Measured Result | Reproducer / Details |
|---|---|---|
| **Radeon Path Tracer v7.2 (1080p ping-pong, MaterialX / Multi-UV / `<UDIM>`)** | 1920×1080 12-light + glass + moving cube: **`25.02 ms` GPU (`580.1 MRays/s`, `40.0 FPS`)** @ 2 SPP & **`36.98 ms` GPU (`785.1 MRays/s`, `27.0 FPS`)** @ 4 SPP (`0` BLAS rebuilds); 720p interactive **`34.92 FPS`** (`balanced` 4 SPP) / **`39.24 FPS`** (`fast` 2 SPP); ReSTIR-GI Spatial Reuse (raw 4 SPP): **`−71.4%`** HF noise vs MC, **`+9.45 dB`** PSNR, **`1.018`** unbiased energy ratio, **`0.000`** light leak across 6 cm wall (`+0.16 ms`) | [`scripts/probe-radeon-pathtracer-v72-materialx-udim-1080p.py`](scripts/probe-radeon-pathtracer-v72-materialx-udim-1080p.py) |
| **Radeon Path Tracer v7.2 (720p 128 SPP + OIDN & Zero-Copy AOVs)** | Textured HDRI **`0.943 s`** (`0` sky FP16 spikes), Robotics Lab `1.12 s`, TurtleBot3 CAD USD `1.91 s`; 7/7 v7 feature gate + 5/5 Vulkan→HIP zero-copy AOVs PASS; 4-cam × 5-AOV Vision-RL bridge `0.265 s` (`5/5` ptr match) | [`scripts/probe-radeon-pathtracer-v7-features.py`](scripts/probe-radeon-pathtracer-v7-features.py) |
| **Radeon Path Tracer v7.2 (Warehouse `PointInstancer` & In-Place TLAS)** | 2,048 instances / 3.10M instanced tris (6 deduplicated BLAS, 12 RectLights): upload **`4.43 ms`**, in-place TLAS **`0.219 ms`** (`0.0 MB` VRAM leak over 200 updates), **`19.28 ms` (`51.9 FPS`)** @ 720p & **`42.47 ms` (`23.5 FPS`)** @ 1080p 2 SPP; full Kit Hydra 1,024-instance rotated `UsdGeom.PointInstancer` + 8 moving AMRs @ 720p 4 SPP: **`32.7–34.3 ms`** (`0.00 MB` VRAM delta frames 50–99) | [`plugins/hdRadeonPathTracer/hdRadeonPathTracer.cpp`](plugins/hdRadeonPathTracer/hdRadeonPathTracer.cpp) |
| **Kitless Isaac Lab `RadeonPathTracerRenderer`** | Zero-USD/zero-Kit `libradeon_pathtracer_engine.so` with single-submit multi-env atlas batching (`rpt_render_batch`) & USD PBR/HDRI extraction: Cartpole-Camera 4-env `160×160` **`0.355 ms` batched GPU** (**`71.0 env-steps/s`**, `blas_builds: 1→1`); `384×384` 8-SPP + SVGF 5-AOV showcase **`1.922 ms` GPU** (10/10 PASS) | [`scripts/probe-isaaclab-radeon-pathtracer-renderer.py`](scripts/probe-isaaclab-radeon-pathtracer-renderer.py) |
| **Advanced MDL/MaterialX BSDFs & `UsdSkel`** | Aniso GGX / Backlit SSS / Clearcoat / Sheen 4/4 PASS; MaterialX multi-hop + `st0`/`st1` + `<UDIM>` 8/8 PASS; FSD & C++ `HdExtComputation` skinning PASS | [`scripts/probe-radeon-pathtracer-mdl-advanced.py`](scripts/probe-radeon-pathtracer-mdl-advanced.py) |
| **Stock GPU-PhysX 5 & `omni.physx.tensors`** | **485/485** kernels, **50/50** symbols, **6/6** mesh-to-mesh collision suite (`convexDecomposition` / `triangleMesh` / SDF), 16-env complex-mesh manipulation RL **`1,740.3 env-steps/s`**, `ArticulationView` (`1.5e-5 rad` err) + `RigidContactView` (`431.4 N`) | [`scripts/probe-physx-mesh-manipulation-rl.py`](scripts/probe-physx-mesh-manipulation-rl.py) |
| **Newton 1.2.1 GPU RL (CUDA Graph)** | **1.78M env-steps/s** (256 envs, `1.46×` CUDA Graph speedup) | [`docs/CURRENT_STATUS.md`](docs/CURRENT_STATUS.md) |
| **Isaac Lab v3.0.0 RL (`cuda:0`, Hardware CUDA Graph ON)** | **9/9 task matrix PASS** (`11.61×` Graph speedup via ZLUDA Patch `0012`): Cartpole **302,811 steps/s** (8,192 envs) / **221,560 steps/s** (4,096 envs); Shadow Hand **8,696 steps/s**; Franka Reach **6,529 steps/s**; Rough Go2 **6,132 steps/s**; Rough ANYmal-D **5,401 steps/s**; G1 Humanoid **4,485 steps/s**; Coupled MJWarp+VBD Soft/Cable/Cloth **138–276 steps/s**; Vision CNN **1,561 steps/s** | [`docs/ISAACLAB_ON_RADEON.md`](docs/ISAACLAB_ON_RADEON.md) |
| **GPU Sensors (Vulkan P17) & ROS 2** | Depth `0.428 ms` (`63×`), 16-ch LiDAR `0.337 ms` (`27×`), ROS 2 `dma-buf` 1 MiB `PointCloud2` `0.053 ms` (`2.12×`), closed-loop Nav2 & MoveIt PASS | [`scripts/probe-nav2-closed-loop-radeon.py`](scripts/probe-nav2-closed-loop-radeon.py) |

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

- [`docs/INSTALL_AND_TROUBLESHOOTING.md`](docs/INSTALL_AND_TROUBLESHOOTING.md) — Distro setup (Ubuntu, Fedora, Arch/CachyOS) & troubleshooting
- [`docs/HARDWARE_COMPATIBILITY_MATRIX.md`](docs/HARDWARE_COMPATIBILITY_MATRIX.md) — RDNA2 / RDNA3 / RDNA3.5 / RDNA4 hardware verification matrix
- [`docs/ISAACLAB_ON_RADEON.md`](docs/ISAACLAB_ON_RADEON.md) — Official NVIDIA Isaac Lab v3.0.0 training guide
- [`docs/ZLUDA_UPSTREAM_PATCHES.md`](docs/ZLUDA_UPSTREAM_PATCHES.md) — 12 atomic upstream-ready ZLUDA patches & `vosen/ZLUDA` PR queue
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
```

## License

Original source code and documentation are licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)). NVIDIA Isaac Sim, OpenUSD, Newton, and Warp remain subject to their respective upstream licenses and are not redistributed here.
