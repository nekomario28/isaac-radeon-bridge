# isaac-radeon-bridge

Run **NVIDIA Isaac Sim 6.0.1** (GUI Editor, **Hardware Path Tracing**, URDF/USD scenes, **485/485 GPU PhysX**, Newton, ROS 2, and **Isaac Lab v3.0.0**) on **AMD Radeon Linux** using Mesa RADV Vulkan (`VK_KHR_ray_query`) + ROCm/HIP + patched ZLUDA — without an NVIDIA GPU and without spoofing fake RTX capabilities.

> **Honest design policy:** Clean-room Apache-2.0. Vulkan-first (**AMD Radeon Hardware Path Tracer** + Hydra Storm dynamic shadows + Vulkan Ray-Query sensors), ROCm/ZLUDA where GPU compute is required, and zero fake NVIDIA RTX/DLSS/TensorRT claims.

---

## Live RX 7800 XT Showcase

### 1. AMD Radeon Hardware Path Tracer inside Isaac Sim 6.0.1 (`HdRadeonRendererPlugin` / `VK_KHR_ray_query`)

Film-grade multi-bounce **Monte Carlo Path Tracing** running live inside Isaac Sim 6.0.1's `omni.hydra.pxr` viewport on an **AMD Radeon RX 7800 XT** (`1280×720`, `HdFormatFloat16Vec4` linear HDR, `6 bounces`, exact Smith-GGX VNDF, **Veach Power-Heuristic MIS**, dielectric Fresnel glass refraction, **UV 2D Albedo / Tangent-Space Normal / Roughness / Metallic textures**, **2D HDRI CDF importance-sampled `.hdr` DomeLight IBL**, **Zero-BLAS-Rebuild incremental TLAS animation**, and hybrid **Intel OpenImageDenoise (OIDN 2.x) AI Denoiser + Vulkan A-Trous**):

| Textured + Normal-Mapped + Radiance HDRI Lab (`128 SPP` + OIDN AI Denoiser) | Animated 2-SPP + Vulkan A-Trous (`0` BLAS rebuilds, `30/30` fast TLAS) |
|---|---|
| ![Live Isaac Sim 6.0.1 Radeon Path Tracer textured normal-mapped HDRI showcase on RX 7800 XT](docs/assets/radeon-pathtracer-v2-textured-hdri-rx7800xt.png) | ![Live Isaac Sim 6.0.1 Radeon Path Tracer animated 2-SPP A-Trous denoised frame on RX 7800 XT](docs/assets/radeon-pathtracer-v2-denoised-2spp.png) |

| Studio Optics (`1.33 s` — Chrome, Dielectric Glass, Gold, GI + OIDN) | Robotics Lab Manipulator (`1.12 s` — 128 SPP + OIDN High Quality) |
|---|---|
| ![Live Isaac Sim 6.0.1 Radeon Path Tracer studio showcase on RX 7800 XT](docs/assets/radeon-pathtracer-studio-rx7800xt.png) | ![Live Isaac Sim 6.0.1 Radeon Path Tracer robotics manipulator showcase on RX 7800 XT](docs/assets/radeon-pathtracer-robot-rx7800xt.png) |

**Advanced MDL / MaterialX BSDFs** (Left → Right: Anisotropic Brushed Metal · Backlit Subsurface Scattering · Dual-Lobe Tinted Clearcoat · Charlie Sheen Velvet — live RX 7800 XT `HdRadeonRendererPlugin`):

![Live Isaac Sim 6.0.1 Radeon Path Tracer advanced MDL/MaterialX BSDF showcase on RX 7800 XT](docs/assets/radeon-pathtracer-mdl-advanced-rx7800xt.png)

Reproduce all live renders & the 30-frame zero-BLAS-rebuild animation benchmark on your AMD GPU:
```bash
./scripts/ensure-hd-radeon-pathtracer.sh
./python.sh scripts/verify-radeon-pathtracer-v2.py --mode showcase
./python.sh scripts/verify-radeon-pathtracer-v2.py --mode animate
./python.sh scripts/showcase-radeon-pathtracer.py
# Or launch the full Isaac Sim GUI directly in Radeon Hardware Path Tracing mode:
./isaac-sim.sh --radeon-pathtracer
```

### 2. Multi-Physics & 2048×2048 Soft-PCF Dynamic Shadows (Hydra Storm + Newton GPU)

| Initial state (`step 0`) | Mid-collision & collapse (`step 20`) | Draped cloth, spread fluid & dynamic shadows (`step 75`) |
|---|---|---|
| ![Step 0: robot arm, suspended cloth shadow on gold sphere, and fluid column](docs/assets/showcase-multiphysics-step0.png) | ![Step 20: cloth rippling over sphere and fluid dam-break collapsing](docs/assets/showcase-multiphysics-step20.png) | ![Step 75: robot arm swung, cloth draped, fluid spread, dynamic cast shadows](docs/assets/showcase-multiphysics-step75.png) |

| `UsdLux.ShadowAPI` OFF | `UsdLux.ShadowAPI` ON + Tangent Normal Map | Sun Rotated (`+38° → -38°`, 174.5 px shadow sweep) |
|---|---|---|
| ![Storm render with shadows disabled and flat wall normal](docs/assets/storm-shadows-off.png) | ![Storm render with 2048x2048 dynamic cast shadows and relief normal map](docs/assets/storm-shadows-on-normal-map.png) | ![Storm render with rotated sun moving cast shadows and flipping normal relief](docs/assets/storm-shadows-sun-rotated.png) |

---

## Architecture & API Coverage Map

![isaac-radeon-bridge v0.7.2 Architecture and API Coverage Map](docs/assets/api-coverage-map.svg)

## Measured RX 7800 XT Benchmarks

![Measured RX 7800 XT Benchmarks across PhysX, Isaac Lab, Newton, Radeon Path Tracer, GPU Sensors, and ROS 2](docs/assets/benchmarks-rx7800xt.svg)

---

## Can My PC Run This?

| Requirement | Supported | Notes |
|---|---|---|
| **OS** | **Linux x86_64** (Ubuntu 22.04/24.04, Arch/CachyOS, Fedora 40+) | Windows / macOS are not supported |
| **GPU** | **AMD Radeon RX 6000 (RDNA2), RX 7000 (RDNA3), RX 9000 / AI PRO R9700 (RDNA4), Ryzen 7000/8000/AI APUs** | Hardware-verified on RX 7800 XT (`gfx1101`); see [`docs/HARDWARE_COMPATIBILITY_MATRIX.md`](docs/HARDWARE_COMPATIBILITY_MATRIX.md) |
| **Drivers** | **Mesa RADV** (built into Linux) + **ROCm HIP** (optional, required for GPU-PhysX / Warp / Isaac Lab) | No NVIDIA drivers or Container Toolkit needed |

### What Works vs. What Doesn't

| Feature | Status | Details |
|---|---|---|
| **Hardware Path Tracing in Isaac Sim 6.0.1** | **Works (v3)** | Clean-room OpenUSD Hydra Render Delegate (`HdRadeonRendererPlugin` / Vulkan `VK_KHR_ray_query`) with ReBAR VRAM upload, GPU ACES + `packHalf2x16` Float16 HDR (`~5.12 ms/frame` @ 720p, **1,250–1,300 MRays/s**, **38.8 FPS** end-to-end Kit), linear-space trilinear mipmaps, **`UsdSkel` skinning** (native C++ `HdExtComputation` + FSD bridge), 8 Robotics AOVs, **advanced MDL/MaterialX BSDFs** (Anisotropic GGX metal, backlit SSS, dual-lobe Clearcoat, Charlie Sheen velvet), remote S3/`ArResolver` HDRI/textures, `UsdLux` `normalize` + `colorTemperature`, zero-BLAS-rebuild TLAS, and Intel OIDN 2.x + A-Trous denoiser (auto-enabled across `./isaac-sim.sh` / `./python.sh`; `--storm` opt-out) |
| **Isaac Sim GUI Editor & Official Assets** | **Works** | Open official NVIDIA S3 Content Browser, Assets Browser, SimReady Explorer, URDF/MJCF import, and local USDs directly via `./isaac-sim.sh` |
| **Real-Time Raster & 2048×2048 Soft-PCF Shadows** | **Works** | OpenUSD Hydra Storm + live scene BBox shadow maps (`DistantLight`, `SphereLight`, `SpotLight`, `RectLight`, `DiskLight`) + normal maps |
| **GPU-PhysX, `omni.physx.tensors` & Newton Physics** | **Works** | **485/485 (100%)** stock NVIDIA PhysX 5 GPU kernels (**50/50** `libPhysXGpu_64.so` driver symbols, `ArticulationView` + `RigidContactView` GPU tensors, unmodified Franka Pick-Place & Stacking on `cuda:0`) + Newton 1.2.1 GPU cloth/MPM/CUDA Graph (`1.78M env-steps/s`) |
| **ROS 2 (Nav2, MoveIt 2, RViz2, Camera, LiDAR & AOVs)** | **Works** | Official C++ `isaacsim.ros2.bridge` + live hardware Vulkan Ray-Query routing for OmniGraph `ROS2CameraHelper` & `ROS2RtxLidarHelper` + `RadeonCamera` / `RadeonReplicatorAnnotator` AOVs (`depth`, `normals`, `prim_id`, `semantic_segmentation`, `instance_id_segmentation`, `bounding_box_2d_tight`, `pointcloud`) + ROS 2 Rolling `dma-buf` zero-copy IPC (`2.12×` faster) — verified unmodified on `turtlebot3-lime-isaac-sim` (`00`–`09`), `moveit.py`, and closed-loop Nav2 |
| **NVIDIA Isaac Lab v3.0.0 RL Training** | **Works** | Unmodified **`rsl_rl`**, **`skrl`**, **`rl_games`**, and **`stable-baselines3`** via native PyTorch ROCm ↔ Warp ZLUDA zero-copy VRAM (Cartpole **228,370 steps/s**, Locomotion Go2/AnymalD/G1 **1,381–1,663 steps/s**, Manipulation Franka Lift/Drawer, UR10, 24-DoF Shadow Hand **961–1,653 steps/s**, Vision CNN PPO **859–879 steps/s**) |
| **Docker-Only Workflows** | **Works** | [`docker/Dockerfile.isaac-radeon-overlay`](docker/Dockerfile.isaac-radeon-overlay) runs Isaac Sim headless/GUI inside Ubuntu 24.04 or `nvcr.io/nvidia/isaac-sim` containers using `--device=/dev/dri --device=/dev/kfd` |
| **Proprietary NVIDIA OptiX / `omni.hydra.rtx` / DLSS / TensorRT / NVENC** | **Not supported** | Replaced by `HdRadeonPathTracer` + Hydra Storm + Vulkan Ray-Query; never spoofed |

---

## Quick Start (3 Steps)

### Step 0: Get NVIDIA Isaac Sim
`isaac-radeon-bridge` does not redistribute NVIDIA Isaac Sim binaries. Install Isaac Sim 6.0.1 using **either**:
- **Standalone folder** (official NVIDIA archive or source build) placed at `~/isaacsim` (or set `export ISAAC_ROOT=/path/to/isaacsim`), **or**
- **`pip install isaacsim`** inside a Python virtualenv (`source .venv/bin/activate` — auto-detected by `./python.sh` and `./isaac-sim.sh`), **or**
- **Docker** (see [Docker-Only Setup](#docker-only-setup) below).

### Step 1: One-Command Setup
```bash
git clone https://github.com/nekomario28/isaac-radeon-bridge.git
cd isaac-radeon-bridge

# 1. Check your AMD GPU, Mesa RADV, ROCm, /dev/kfd permissions, and Isaac Sim path
./scripts/setup-radeon-env.sh --doctor

# 2. Install distro packages if needed (Ubuntu / Arch / Fedora)
./scripts/setup-radeon-env.sh --install-deps --yes

# 3. Download prebuilt binaries (~10 s, includes HdRadeonPathTracer v2) or build locally
./scripts/setup-radeon-env.sh --bootstrap --with-pathtracer
```

### Step 2: Launch Isaac Sim (Exact Official Commands)
```bash
# Full Isaac Sim Editor (Hydra Storm + 2048x2048 dynamic shadows + official asset browsers)
./isaac-sim.sh

# Full Isaac Sim Editor in Hardware Path Tracing mode (Vulkan VK_KHR_ray_query)
./isaac-sim.sh --radeon-pathtracer

# Full Isaac Sim Editor with Newton GPU Physics
./isaac-sim.newton.sh

# Run ANY unmodified official Isaac Sim standalone Python script (Camera & LiDAR compat ON by default)
./python.sh "$ISAAC_ROOT/standalone_examples/api/isaacsim.core.experimental.api/add_cubes.py"
./python.sh "$ISAAC_ROOT/standalone_examples/api/isaacsim.ros2.bridge/clock.py"
./python.sh --newton my_newton_script.py

# Optional: expose `isaac-sim` and `isaac-python` in ~/.local/bin + desktop icon (reversible via --uninstall)
./scripts/install-official-compat.sh --install-user-bin
./scripts/install-official-compat.sh --install-desktop
```

> **Tip:** Once installed in `~/.local/bin`, you can simply run `isaac-sim` or `isaac-python script.py` from any folder — including unmodified external repos like `turtlebot3-lime-isaac-sim` (`isaac-python isaac/09_lidar_imu.py`).

---

## Docker-Only Setup

For systems built **entirely inside Docker** (no host ROCm, no host Vulkan libraries, no NVIDIA Container Toolkit):

```bash
# Option A: Pull prebuilt Ubuntu 24.04 Radeon overlay image (published on releases)
docker pull ghcr.io/nekomario28/isaac-radeon-bridge:latest

# Option B: Build locally (or overlay an official NVIDIA container via --build-arg BASE_IMAGE=nvcr.io/nvidia/isaac-sim:5.0.0)
docker build -f docker/Dockerfile.isaac-radeon-overlay -t isaac-radeon-overlay:latest .

# Run Isaac Sim inside Docker with standard AMD kernel device passthrough (headless EGL included — no X11 needed)
docker run --rm --network host --ipc host \
  --device=/dev/dri --device=/dev/kfd \
  --group-add=video --group-add=render \
  -v "${ISAAC_ROOT:-$HOME/isaacsim}:/isaac-sim:ro" \
  --tmpfs /isaac-sim/kit/data:rw,exec \
  --tmpfs /isaac-sim/kit/cache:rw,exec \
  isaac-radeon-overlay:latest \
  isaac-python /isaac-sim/standalone_examples/api/isaacsim.ros2.bridge/clock.py --headless
```

See [`docker/compose.yml`](docker/compose.yml) for a ready-to-use `docker compose` setup with persistent Kit and ZLUDA shader caches.

---

## Upstream-Ready ZLUDA Patch Series (8 Atomic PRs)

Rather than hiding proprietary binary forks, every single ZLUDA fix that unlocked **485/485 PhysX 5 GPU kernels**, **`omni.physx.tensors`**, **Newton CUDA Graphs**, **Isaac Lab v3.0.0**, and **Vulkan ↔ CUDA/HIP zero-copy external interop** is split into **8 clean, reviewable `git format-patch` commits** under [`compat/zluda-upstream-patches/`](compat/zluda-upstream-patches/) ready to submit directly to `vosen/ZLUDA`:

| # | Patch | Unlocks |
|---|---|---|
| **01** | [`0001-ptx-mask-shfl.sync-lane-index-to-low-5-bits-and-supp.patch`](compat/zluda-upstream-patches/0001-ptx-mask-shfl.sync-lane-index-to-low-5-bits-and-supp.patch) | Multi-warp `shfl.sync` lane masking (`b[4:0]`) & unpredicated form (PhysX radix sort) |
| **02** | [`0002-zluda-wire-cuMemcpy-hipMemcpyDefault-and-cuMemHostRe.patch`](compat/zluda-upstream-patches/0002-zluda-wire-cuMemcpy-hipMemcpyDefault-and-cuMemHostRe.patch) | `cuMemcpy` (`hipMemcpyDefault`) + `cuMemHostRegister{,_v2}` / `Unregister` |
| **03** | [`0003-zluda-wire-15-CUDA-Graph-driver-APIs-to-HIP-graph-pr.patch`](compat/zluda-upstream-patches/0003-zluda-wire-15-CUDA-Graph-driver-APIs-to-HIP-graph-pr.patch) | 15 `cuGraph*` driver APIs wired to ROCm `hipGraph*` (Newton CUDA Graph RL) |
| **04** | [`0004-zluda-wire-CUDA-stream-ordered-memory-pool-APIs-to-H.patch`](compat/zluda-upstream-patches/0004-zluda-wire-CUDA-stream-ordered-memory-pool-APIs-to-H.patch) | Stream-ordered CUDA memory pools (`cuMemAllocAsync`/`cuMemFreeAsync` → HIP mempools, Isaac Lab) |
| **05** | [`0005-zluda-filter-fatbin-PTX-by-compute-capability-and-lo.patch`](compat/zluda-upstream-patches/0005-zluda-filter-fatbin-PTX-by-compute-capability-and-lo.patch) | SM compute-capability fatbin filtering + `red.global.add.f32` → `atom.global.add.f32` lowering |
| **06** | [`0006-zluda-devirtualize-PTX-.callprototype-indirect-funct.patch`](compat/zluda-upstream-patches/0006-zluda-devirtualize-PTX-.callprototype-indirect-funct.patch) | PTX `.callprototype` indirect function call devirtualization (PhysX `convexCore*` & `PxPBDParticleSystem` — completes **485/485**) |
| **07** | [`0007-zluda-wire-Vulkan-external-memory-semaphore-mipmapped.patch`](compat/zluda-upstream-patches/0007-zluda-wire-Vulkan-external-memory-semaphore-mipmapped.patch) | Vulkan ↔ CUDA/HIP zero-copy `cuImportExternalMemory` / `MappedBuffer` / `MappedMipmappedArray`, `cuMipmappedArray*`, `cu{Import,Signal,Wait,Destroy}ExternalSemaphore*` (HIP + Linux DRM syncobj binary/timeline fallback), `cuLaunchHostFunc*`, and `cuMemcpy{2D,3D}Async_v2*` |
| **08** | [`0008-zluda-wire-cuStreamQuery-for-PhysX-async-polling.patch`](compat/zluda-upstream-patches/0008-zluda-wire-cuStreamQuery-for-PhysX-async-polling.patch) | `cuStreamQuery` / `cuStreamQuery_ptsz` → `hipStreamQuery` (**50/50** `libPhysXGpu_64.so` symbols + `omni.physx.tensors` async polling) |
| **09** | [`0009-zluda-implement-cuStreamGetId-Ctx-Device-Flags.patch`](compat/zluda-upstream-patches/0009-zluda-implement-cuStreamGetId-Ctx-Device-Flags.patch) | `cuStreamGetId{,_ptsz}`, `cuStreamGetCtx{,_ptsz}`, `cuStreamGetDevice{,_ptsz}`, `cuStreamGetFlags{,_ptsz}` (eliminates Warp `get_stream_id` / `radix_sort` warnings) |

Apply cleanly on a fresh `vosen/ZLUDA` checkout (`af8a3b185660460a6ea1f4c7925bdafd30dcefcd`):
```bash
git am /path/to/isaac-radeon-bridge/compat/zluda-upstream-patches/000*.patch
```
See [`compat/zluda-upstream-patches/README.md`](compat/zluda-upstream-patches/README.md) for per-patch technical notes and verification steps.

> **Upstream `vosen/ZLUDA` `master` submission:** PR #1 ([`vosen/ZLUDA#707`](https://github.com/vosen/ZLUDA/pull/707) — `cuMemcpy`, `cuMemHostRegister`, `cuMemHostUnregister` with `#[test_cuda]` tests) is submitted upstream, and the full 5-patch `master`-rebased (`v7-preview.21`) queue is staged and RX 7800 XT GPU-tested under [`compat/zluda-upstream-master-prs/`](compat/zluda-upstream-master-prs/).

---

## Top 5 First-Time Issues & 1-Line Fixes

| Symptom | Cause | Fix |
|---|---|---|
| `/dev/kfd` permission denied / GPU physics fails | User not in `video`/`render` groups | `sudo usermod -aG video,render "$USER"` then log out & back in |
| `Isaac Sim installation not found` | Non-default path or unactivated pip venv | `export ISAAC_ROOT=/path/to/isaacsim` or `source .venv/bin/activate` |
| Slow FPS / Ryzen iGPU used instead of dGPU | Multiple AMD GPUs enumerated | Auto-handled by `MESA_VK_DEVICE_SELECT`; override manually with `ISAAC_RADEON_VK_DEVICE=1002:XXXX` |
| RDNA2 (RX 6600/6700 XT) skipped by ROCm | ROCm ISA target mismatch | Auto-set by `common-env.sh`; manually: `export HSA_OVERRIDE_GFX_VERSION=10.3.0` |
| Want CPU-only mode without ROCm/ZLUDA | ROCm not installed | `ISAAC_RADEON_DISABLE_ZLUDA=1 ./isaac-sim.sh` |

---

## Verified Benchmarks & Documentation Index

| Area | Measured RX 7800 XT Result | Details |
|---|---|---|
| **Radeon Hardware Path Tracer v3 (`HdRadeonRendererPlugin`)** | Live Isaac Sim 6.0.1 `1280×720` ReBAR VRAM + GPU ACES `packHalf2x16` Float16 HDR (**`~5.12 ms/frame`**, **`1,250–1,300 MRays/s`**, **`38.8 FPS`** full Kit wall-clock, **`0` BLAS rebuilds** / `30/30` fast TLAS), linear-space trilinear mipmaps, Robotics AOVs (`depth`/`cameraDepth`/`normal`/`albedo`/`primId`/`instanceId` PASS), Intel OIDN AI denoiser (`1.12 s` Robotics Lab, `1.91 s` TurtleBot3 Lime CAD USD, `2.45 s` textured HDRI), OmniPBR/Glass/Surface parity, **`0` Mesa GL 1282 errors** | [`plugins/hdRadeonPathTracer/`](plugins/hdRadeonPathTracer/) |
| **Official Workflows & TurtleBot3 Lime (Host + Docker)** | **11/11** official workflows PASS + unmodified `turtlebot3-lime-isaac-sim` Tutorials `00`/`01`/`04`/`07`/`08`/`09` PASS on both host and Ubuntu 24.04 Docker (`640×480 @ 20 Hz` camera, exact `fx=462.3`, LiDAR wall distances `2.50 m / 2.50 m / 2.03 m`, IMU `9.81 m/s²` & `0.49 rad/s`) | [`scripts/probe-official-compat-suite.sh`](scripts/probe-official-compat-suite.sh) |
| **Stock GPU-PhysX, `omni.physx.tensors` & Vulkan ↔ ZLUDA Interop** | **50/50** `libPhysXGpu_64.so` driver symbols, **61/61** modules, **485/485 (100%)** kernels, **`omni.physx.tensors`** (`ArticulationView` `1.5e-5 rad` err + `RigidContactView` `431.4 N`) PASS, `convexHull` (`0.03 mm` err) & 216-particle `PxPBDParticleSystem` PASS; zero-copy `VkBuffer`/`VkImage` ↔ ZLUDA external memory + binary/timeline DRM syncobj PASS | [`scripts/probe-zluda-physx-tensors.py`](scripts/probe-zluda-physx-tensors.py) |
| **Official Isaac Lab v3.0.0 (Locomotion, Vision & 4 RL Libraries)** | `Cartpole` **228,370 steps/s** @ 4,096 envs; **`Go2 Rough`** **1,663 steps/s**; **`AnymalD Rough + RayCaster`** **1,566 steps/s**; **`G1 Humanoid`** **1,381 steps/s**; **Vision CNN PPO** (`96×96` tiled cameras) **859–879 steps/s** (`success_rate=1.0`); **`rl_games`** **61,746 step FPS** (512 envs); **`skrl`** **3,065 steps/s**; **`stable-baselines3`** **3,135 it/s** | [`docs/ISAACLAB_ON_RADEON.md`](docs/ISAACLAB_ON_RADEON.md) |
| **GPU Camera & LiDAR (Vulkan Ray-Query P17)** | Camera depth `0.428 ms` (**63×** faster), 16-ch 3D LiDAR `0.337 ms` (**27×** faster), single-CB compaction `0.110 ms` (**4.96×**) | [`docs/CURRENT_STATUS.md`](docs/CURRENT_STATUS.md) |
| **ROS 2 Rolling `dma-buf` Zero-Copy** | 2-PID `PointCloud2` (`1.00 MiB`): **`0.053 ms`** vs `0.113 ms` CPU DDS (**2.12×** faster, `147 B` wire = **7,133×** cut) | [`scripts/benchmark-ros2-rolling-zerocopy-e2e.sh`](scripts/benchmark-ros2-rolling-zerocopy-e2e.sh) |

### Documentation Index
- [`docs/INSTALL_AND_TROUBLESHOOTING.md`](docs/INSTALL_AND_TROUBLESHOOTING.md) — Full Ubuntu / Fedora / Arch / CachyOS install guide & troubleshooting
- [`docs/HARDWARE_COMPATIBILITY_MATRIX.md`](docs/HARDWARE_COMPATIBILITY_MATRIX.md) — RDNA2 / RDNA3 / RDNA3.5 / RDNA4 GPU compatibility matrix
- [`docs/ISAACLAB_ON_RADEON.md`](docs/ISAACLAB_ON_RADEON.md) — Official NVIDIA Isaac Lab v3.0.0 PPO training on Radeon
- [`compat/zluda-upstream-patches/README.md`](compat/zluda-upstream-patches/README.md) — 8 atomic upstream-ready ZLUDA patches
- [`docs/CURRENT_STATUS.md`](docs/CURRENT_STATUS.md) — Hardware receipts & active capability boundaries
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — Contribution & hardware-report guide

### Static Audit & Unit Tests (No GPU Required)
```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -p no:cacheprovider tests/
PYTHONDONTWRITEBYTECODE=1 bash scripts/static-audit.sh
```

---

## License and Third-Party Notices

Original source code and documentation are licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).
External pinned dependencies are documented in [`third_party/manifest.lock`](third_party/manifest.lock) and [`docs/THIRD_PARTY_SOURCE_NOTES.md`](docs/THIRD_PARTY_SOURCE_NOTES.md). NVIDIA Isaac Sim, OpenUSD, Newton, and Warp remain subject to their respective upstream licenses and are not redistributed here.
