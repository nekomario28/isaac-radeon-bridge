# isaac-radeon-bridge

Run **NVIDIA Isaac Sim 6.0.1** (GUI Editor, URDF/USD scenes, GPU PhysX, Newton, ROS 2, and Isaac Lab) on **AMD Radeon Linux** using Mesa RADV Vulkan + ROCm/HIP + patched ZLUDA — without an NVIDIA GPU and without spoofing fake RTX capabilities.

> **Honest design policy:** Vulkan-first (Hydra Storm + hardware Vulkan Ray-Query), ROCm/ZLUDA where GPU compute is required, and zero fake RTX claims.

---

## Live RX 7800 XT Showcase

One unified Isaac Sim 6.0.1 USD stage running live on an **AMD Radeon RX 7800 XT** (robot arm + cloth + MPM fluid + 2048×2048 dynamic shadows):

| Initial state (`step 0`) | Mid-collision & collapse (`step 20`) | Draped cloth, spread fluid & dynamic shadows (`step 75`) |
|---|---|---|
| ![Step 0: robot arm, suspended cloth shadow on gold sphere, and fluid column](docs/assets/showcase-multiphysics-step0.png) | ![Step 20: cloth rippling over sphere and fluid dam-break collapsing](docs/assets/showcase-multiphysics-step20.png) | ![Step 75: robot arm swung, cloth draped, fluid spread, dynamic cast shadows](docs/assets/showcase-multiphysics-step75.png) |

| `UsdLux.ShadowAPI` OFF | `UsdLux.ShadowAPI` ON + Tangent Normal Map | Sun Rotated (`+38° → -38°`, 174.5 px shadow sweep) |
|---|---|---|
| ![Storm render with shadows disabled and flat wall normal](docs/assets/storm-shadows-off.png) | ![Storm render with 2048x2048 dynamic cast shadows and relief normal map](docs/assets/storm-shadows-on-normal-map.png) | ![Storm render with rotated sun moving cast shadows and flipping normal relief](docs/assets/storm-shadows-sun-rotated.png) |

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
| **Isaac Sim GUI Editor & Official Assets** | **Works** | Open official NVIDIA S3 Content Browser, Assets Browser, SimReady Explorer, URDF/MJCF import, and local USDs directly via `./isaac-sim.sh` |
| **Dynamic Cast Shadows & PBR Rendering** | **Works** | OpenUSD Hydra Storm + 2048×2048 soft-PCF shadows (`DistantLight`, `SphereLight`, `SpotLight`, `RectLight`, `DiskLight`) + normal maps |
| **GPU-PhysX & Newton Physics** | **Works** | 485/485 PhysX GPU kernels (rigid bodies, articulations, convex hulls, PBD fluid) + Newton GPU cloth/MPM/Featherstone |
| **ROS 2 (Nav2, MoveIt 2, RViz2, Camera & LiDAR)** | **Works** | Official C++ `isaacsim.ros2.bridge` (`/clock`, `/cmd_vel`, `/odom`, `/tf`, `/joint_states`, `/imu`) + automatic hardware Vulkan Ray-Query routing for OmniGraph `ROS2CameraHelper` (RGB/Depth/CameraInfo/PointCloud2) & `ROS2RtxLidarHelper` (`/scan`) — verified 100% unmodified on `an-robotics/turtlebot3-lime-isaac-sim` Tutorials `00`–`09` |
| **NVIDIA Isaac Lab v3.0.0 RL Training** | **Works** | Unmodified `rsl_rl` PPO training via native PyTorch ROCm ↔ Warp ZLUDA zero-copy VRAM (`Isaac-Cartpole-Direct` at **228,370 steps/s** @ 4,096 envs) |
| **Docker-Only Workflows** | **Works** | [`docker/Dockerfile.isaac-radeon-overlay`](docker/Dockerfile.isaac-radeon-overlay) runs Isaac Sim headless/GUI inside Ubuntu 24.04 or `nvcr.io/nvidia/isaac-sim` containers using `--device=/dev/dri --device=/dev/kfd` |
| **NVIDIA RTX Path Tracing & WebRTC NVENC Streaming** | **Not supported** | Uses Hydra Storm + hardware Vulkan Ray-Query instead; never spoofed |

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

# 3. Download prebuilt binaries (when available for your distro) or build shims + P17 + ZLUDA
./scripts/setup-radeon-env.sh --bootstrap
```

### Step 2: Launch Isaac Sim (Exact Official Commands)
```bash
# Full Isaac Sim Editor (official Content/Assets/SimReady Browsers + auto RTX sensor routing)
./isaac-sim.sh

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

> **Tip:** Once installed in `~/.local/bin`, you can simply run `isaac-sim` or `isaac-python script.py` from any folder — including unmodified external repos like `an-robotics/turtlebot3-lime-isaac-sim` (`isaac-python isaac/09_lidar_imu.py`).

---

## Docker-Only Setup

For systems built **entirely inside Docker** (no host ROCm, no host Vulkan libraries, no NVIDIA Container Toolkit):

```bash
# Option A: Pull prebuilt Ubuntu 24.04 Radeon overlay image (published on releases)
docker pull ghcr.io/nekomario28/isaac-radeon-bridge:latest

# Option B: Build locally (or overlay an official NVIDIA container via --build-arg BASE_IMAGE=nvcr.io/nvidia/isaac-sim:5.0.0)
docker build -f docker/Dockerfile.isaac-radeon-overlay -t isaac-radeon-overlay:latest .

# Run Isaac Sim inside Docker with standard AMD kernel device passthrough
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

## Top 5 First-Time Issues & 1-Line Fixes

| Symptom | Cause | Fix |
|---|---|---|
| `/dev/kfd` permission denied / GPU physics fails | User not in `video`/`render` groups | `sudo usermod -aG video,render "$USER"` then log out & back in |
| `Isaac Sim installation not found` | Non-default path or unactivated pip venv | `export ISAAC_ROOT=/path/to/isaacsim` or `source .venv/bin/activate` |
| Slow FPS / Ryzen iGPU used instead of dGPU | Multiple AMD GPUs enumerated | Auto-handled by `MESA_VK_DEVICE_SELECT`; override manually with `ISAAC_RADEON_VK_DEVICE=1002:XXXX` |
| RDNA2 (RX 6600/6700 XT) skipped by ROCm | ROCm ISA target mismatch | Auto-set by `common-env.sh`; manually: `export HSA_OVERRIDE_GFX_VERSION=10.3.0` |
| Want CPU-only mode without ROCm/ZLUDA | ROCm not installed | `ISAAC_RADEON_DISABLE_ZLUDA=1 ./isaac-sim.sh` |

---

## Verified Benchmarks & Technical Deep-Dives

| Area | Measured RX 7800 XT Result | Details |
|---|---|---|
| **Official Workflows & TurtleBot3 Lime** | **11/11** official workflows PASS + unmodified `turtlebot3-lime-isaac-sim` Tutorials `00`/`01`/`04`/`07`/`08`/`09` PASS (`640×480 @ 20 Hz` camera, exact `fx=462.3`, LiDAR wall distances `2.50 m / 2.50 m / 2.03 m` = `0.00 m` error) | [`scripts/probe-official-compat-suite.sh`](scripts/probe-official-compat-suite.sh) |
| **Stock GPU-PhysX (ZLUDA)** | **61/61** modules, **485/485 (100%)** kernels resolved, live GPU `convexHull` (`0.03 mm` error) & 216-particle `PxPBDParticleSystem` PASS | [`docs/research/PHYSX_GPU_ZLUDA_485_KERNEL_AUDIT_2026-12-08.md`](docs/research/PHYSX_GPU_ZLUDA_485_KERNEL_AUDIT_2026-12-08.md) |
| **Official Isaac Lab v3.0.0 & CUDA Graph RL** | `Isaac-Cartpole-Direct` **228,370 steps/s** @ 4,096 envs (native PyTorch ROCm ↔ Warp ZLUDA zero-copy + HIP mempools); Newton 256-env CUDA Graph **1,781,406 env-steps/s** | [`docs/ISAACLAB_ON_RADEON.md`](docs/ISAACLAB_ON_RADEON.md) |
| **GPU Camera & LiDAR (Vulkan Ray-Query P17)** | Camera depth `0.428 ms` (63× faster), 16-ch 3D LiDAR `0.337 ms` (27× faster), single-CB compaction `0.110 ms` (4.96×) | [`docs/CURRENT_STATUS.md`](docs/CURRENT_STATUS.md) |
| **ROS 2 Rolling `dma-buf` Zero-Copy** | 2-PID `PointCloud2` (`1.00 MiB`): **`0.053 ms`** vs `0.113 ms` CPU DDS (**2.12× faster**, `147 B` wire = **7,133×** cut) | [`scripts/benchmark-ros2-rolling-zerocopy-e2e.sh`](scripts/benchmark-ros2-rolling-zerocopy-e2e.sh) |

### Documentation Index
- [`docs/INSTALL_AND_TROUBLESHOOTING.md`](docs/INSTALL_AND_TROUBLESHOOTING.md) — Full Ubuntu / Fedora / Arch / CachyOS install guide & troubleshooting
- [`docs/HARDWARE_COMPATIBILITY_MATRIX.md`](docs/HARDWARE_COMPATIBILITY_MATRIX.md) — RDNA2 / RDNA3 / RDNA3.5 / RDNA4 GPU compatibility matrix
- [`docs/ISAACLAB_ON_RADEON.md`](docs/ISAACLAB_ON_RADEON.md) — Official NVIDIA Isaac Lab v3.0.0 PPO training on Radeon
- [`compat/zluda-upstream-patches/README.md`](compat/zluda-upstream-patches/README.md) — 6 atomic upstream-ready ZLUDA patches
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
