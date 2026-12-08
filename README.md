# isaac-radeon-bridge

Clean-room compatibility bridge for running **NVIDIA Isaac Sim 6.0.1 / Kit 110** workflows on **AMD Radeon Linux** (Mesa RADV Vulkan + ROCm/HIP + bounded ZLUDA), without fabricating NVIDIA RTX hardware or CUDA capabilities.

> **Design policy:** Vulkan-first, HIP/ZLUDA where measured workload evidence requires it, and strict backend honesty (`UNKNOWN != FALSE`; never spoof fake RTX/CUDA success).

---

## Live RX 7800 XT Showcase

### Real-Time Multi-Physics + Native Dynamic Cast Shadows (Isaac Sim 6.0.1)

One unified USD stage running simultaneously on **AMD Radeon RX 7800 XT** (`./scripts/run-radeon-showcase-demo.sh`):
- **Left:** 2-link articulated robot arm (`Newton 1.2.1 SolverFeatherstone` on `cuda:0` via Warp 1.16.0 + ZLUDA)
- **Center:** 16×16 crimson cloth mesh (`SolverVBD`) colliding and draping over a satin gold sphere
- **Right:** 768-particle cyan fluid dam-break (`SolverImplicitMPM` eager non-graph loop)
- **Renderer:** OpenUSD 25.11 Hydra Storm (`HdStormRendererPlugin`) + **2048×2048 native dynamic shadow maps** (`compat/pxr-storm-shadow-shim.cpp`) + tangent-space normal-mapped backdrop + studio DomeLight IBL

| Initial state (`step 0`) | Mid-collision & collapse (`step 20`) | Articulated motion, draped cloth & spread fluid (`step 75`) |
|---|---|---|
| ![Step 0: robot arm, suspended cloth shadow on gold sphere, and fluid column](docs/assets/showcase-multiphysics-step0.png) | ![Step 20: cloth rippling over sphere and fluid dam-break collapsing](docs/assets/showcase-multiphysics-step20.png) | ![Step 75: robot arm swung, cloth draped, fluid spread, dynamic cast shadows](docs/assets/showcase-multiphysics-step75.png) |

### Native Hydra Storm Shadows, Normal Maps & PBR (`./scripts/run-radeon-visual-fidelity.sh`)

| `UsdLux.ShadowAPI` OFF (flat wall) | `UsdLux.ShadowAPI` ON + Tangent Normal Map | Sun Azimuth Rotated (`+38° → -38°`, 174.5 px shadow sweep) |
|---|---|---|
| ![Storm render with shadows disabled and flat wall normal](docs/assets/storm-shadows-off.png) | ![Storm render with 2048x2048 dynamic cast shadows and relief normal map](docs/assets/storm-shadows-on-normal-map.png) | ![Storm render with rotated sun moving cast shadows and flipping normal relief](docs/assets/storm-shadows-sun-rotated.png) |

---

## Verified Capabilities on AMD Radeon (RX 7800 XT, Mesa RADV)

| Area | Status | Measured RX 7800 XT Result | Entry Point |
|---|---|---|---|
| **Seamless External USD / URDF Auto-Routing & ROS 2 Sidecar** | Proven | `./isaac-sim.sh --open <scene.usd>` auto-classifies & routes RTX-only OmniGraph sensor nodes (`ROS2RtxLidarHelper`, `ROS2CameraHelper`, `IsaacCreateRenderProduct`) to `isaac.radeon.ros2.cpu` (preserving native ROS 2 nodes + exact topics/frames + enabling `ShadowAPI`); `./isaac-sim.sh --urdf <robot.urdf>` imports straight onto a shadowed stage; `scripts/run-ros2-sidecar.sh` pairs Humble/Jazzy/Kilted/Rolling Docker Nav2/MoveIt 2/RViz2 with host Radeon Isaac Sim | `isaac-radeon` / `./isaac-sim.sh --open` |
| **100% Official CLI & Script Parity** | Proven | All official launchers (`./isaac-sim.sh`, `./isaac-sim.newton.sh`, `./isaac-sim.fabric.sh`, `./isaac-sim.streaming.sh`, `./jupyter_notebook.sh`, `./warmup.sh`, `./clear_caches.sh`, `./python.sh`, `setup_{python,ros}_env.sh`) + **11/11 unmodified NVIDIA Isaac Sim 6.0.1 workflows PASS** + vectorized GPU Vulkan Ray-Query `Camera`/`LidarRtx` drop-in adapters (`ISAAC_RADEON_SENSOR_COMPAT=1`: `0.428 ms` camera depth = **63× faster**, `0.337 ms` 16-ch LiDAR = **27× faster**) | `./isaac-sim.sh` / `./python.sh` |
| **Interactive Editor & URDF** | Proven | Kit 110 Stage/Property/Content/Console UI + URDF/MJCF import + startup dialog suppression | `./isaac-sim.sh` |
| **Hydra Storm Rendering** | Proven | PBR (`diffuseColor`, `roughness`, `metallic`), UV textures, DomeLight IBL, tangent normal maps (`315,125 px` relief delta), native 2048×2048 soft-PCF dynamic shadows with live scene BBox auto-fit (`center=[18.9,-12.4,1.1]` off-center PASS) & multi-light `DistantLight` + `SphereLight` (`89,550` + `76,415` darkened px, `0` brightened) | `./scripts/run-radeon-visual-fidelity.sh` |
| **Stock GPU-PhysX (ZLUDA)** | Proven (**100%**) | **61/61** modules load, **485/485 (100.0%)** kernels resolve (`0` missing kernel errors), **`0`** `CUDA error 801` in `Buffer.h:614`, live **GPU `convexHull` collisions** (octahedron settles at `0.2021 m` vs analytical `0.20207 m`) & **216-particle `PxPBDParticleSystem` fluid** (`mean_z = 0.0300 m`, 0 NaN) PASS | `scripts/probe-zluda-physx-convex-and-particles.py` |
| **Official NVIDIA Isaac Lab v3.0.0 & CUDA Graph RL** | Proven | **Unmodified Isaac Lab `v3.0.0`** PPO training via native **PyTorch `2.11.0+rocm7.1` ↔ Warp `1.17.0` [ZLUDA] zero-copy VRAM + HIP stream-ordered mempools**: `Isaac-Cartpole-Direct` (**228,370 steps/s** @ 4,096 envs in `9.34 s`; `20,628 steps/s` @ 256 envs) & `Isaac-Ant-Direct` (**17,579 steps/s** @ 256 envs); standalone Newton 256-env hardware CUDA Graph RL reaches **1,781,406.8 env-steps/s** (`1.46×` over eager) | `./scripts/run-isaaclab-radeon.sh` ([guide](docs/ISAACLAB_ON_RADEON.md)) |
| **Real-Time Showcase Demo** | Proven | Robot + cloth + MPM fluid + dynamic Storm shadows in one live Isaac Sim scene (`9.14 s` for 75 steps + 4× 1280×720 captures) | `./scripts/run-radeon-showcase-demo.sh` |
| **ROS 2 Rolling Zero-Copy & Ecosystem** | Proven | Official `isaacsim.ros2.bridge` + Radeon bridge (`/tf`, `/odom`, `/cmd_vel`, `/imu/data`, `/scan`, `/points`, rectified `/left` & `/right` stereo), Nav2/MoveIt 2 presets, 3-package `vulkan-radeon` `rosidl::BufferBackend` verified in **live 2-PID ROS 2 Rolling `rclcpp` + `pluginlib` + RX 7800 XT `dma-buf` E2E benchmark** (`65,536` pts / `1.00 MiB`: **`0.053 ms` vs `0.113 ms` CPU DDS = `2.12×` faster**, **`147 B` vs `1 MiB` DDS wire = `7,133×` reduction**, `0 B` payload copied, bit-exact FNV-1a checksum) | `./scripts/benchmark-ros2-rolling-zerocopy-e2e.sh` |
| **Vulkan Ray / GPU LiDAR (P13–P22)** | Proven | Persistent USD BLAS/TLAS cache, async loaned LiDAR frames, single-CB chained P18+P19 compaction (`0.547 → 0.110 ms`, **4.96×**, bit-exact), DMA-BUF + timeline external-memory primitives | `scripts/run-p17..p22-*.sh` |
| **NVIDIA RTX Path Tracing** | Out of scope | Not claimed or spoofed; Hydra Storm + Vulkan ray queries are used instead | — |

---

## Quick Start

### Prerequisites & One-Command Setup (Ubuntu / Fedora / Arch / CachyOS; RDNA2 / RDNA3 / RDNA4)
```bash
# Inspect GPU architecture, Mesa RADV, ROCm/HIP, /dev/kfd permissions, and Isaac Sim path
./scripts/setup-radeon-env.sh --doctor

# Preview or install distro-specific packages, then build native shims
./scripts/setup-radeon-env.sh --install-deps
./scripts/setup-radeon-env.sh --bootstrap
```
See [`docs/INSTALL_AND_TROUBLESHOOTING.md`](docs/INSTALL_AND_TROUBLESHOOTING.md) for the RDNA2/RDNA3/RDNA3.5/RDNA4 setup guide, [`docs/HARDWARE_COMPATIBILITY_MATRIX.md`](docs/HARDWARE_COMPATIBILITY_MATRIX.md) for verified GPUs, [`docs/ISAACLAB_ON_RADEON.md`](docs/ISAACLAB_ON_RADEON.md) for official Isaac Lab v3.0.0 training, [`compat/zluda-upstream-patches/README.md`](compat/zluda-upstream-patches/README.md) for the 5 upstream-ready ZLUDA patches, [`docker/compose.yml`](docker/compose.yml) for containerized workflows, and [`CONTRIBUTING.md`](CONTRIBUTING.md) for contribution and hardware-report instructions.

### 1. Official Isaac Sim Commands (100% Drop-In Parity)
Use the **exact same commands and unmodified official Python scripts** as NVIDIA Isaac Sim:
```bash
# Full Isaac Sim Editor (Hydra Storm + 2048x2048 dynamic shadows + ZLUDA GPU-PhysX)
./isaac-sim.sh

# Full Isaac Sim Editor with Newton GPU Physics
./isaac-sim.newton.sh

# Run ANY unmodified official Isaac Sim standalone Python script (SimulationApp)
./python.sh "$ISAAC_ROOT/standalone_examples/api/isaacsim.core.experimental.api/add_cubes.py"
./python.sh "$ISAAC_ROOT/standalone_examples/api/isaacsim.ros2.bridge/clock.py"
./python.sh --newton my_newton_script.py

# Or source the official Python / ROS 2 environment directly in your shell
source ./setup_python_env.sh
source ./setup_ros_env.sh

# Optional: install unified CLI (`isaac-radeon`, `isaac-sim`, `isaac-python`), .desktop launcher & Fish completions
./scripts/install-official-compat.sh --install-all-user
# ./scripts/install-official-compat.sh --install-in-isaac   # reversible via --uninstall

# Open ANY published NVIDIA Isaac Sim USD scene with automatic RTX sensor routing + dynamic shadows
./isaac-sim.sh --open /path/to/published_scene.usd --ros2-bridge

# Import any URDF directly onto a shadowed studio stage
./isaac-sim.sh --urdf /path/to/robot.urdf --ros2-bridge

# Inspect or generate a non-destructive Radeon overlay .usda + bridge YAML offline
./scripts/radeon-usd-compat.py inspect /path/to/published_scene.usd
./scripts/radeon-usd-compat.py route /path/to/published_scene.usd -o scene.radeon.usda --emit-config bridge.yaml

# Run external Ubuntu/ROS 2 (Humble/Jazzy/Kilted/Rolling) Nav2/MoveIt 2/RViz2 sidecar against host Isaac Sim
./scripts/run-ros2-sidecar.sh --distro humble --domain 31 --ws ~/ros2_ws --build

# Verify all 11 unmodified official workflows live on your Radeon GPU
./scripts/probe-official-compat-suite.sh
```
By default all entrypoints enable both opt-out compatibility bridges (and auto-detect `$ISAAC_ROOT` from `~/isaacsim`, `/data/isaacsim`, `/opt/isaacsim`, etc.):
- **Bounded ZLUDA CUDA-compatibility lane** (`ISAAC_RADEON_DISABLE_ZLUDA=1` to disable): bootstraps pinned ZLUDA v7-preview.3 and applies the PCI-scoped RADV UUID shim so Omniverse CudaInterop matches the real physical Radeon GPU without spoofing.
- **Native Hydra Storm dynamic shadow-map bridge** (`ISAAC_RADEON_DISABLE_STORM_SHADOWS=1` to disable): activates OpenUSD 25.11 `HdxShadowTask` + `UsdLux.ShadowAPI` dynamic shadows and stage-only lighting.
- Legacy bridge launcher `./scripts/run-isaac-radeon.sh [--with-cpu-provider] [--with-ros2]` remains fully supported.

### 2. Run the Interactive Multi-Physics + Dynamic Shadow Demo
```bash
./scripts/run-radeon-showcase-demo.sh
```
Headless 4-frame 1280×720 verification mode:
```bash
ISAAC_RADEON_DEMO_CAPTURE_DIR=/tmp/radeon-showcase ./scripts/run-radeon-showcase-demo.sh --no-window
```

### 3. Run the GPU Physics, RL, and Visual Fidelity Verification Gates
```bash
# Hydra Storm visual fidelity gate (PBR, normal maps, ShadowAPI ON/OFF, sun-rotation shadow motion)
./scripts/run-radeon-visual-fidelity.sh

# 5-domain Newton 1.2.1 GPU physics suite (rigid, joint, cloth, MPM fluid, 256-env parallel)
LD_LIBRARY_PATH="$PWD/_deps/zluda-v7-preview.3/zluda:/opt/rocm/lib" \
LD_PRELOAD="$PWD/build/zluda-radv-uuid-shim/libisaac-radv-uuid-shim.so" \
python3 scripts/probe-zluda-newton-full-physics.py

# 256-env GPU parallel CartPole RL training convergence proof
LD_LIBRARY_PATH="$PWD/_deps/zluda-v7-preview.3/zluda:/opt/rocm/lib" \
LD_PRELOAD="$PWD/build/zluda-radv-uuid-shim/libisaac-radv-uuid-shim.so" \
python3 scripts/probe-zluda-newton-rl-train.py
```

### 4. Editor + CPU Provider + ROS 2 Bridge
```bash
export ISAAC_ROOT="${ISAAC_ROOT:-$HOME/isaacsim}"
./scripts/bootstrap-usd-dev.sh "$ISAAC_ROOT"
./scripts/build-cpu-provider.sh "$ISAAC_ROOT" "$PWD/_deps/usd-release"
./scripts/run-isaac-radeon.sh --with-cpu-provider --with-ros2
```

### 5. Static Audit & Unit Tests (No GPU Required)
```bash
PYTHONDONTWRITEBYTECODE=1 bash scripts/static-audit.sh
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -p no:cacheprovider tests/test_pxr_storm_shadow_shim.py tests/test_zluda_*.py tests/test_inspect_cuda_fatbins.py tests/test_vulkan_timeline_submit_bench.py
```

---

## Architecture

```text
                       Isaac Sim 6.0.1 / Kit 110
                                   |
                          isaac-radeon-bridge
                          capability routing
                                   |
        +--------------------------+--------------------------+
        |                          |                          |
        v                          v                          v
  Vulkan / RADV             ROCm / HIP / ZLUDA            CPU PhysX
  - Hydra Storm +           - PCI-scoped RADV UUID       - Legacy PhysX USD
    2048x2048 HdxShadowTask   shim (zero spoofing)         stages & ROS 2
  - P13-P22 Ray Query,      - Warp 1.16.0 + Newton 1.2.1   control loops
    Async GPU LiDAR,          GPU rigid, articulation,
    PointCloud Compaction,    cloth (VBD), fluid (MPM),
    DMA-BUF & Timeline        and 256-env parallel RL
```

---

## Documentation

- [`docs/ECOSYSTEM_INTEGRATION_ROADMAP.md`](docs/ECOSYSTEM_INTEGRATION_ROADMAP.md) — Isaac ROS, Nav2, MoveIt 2, zero-copy `rosidl::BufferBackend`, and RL/VLA integration roadmap
- [`docs/INSTALL_AND_TROUBLESHOOTING.md`](docs/INSTALL_AND_TROUBLESHOOTING.md) — Cross-distro setup (Ubuntu/Fedora/Arch/CachyOS), RDNA2/3/4 GPU matrix, Storm shadow tuning & troubleshooting
- [`docs/README.md`](docs/README.md) — Documentation index
- [`docs/CURRENT_STATUS.md`](docs/CURRENT_STATUS.md) — Exact RX 7800 XT hardware receipts and active boundaries
- [`scripts/README.md`](scripts/README.md) — Entry-point script map
- [`RUNBOOK_FISH.md`](RUNBOOK_FISH.md) — Local validation runbook
- [`AGENTS.md`](AGENTS.md) — Repository engineering and evidence discipline
- [`docs/research/PHYSX_GPU_ZLUDA_485_KERNEL_AUDIT_2026-12-08.md`](docs/research/PHYSX_GPU_ZLUDA_485_KERNEL_AUDIT_2026-12-08.md) — PhysX GPU 61-module / 485-kernel audit (473/485 resolved) & live 4,767-launch GPU-PhysX breakthrough

---

## License and Third-Party Notices

This repository's original source code and documentation are licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).

Pinned external build/runtime dependencies are recorded in [`third_party/manifest.lock`](third_party/manifest.lock) and [`docs/THIRD_PARTY_SOURCE_NOTES.md`](docs/THIRD_PARTY_SOURCE_NOTES.md) (Khronos Vulkan-Headers, glslang, and on-demand ZLUDA v7-preview.3). NVIDIA Isaac Sim, OpenUSD, Newton, and Warp remain subject to their respective upstream licenses and are not redistributed here.
