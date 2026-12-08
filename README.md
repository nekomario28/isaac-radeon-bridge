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
| **100% Official CLI & Script Parity** | Proven | **11/11 unmodified NVIDIA Isaac Sim 6.0.1 workflows PASS**: `./isaac-sim.sh`, `./isaac-sim.newton.sh`, `./python.sh` (`hello_world.py`, `add_cubes.py`, `simulation_callbacks.py`, `visual_materials.py`, `imu_sensor.py`, `contact_sensor.py`, official `isaacsim.ros2.bridge/clock.py` OmniGraph + `rclpy`, `--newton`), `source ./setup_python_env.sh` | `./isaac-sim.sh` / `./python.sh` |
| **Interactive Editor & URDF** | Proven | Kit 110 Stage/Property/Content/Console UI + URDF/MJCF import + startup dialog suppression | `./isaac-sim.sh` |
| **Hydra Storm Rendering** | Proven | PBR (`diffuseColor`, `roughness`, `metallic`), UV textures, DomeLight IBL, tangent normal maps (`315,125 px` relief delta), native 2048×2048 soft-PCF dynamic shadows with live scene BBox auto-fit (`center=[18.9,-12.4,1.1]` off-center PASS) & multi-light `DistantLight` + `SphereLight` (`89,550` + `76,415` darkened px, `0` brightened) | `./scripts/run-radeon-visual-fidelity.sh` |
| **Stock GPU-PhysX (ZLUDA)** | Proven (rigid/TGS) | **61/61** modules load, **473/485** kernels resolve (`97.5%`), live Isaac Sim 6.0.1 GPU dynamics (`broadphaseType="GPU"`, `solverType="TGS"`) passes 45 steps (**4,767 / 4,767** GPU launches across 64 kernels, `0` failures, 0.5 m cube settles at `z = 0.2500 m`); 12 `.func` indirect-call kernels (`convexCore*`/`ps_*`) remain upstream-bounded | `scripts/probe-zluda-isaac-gpu-physx.py` |
| **GPU Physics (Newton 1.2.1)** | Proven | 5/5 PASS on `cuda:0` (Warp 1.16.0 + ZLUDA): rigid stack contact (`XPBD`), articulation PD (`Featherstone`), 16×16 cloth drape (`VBD`), 768-particle MPM fluid dam-break (`ImplicitMPM`), 256-env stepping (**1,003,155 env-steps/sec**) | `scripts/probe-zluda-newton-full-physics.py` |
| **GPU Parallel Robot RL & VecEnv** | Proven | 256-env CartPole RL (`1.536M` env-steps in `2.56 s`, **599,035 env-steps/sec**, upright **`0% → 100%`**); Gymnasium-compatible [`RadeonCartPoleVecEnv`](rl/radeon_vec_env.py) at **778,227 env-steps/sec** | `scripts/probe-radeon-vec-env.py` |
| **Real-Time Showcase Demo** | Proven | Robot + cloth + MPM fluid + dynamic Storm shadows in one live Isaac Sim scene (`9.14 s` for 75 steps + 4× 1280×720 captures) | `./scripts/run-radeon-showcase-demo.sh` |
| **ROS 2, Isaac ROS HITL & Zero-Copy (Phase 1–4)** | Proven | `/clock`, `/tf` & `/tf_static`, `/odom` + `/cmd_vel` (`+1.47 m`), `/imu/data` (`9.811 m/s²`), Vulkan LiDAR `/scan` (360/360) & `/points` (2,880 pts), rectified stereo `/left` & `/right` (`37,993` disparity px), Radeon perception `/detections_2d`, Nav2 + MoveIt 2 launch presets & `FollowJointTrajectory` bridge, 3-package `vulkan-radeon` `rosidl::BufferBackend` verified live across **2 OS PIDs / 2 `VkDevice`s** (`dma-buf`, `4,096/4,096` bit-exact points, `0 B` payload copied), LeRobot + native **MCAP v0** recorder, Foxglove layout | `docs/ECOSYSTEM_INTEGRATION_ROADMAP.md` |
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
See [`docs/INSTALL_AND_TROUBLESHOOTING.md`](docs/INSTALL_AND_TROUBLESHOOTING.md) for the RDNA2/RDNA3/RDNA3.5/RDNA4 matrix, `HSA_OVERRIDE_GFX_VERSION` notes, Storm shadow quality presets (`ISAAC_RADEON_STORM_SHADOW_QUALITY=low|medium|high|ultra`), and troubleshooting.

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

# Optional: install reversible drop-in wrappers inside $ISAAC_ROOT (backs up *.nvidia-orig) or ~/.local/bin
./scripts/install-official-compat.sh --install-user-bin
# ./scripts/install-official-compat.sh --install-in-isaac   # reversible via --uninstall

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
