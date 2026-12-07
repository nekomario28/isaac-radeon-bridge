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
| **Interactive Editor & URDF** | Proven | Kit 110 Stage/Property/Content/Console UI + URDF import + startup dialog suppression | `./scripts/run-isaac-radeon.sh` |
| **Hydra Storm Rendering** | Proven | PBR (`diffuseColor`, `roughness`, `metallic`), UV textures, DomeLight IBL, tangent normal maps (`315,125 px` relief delta), native 2048×2048 dynamic cast shadows (`26,504` darkened px, `0` brightened, `174.5 px` sun-rotation sweep) | `./scripts/run-radeon-visual-fidelity.sh` |
| **GPU Physics (Newton 1.2.1)** | Proven | 5/5 PASS on `cuda:0` (Warp 1.16.0 + ZLUDA): rigid stack contact (`XPBD`), articulation PD (`Featherstone`), 16×16 cloth drape (`VBD`), 768-particle MPM fluid dam-break (`ImplicitMPM`), 256-env stepping (**1,003,155 env-steps/sec**) | `scripts/probe-zluda-newton-full-physics.py` |
| **GPU Parallel Robot RL** | Proven | 256-env CartPole (`1.536M` env-steps in `2.56 s`, **599,035 env-steps/sec**): held-out return `30.17 → 119.43 / 120.0`, upright **`0% → 100%`** (`0.77°` mean abs angle) | `scripts/probe-zluda-newton-rl-train.py` |
| **Real-Time Showcase Demo** | Proven | Robot + cloth + MPM fluid + dynamic Storm shadows in one live Isaac Sim scene (`9.14 s` for 75 steps + 4× 1280×720 captures) | `./scripts/run-radeon-showcase-demo.sh` |
| **ROS 2 (Bundled Humble)** | Proven | `/clock`, `/joint_states`, `joint_command` (pos/vel/effort), Storm `/camera/image_raw` + `/camera/image/compressed`, Vulkan ray-query `/camera/depth/image_raw` (`1.9999..4.0000 m` metric oracle) | `./scripts/run-isaac-radeon.sh --with-cpu-provider --with-ros2` |
| **Vulkan Ray / GPU LiDAR (P13–P22)** | Proven | Persistent USD BLAS/TLAS cache, async loaned LiDAR frames, single-CB chained P18+P19 compaction (`0.547 → 0.110 ms`, **4.96×**, bit-exact), DMA-BUF + timeline external-memory primitives | `scripts/run-p17..p22-*.sh` |
| **GPU-PhysX under ZLUDA** | Bounded | 61/61 modules load, 465/485 kernels resolve, 18 broadphase kernels pass, first runtime HSA fault isolated at `initializeSapBox1DLaunch` (use **Newton 1.2.1** for GPU physics/RL or **CPU PhysX** for legacy PhysX stages) | `docs/research/PHYSX_GPU_ZLUDA_485_KERNEL_AUDIT_2026-12-08.md` |
| **NVIDIA RTX Path Tracing** | Out of scope | Not claimed or spoofed; Hydra Storm + Vulkan ray queries are used instead | — |

---

## Quick Start

### Prerequisites
- Linux x86_64 with AMD Radeon GPU (tested on RX 7800 XT / Navi 32, Mesa RADV Vulkan 1.4, ROCm/HIP in `/opt/rocm/lib`)
- Local NVIDIA Isaac Sim 6.0.1 installation (default path: `$HOME/isaacsim`, override with `ISAAC_ROOT=/path/to/isaacsim`)

### 1. Launch the Radeon Isaac Sim Editor
```bash
./scripts/run-isaac-radeon.sh
```
By default this enables both opt-out compatibility bridges:
- **Bounded ZLUDA CUDA-compatibility lane** (`ISAAC_RADEON_DISABLE_ZLUDA=1` to disable): bootstraps pinned ZLUDA v7-preview.3 and applies the PCI-scoped RADV UUID shim so Omniverse CudaInterop matches the real physical Radeon GPU without spoofing.
- **Native Hydra Storm dynamic shadow-map bridge** (`ISAAC_RADEON_DISABLE_STORM_SHADOWS=1` to disable): activates OpenUSD 25.11 `HdxShadowTask` + `UsdLux.ShadowAPI` dynamic shadows and stage-only lighting.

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

- [`docs/README.md`](docs/README.md) — Documentation index
- [`docs/CURRENT_STATUS.md`](docs/CURRENT_STATUS.md) — Exact RX 7800 XT hardware receipts and active boundaries
- [`scripts/README.md`](scripts/README.md) — Entry-point script map
- [`RUNBOOK_FISH.md`](RUNBOOK_FISH.md) — Local validation runbook
- [`AGENTS.md`](AGENTS.md) — Repository engineering and evidence discipline
- [`docs/research/PHYSX_GPU_ZLUDA_485_KERNEL_AUDIT_2026-12-08.md`](docs/research/PHYSX_GPU_ZLUDA_485_KERNEL_AUDIT_2026-12-08.md) — PhysX GPU 61-module / 485-kernel & runtime fault audit

---

## License and Third-Party Notices

This repository's original source code and documentation are licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).

Pinned external build/runtime dependencies are recorded in [`third_party/manifest.lock`](third_party/manifest.lock) and [`docs/THIRD_PARTY_SOURCE_NOTES.md`](docs/THIRD_PARTY_SOURCE_NOTES.md) (Khronos Vulkan-Headers, glslang, and on-demand ZLUDA v7-preview.3). NVIDIA Isaac Sim, OpenUSD, Newton, and Warp remain subject to their respective upstream licenses and are not redistributed here.
