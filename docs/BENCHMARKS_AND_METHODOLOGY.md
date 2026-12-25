# Benchmark Methodology, Validation Tiers, & Reproducibility Guide

This document defines the exact test methodology, validation boundaries, scene/physics/renderer configurations, and one-command reproducers behind every result cited in [`README.md`](../README.md) and [`docs/CURRENT_STATUS.md`](CURRENT_STATUS.md).

---

## 1. Reference Testbed & Environment

All live hardware receipts below were collected on a single local workstation without an NVIDIA GPU installed:

| Component | Exact Reference Specification |
|---|---|
| **GPU** | **AMD Radeon RX 7800 XT** (`16,368 MiB` VRAM, RDNA3 `gfx1101`, PCI `1002:747e`, `0000:03:00.0`) *(secondary Ryzen iGPU `1002:13c0` / `gfx1036` isolated via `MESA_VK_DEVICE_SELECT` + KFD dGPU auto-selection in `scripts/common-env.sh`)* |
| **CPU / RAM** | AMD Ryzen 7 9800X3D (8C / 16T), 32 GiB DDR5 |
| **OS / Kernel** | CachyOS / Arch Linux, kernel `7.3.9-1-cachyos-eac` |
| **Vulkan Driver** | Mesa `26.3.1`–`26.3.2` RADV (`ACO`, `VK_KHR_ray_query`, `VK_KHR_acceleration_structure`, `VK_KHR_external_memory_fd`) |
| **ROCm / HIP** | Host ROCm `10.2.0` (`HIP 7.17`) + in-process `torch==2.11.0+rocm7.1` |
| **CUDA Translation** | Patched ZLUDA `v7-preview.3` (`13` atomic patches in [`compat/zluda-upstream-patches/`](../compat/zluda-upstream-patches/)) |
| **Isaac Sim / Isaac Lab** | NVIDIA Isaac Sim `6.2.0-rc.14+release.52805.02189a84.gl` (official 6.2.0 GA; earlier 6.0.1 cards noted below), Isaac Lab `v3.0.0` (`newton 1.6.1`, `warp 1.17.0`) & **`v3.1.0`** (`newton 1.9.0`, `warp 1.20.1` / CUDA 13.4, `mujoco-warp 4.1.0`) |

### Independent Reproduction & Live Telemetry Wrapper

Every benchmark below can be run verbatim from the repository root. To capture live **GPU utilization (`gpu_busy_percent`), VRAM baseline/peak/delta (`mem_info_vram_used`), SCLK, temperature, and power** alongside any command on Linux `amdgpu`, wrap the command with [`scripts/bench-telemetry.py`](../scripts/bench-telemetry.py):

```bash
# Example: record GPU util %, peak VRAM MiB, and wall time around any probe
python3 scripts/bench-telemetry.py --interval-ms 100 --json-out /tmp/receipt.json -- \
  ./python.sh -B scripts/probe-warehouse-mdl-pathtracer.py

# Or run the full integrated regression suite with automated receipt verification
./scripts/run-radeon-regression-suite.sh --quick --json-summary /tmp/radeon-quick.json
./scripts/run-radeon-regression-suite.sh --full --check-baseline --json-summary /tmp/radeon-full.json
```

> **Honest telemetry note:** Where a table cell below lists VRAM, it was directly measured during that probe run (`mem_info_vram_used` / `torch.cuda` / `rpt_get_stats_v2`). Where `gpu_busy_percent` was not separately logged during an earlier run, it is explicitly marked *"measure via `bench-telemetry.py`"* rather than estimated.

---

## 2. Three-Tier Validation Taxonomy

To avoid conflating low-level kernel compilation with full application reliability, every claim in this repository is categorized into one of three explicit tiers:

| Tier | Scope | What PASS Proves | What PASS Does **Not** Prove |
|---|---|---|---|
| **Tier 1 — Kernel & ABI Symbol Validation** | Driver symbol exports, PTX→RDNA3 module compilation, kernel entrypoint lookup, C ABI struct/version handshake | Every binary symbol resolves and every embedded CUDA fatbin compiles cleanly to RDNA3 ISA under ZLUDA | Does **not** by itself prove that every kernel executes with correct numerical output in a complex USD scene |
| **Tier 2 — Subsystem & Numerical Parity Validation** | Isolated physics scenes (GPU vs CPU parity & determinism), mesh narrowphase/SDF contact tests, optical/BSDF/ReSTIR-GI/AOV renderer tests, Vulkan P17 sensor & P22 DMA-BUF IPC tests | Correct numerical trajectories, contact forces, energy conservation, zero leaks, and deterministic execution within the target subsystem | Does **not** measure full-scene interactive editor throughput or multi-subsystem contention |
| **Tier 3 — Application-Level End-to-End Validation** | Full unmodified Omniverse warehouse USD scenes, multi-env Isaac Lab v3.0.0 RL training loops, Kit + PhysX + PointInstancer + Path Tracer viewport soaks, unmodified official Isaac Sim examples/SDG/ROS 2/importers, closed-loop Nav2 | Full-stack stability, convergence, VRAM leak freedom, and real-world throughput across coupled physics + rendering + sensors + RL/ROS 2 | Hardware-specific throughput scales with GPU CU count, RT core generation, and desktop vs headless display load |

---

## 3. Tier 1 — Kernel & ABI Symbol Validation Receipts

| Check | Exact Test Scope | Configuration & Mode | Measured Result | Reproducer |
|---|---|---|---|---|
| **Stock PhysX 5 GPU Modules & Kernels** | Loads all **61** embedded CUDA fatbins from `libPhysXGpu_64.so` (`PxGpuGetCudaModuleTable`) via `cuModuleLoadDataEx` and resolves all **485** kernel entrypoints (`PxGpuGetCudaFunctionTable`) via `cuModuleGetFunction` under patched ZLUDA | Standalone Python + `libcuda.so.1` (ZLUDA), `--strict-functions`, **Headless** | **`61/61` modules loaded**, **`485/485` (`100%`) kernels resolved** (including `.callprototype` devirtualized `convexCore*` & `PxPBDParticleSystem` `ps_*` families) | [`scripts/probe-zluda-physx-modules.py`](../scripts/probe-zluda-physx-modules.py) (`--strict-functions`) |
| **PhysX 5 CUDA Driver Symbols** | Checks every CUDA Driver API `cu*` symbol imported by `libPhysXGpu_64.so` against ZLUDA exports | Standalone symbol/attribute check, **Headless** | **`50/50` symbols exported**; `VMM` (`VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED=0`) honestly reported unsupported | [`scripts/probe-zluda-attributes.py`](../scripts/probe-zluda-attributes.py) |
| **Path Tracer C ABI v5 Handshake** | Verifies `rpt_abi_version() == 5`, `rpt_struct_sizes()` header↔`ctypes` parity, zero host RPATH, `-Wl,-z,defs` clean on Arch & Ubuntu 24.04 Docker (`glibc 2.39`) | Offline unit test + Ubuntu 24.04 container smoke, **Headless** | **`UBUNTU24_V0715_ABI_SMOKE=PASS abi_version=5`** | [`scripts/build-ubuntu-pathtracer-docker.sh`](../scripts/build-ubuntu-pathtracer-docker.sh) |

Full kernel-level audit receipt: [`docs/research/PHYSX_GPU_ZLUDA_485_KERNEL_AUDIT_2026-12-08.md`](research/PHYSX_GPU_ZLUDA_485_KERNEL_AUDIT_2026-12-08.md).

---

## 4. Tier 2 — Subsystem & Numerical Parity Validation Receipts

### 4.1 PhysX 5 GPU (ZLUDA) vs PhysX 5 CPU 1-to-1 Parity & Determinism

> **Reference caveat:** Comparisons are against **local host PhysX 5 CPU** (`broadphase=MBP`, `solver=TGS`, `enableGPUDynamics=False`), **not** an NVIDIA GPU reference. Both runs execute identical USD scenes in isolated subprocesses with identical `t=0` tensor states (`dt = 1/60 s`, `g = 9.81 m/s²`, `CCD = False`, `env_count = 1`, **Headless**).

| Scenario | Scene / Robot / Collision Geometry | Physics Config & Steps | Measured GPU (ZLUDA) vs CPU Parity | Reproducer |
|---|---|---|---|---|
| **`ballistics_and_bounce`** | 1.0 kg sphere (`r = 0.25 m`, `z0 = 2.0 m`, `vx = 1.5 m/s`) vs ground plane; `mu = 0.05`, `e = 0.60` | `TGS`, `GPU` vs `MBP`, `dt = 1/60 s`, **90 steps** (1.5 s), `RigidBodyView` (`cuda:0`) | Max pos err **`2e-6 m`**, bounce apex err **`0.0 m`** (`0.8524 m`), analytic free-fall err PASS | `./python.sh -B scripts/probe-physx-gpu-vs-cpu-parity.py` |
| **`friction_sliding`** | 2.0 kg cube (`0.5 m` edge, `vx = 3.0 m/s`) sliding on flat ground; `mu_s = mu_d = 0.40`, `e = 0.0` | `TGS`, `GPU` vs `MBP`, `dt = 1/60 s`, **120 steps** (2.0 s), `RigidBodyView` (`cuda:0`) | Max pos err **`6.4e-5 m`**, final `x` err **`4e-5 m`** vs CPU & analytic `v0²/(2μg)` | Same (`probe-physx-gpu-vs-cpu-parity.py`) |
| **`stacked_boxes_and_contacts`** | 4× 1.0 kg stacked cubes (`0.4 m` edge) on ground; `mu = 0.60`, `sleepThreshold = 0.0`, `ContactReportAPI` | `TGS`, `GPU` vs `MBP`, `dt = 1/60 s`, **120 steps** (forces averaged over steps `90..119`), `RigidContactView` (`cuda:0`) | Max final box pos err **`0.000458 m`**; vertical support force **`39.323 N`** vs CPU **`39.249 N`** (`0.188%` rel err; analytic `4mg = 39.240 N`) | Same (`probe-physx-gpu-vs-cpu-parity.py`) |
| **`articulation_drive_and_pendulum`** | 2-DoF fixed-base articulated arm (`Base 5 kg` → `Link0 1 kg` PD `kp=400, kd=40`, target `q0=0.75 rad` → passive `Link1 0.6 kg` `kd=0.5`) | `TGS`, `GPU` vs `MBP`, `dt = 1/60 s`, **120 steps**, `ArticulationView` (`cuda:0`) | `q0` RMSE **`0.000121 rad`**, `q1` RMSE **`0.011003 rad`**, max joint err **`0.024939 rad`** | Same (`probe-physx-gpu-vs-cpu-parity.py`) |
| **`mesh_convex_decomp_vs_trimesh`** | Dynamic non-convex torus (`480 tris`, `convexDecomposition`) dropped into static concave parabolic bowl (`triangleMesh`, `approximation="none"`) | `TGS`, `GPU` vs `MBP`, `dt = 1/60 s`, **120 steps** | Final `z` err **`1e-5 m`**, radial err **`2e-5 m`**, early free-fall RMSE **`0.0 m`** | Same (`probe-physx-gpu-vs-cpu-parity.py`) |
| **`gpu_determinism_repeat`** | 2 fresh GPU subprocesses running `articulation_drive_and_pendulum` | `TGS`, `GPU`, `dt = 1/60 s`, **120 steps** × 2 isolated runs | Max joint diff **`0.0 rad`**, max velocity diff **`0.0 rad/s`** (bit-exact repeatability) | Same (`probe-physx-gpu-vs-cpu-parity.py`) |

### 4.2 PhysX 5 GPU Non-Convex Mesh, Tensor API, & PBD Particle Suites

| Suite | Exact Scene & Collision Geometry | Physics Config, Steps, Mode | Measured Result | Reproducer |
|---|---|---|---|---|
| **6-Case Mesh-to-Mesh Collisions** | 1) dyn `convexHull` vs static `triangleMesh`; 2) dyn vs dyn `convexDecomposition`; 3) dyn `convexDecomposition` vs static `triangleMesh`; 4) dyn vs static `sdf` (`res=64`); 5) dyn vs dyn `sdf` (`res=64`); 6) 36 mixed bodies (`16` spheres + `8` boxes + `8` capsules + `4` `convexDecomposition` tori) into static `1,152-tri` (`24×24×2`) concave `triangleMesh` bowl. Tori: `480 tris` (`20×12`) | `enableGPUDynamics=True`, `broadphase=GPU`, `solver=TGS`, `g=9.81`; **90 updates** (cases 1–5) / **180 updates** (case 6); isolated subprocess per case; **Headless** | **6/6 PASS**, `0` contact buffer overflows, `0` GPU memory faults | `./python.sh -B scripts/probe-zluda-physx-mesh-collisions.py` |
| **`omni.physx.tensors` GPU Views** | 1-DoF articulated arm (`kp=800, kd=80, target=0.75 rad`) + 2.0 kg falling cube with `ContactReportAPI` | `enableGPUDynamics=True`, `broadphase=GPU`, `suppressReadback=True`, `dt = 1/60 s`, **60 steps**, Warp `cuda:0`, **Headless** | **PASS**: `ArticulationView` tracking err `1.5e-5 rad`, `RigidContactView` peak `431.4 N` | `./python.sh -B scripts/probe-zluda-physx-tensors.py` |
| **`convexHull` + `PxPBDParticleSystem`** | 2 dynamic 8-face octahedra (`convexHull`) + `6×6×6` (**216 particles**) PBD fluid block (`contactOffset=0.05`, `solverPosIters=4`) | `enableGPUDynamics=True`, `broadphase=GPU`, `solver=TGS`, **120 updates**, **Headless** | **PASS**: `0` NaNs, zero GPU faults across `.callprototype`-devirtualized `convexCore*` & `ps_*` kernels | `./python.sh -B scripts/probe-zluda-physx-convex-and-particles.py` |

### 4.3 `HdRadeonPathTracer` Subsystem & Optical Benchmarks (Headless Vulkan `VK_KHR_ray_query`)

| Benchmark | Resolution & Scale | SPP / Bounces / Denoiser | Scene Complexity | Measured Result & VRAM / Notes | Reproducer |
|---|---|---|---|---|---|
| **1080p Upscaling (`0.67× → 1080p`) vs Native (`v7.3` Kitless C ABI)** | `1920×1080` (`1.0×` vs `0.67×` trace `1286×724` + Catmull-Rom + RCAS) | `1 SPP`, `3 bounces`, Split-NRD SVGF + FXAA/RCAS, `8` timed iters (median of last 6) | 4 meshes (`6,144-tri` sphere + `2,450-tri` deformable cloth + PBR box + floor = `8,608 tris`), 4 textures + HDRI, 1 key light | Native: **`18.82 ms` (`53.1 FPS`)** → Upscaled: **`9.63 ms` (`103.8 FPS`, `1.95×`)**; BLAS compaction **`33.61%` BVH VRAM saved** (`1.37 → 0.91 MB`); deformable cloth BLAS refit **`0.808 ms`** *(GPU util: measure via `bench-telemetry.py`)* | `./scripts/run-isaaclab-radeon.sh python -B scripts/probe-pathtracer-v73-and-kitless-v2.py` |
| **1080p Multi-Light + Glass + Moving Cube (`v7.2` Kit Hydra)** | `1920×1080` (`1.0×` native) | `2 SPP` & `4 SPP`, `6 bounces`, Split-NRD SVGF (OIDN OFF), `40` animated frames (`8` warmup) | 12 lights (`6` SphereLights + `6` RectLights) + DomeLight, transmissive MaterialX glass sphere (`IOR 1.52`), chrome sphere, rotating matte cube | GPU renderPass: **`25.02 ms` (`580.1 MRays/s`, `40.0 FPS`)** @ 2 SPP; **`36.98 ms` (`785.1 MRays/s`, `27.0 FPS`)** @ 4 SPP (`0` BLAS rebuilds); MaterialX/Multi-UV/`<UDIM>` **8/8 PASS** | `./python.sh -B scripts/probe-radeon-pathtracer-v72-materialx-udim-1080p.py --spp 4` |
| **ReSTIR-GI Spatial Reuse (Raw MC Parity, Denoiser OFF)** | `512×384` (`1.0×`) | `4 SPP` vs `128 SPP` unbiased MC ref, `denoiser=off`, `fxaa=0` | Indirect-only 2-room Cornell partition scene (`6 cm` opaque divider wall) | **8/8 PASS**: HF noise **`−68.5%`** vs MC (`−71.9%` vs temporal), **`+6.63 dB`** PSNR, energy ratio **`1.027`** vs 128-SPP ref, **`0.000`** light leak, `+0.09 ms` overhead | `./python.sh -B scripts/probe-radeon-pathtracer-restir-gi-spatial.py` |
| **Warehouse Scale Standalone C ABI (`PointInstancer` / TLAS)** | `1280×720` & `1920×1080` (`1.0×`) | `2 SPP`, `4 bounces`, ReSTIR-DI/GI + SVGF + FXAA | **2,048 instances / 3.10M instanced tris** (`6` unique deduped BLASes, `12` RectLights), `200` dynamic TLAS updates | Upload+BLAS **`4.43 ms`** (`+7.5 MB` BVH VRAM), in-place TLAS **`0.219 ms`** median (`p95 = 0.231 ms`, **`0.0 MB` VRAM delta** `2868.1 → 2868.1 MB`), **`19.28 ms` (`51.9 FPS`)** @ 720p, **`42.47 ms` (`23.5 FPS`)** @ 1080p | See `docs/CURRENT_STATUS.md` (Phase 1–2 receipt) |
| **Advanced MDL/MaterialX BSDFs, v7 Features & AOVs** | `1024×512` (MDL), `320×240` (v7 / AOVs) | `4 SPP` / `16`–`36` frames, Split-NRD SVGF | Aniso GGX, backlit SSS, dual-lobe clearcoat, Charlie sheen; emissive/AO maps, mesh-light NEE, Cylinder/Portal lights, ReSTIR-GI, 5 Vulkan→HIP zero-copy AOVs | MDL **4/4 PASS**; v7 **7/7 PASS** (`restir_gi` `6.67` luma vs `6.40` 128-SPP MC ref; `5/5` zero-copy AOVs); AOVs **8/8 PASS** | `./python.sh -B scripts/probe-radeon-pathtracer-mdl-advanced.py` & `probe-radeon-pathtracer-v7-features.py` |
| **P17 Vulkan Sensors & P22 Two-Process DMA-BUF IPC** | Depth/LiDAR (`16-ch`), `4096` pts / `1 MiB` `PointCloud2` | Native Vulkan Ray-Query + `AF_UNIX` `SCM_RIGHTS` + `SO_PEERCRED` across 2 OS processes | Persistent BVH + `dma-buf` zero-copy descriptor (`118 B` wire, `0 B` payload copy) | Depth **`0.428 ms`**, 16-ch LiDAR **`0.337 ms`**, 1 MiB `dma-buf` **`0.053 ms`**, **P22 PASS** (`4096/4096` pts verified, stale-token rejection PASS) | `./scripts/run-p22-two-process-ipc.sh` |

---

## 5. Tier 3 — Application-Level End-to-End Validation Receipts

### 5.1 Official Omniverse Warehouse MDL Path Tracing + Newton GPU Coexistence (`v0.7.15`)

- **Experience / Mode:** `compat/apps/isaacsim.exp.full.newton.kit`, `HdRadeonRendererPlugin` + `isaacsim.physics.newton`, **Headless Kit viewport** (interactive GUI launched identically via `./isaac-sim.newton.sh --radeon-pathtracer`).
- **Config:** `1047×580`, `ISAAC_RADEON_PT_QUALITY=realtime` (`RenderScale=0.67` → `702×389` internal, `2 SPP/frame`, `4 bounces`, `maxSamples=32`, Split-NRD SVGF + Catmull-Rom + contrast-gated RCAS + FXAA; auto-OIDN gated to `>= 64 SPP`), `40` moving-camera benchmark frames after `5` warmup frames.
- **Reproducer:** `./python.sh -B scripts/probe-warehouse-mdl-pathtracer.py`

| Scene | Complexity | Moving-Camera FPS (Kit Wall) | `v0.7.14 → v0.7.15` Grain Metrics (Track-7 Patches, `1.0× realtime` / `0.67× realtime`) | Coexistence / Reclamation |
|---|---|---|---|---|
| **`full_warehouse.usd`** | `3,471` MDL/UE4 materials, `131` remote S3 textures, `141` deduped BLASes | **`52.15 FPS`** (`19.17 ms/frame`) | `floor_center_specular`: `hp2 1.29 → 0.65` (`−50%`), `16–33 px` blotch `405.3 → 11.6` (`−97%`); `wall_upper_flat` & `floor_right_flat` `sp>5`: `28.9/41.1 → 0.0` (`−100%`) | Verified textured aisle + overview captures |
| **`small_warehouse_digital_twin.usd`** | `100` OmniPBR/OmniGlass materials, `125` remote textures, `117` deduped BLASes | **`42.05 FPS`** (`23.78 ms/frame`) | `1.0×`: `floor_right_specular` `hp2 3.22 → 1.27` (`−60.6%`), `sp>10 96.8 → 0.0` (`−100%`), all-6 mean `sp>10 17.4 → 1.2` (`−93%`). `0.67×`: **`0.0` speckles across all 6 patches**, `hp2 1.11 → 0.98`. `balanced` 80-SPP pure SVGF: `sp>10 = 0.2`, `hp2 = 1.28` | Stage-switch texture reclamation freed all `131` prior textures cleanly; Newton GPU Play PASS (`6` degenerate colliders auto-sanitized in Session Layer) |
| **Live Newton GPU Drop in Same Kit Process** | `0.6 m` dynamic cube dropped from `z = 2.0 m` onto ground mesh, `65` physics steps | — | Visually confirmed in `HdRadeonPathTracer` (`orange_top: 13,689 → 0`, `orange_bot: 0 → 14,098`) | Settled at `z = 0.2999 m` (exact `0.3000 m`); `tl.stop()` cleanly restored `z = 2.0 m` |

### 5.2 Full Kit + PhysX 5 GPU + Articulations + PointInstancer + Path Tracer Viewport Soaks

| Workload | Scene / Robot / Collision Geometry | Physics & Render Config | Measured Result & VRAM | Mode |
|---|---|---|---|---|
| **Multi-Articulation + PointInstancer 300-Frame Soak** | `8` dynamic articulations + `TriangleMesh` floor collider + `256` `UsdGeom.PointInstancer` (`VtQuathArray`) | GPU PhysX 5 (`TGS + GPU broadphase`) + `HdRadeonPathTracer` `1280×720`, `balanced` (`4 SPP`, `1.0×`), **300 frames** | **`77.0 avg FPS`** (`3.90 s`, median `3.79 ms`, p95 `40.78 ms`), all 8 articulations settled at `z = 0.225 m`, VRAM **`2929.95 → 2926.22 MB`** (`−3.73 MB` delta), `0` faults | Headless Kit viewport (`docs/CURRENT_STATUS.md`) |
| **1,024-Instance Warehouse + 8 Dynamic AMRs** | `1,024` rotated `PointInstancer` instances (`3` prototypes, `VtQuathArray`) + `8` moving AMRs | `HdRadeonPathTracer` `1280×720`, `balanced` (`4 SPP`, `1.0×`), zero-copy Vulkan↔HgiGL interop, frames `50..99` | **`32.7–34.3 ms/frame` (~30 FPS)**, VRAM **`2541.62 → 2541.62 MB`** (`0.00 MB` delta), `0` crashes | Headless Kit viewport (`docs/CURRENT_STATUS.md`) |
| **16-Env PhysX 5 GPU Mesh Manipulation RL** | `16` envs (`4×4` grid): `200-tri` concave `triangleMesh` tray + dynamic `320-tri` `convexDecomposition` torus + dynamic pusher (`omni.physics.tensors` `cuda:0`) + PyTorch ROCm MLP (REINFORCE) | `enableGPUDynamics=True`, `GPU` broadphase, `TGS`, `dt = 1/60 s`, **`24` eps × `45` steps = `1,080` steps (`17,280` env-steps)** + final `640×360` `4 SPP` Path Tracer showcase | **`1,740.3 env-steps/s`** (`9.93 s`), reward **`−0.4716 → −0.2047`**, goal dist **`0.3768 → 0.053 m`** (eval `0.1863 m`), `0` faults | Headless (`./python.sh -B scripts/probe-physx-mesh-manipulation-rl.py`) |

### 5.3 Official Unmodified Isaac Lab `v3.0.0` RL Matrix (Hardware CUDA Graph ON, Headless)

- **Stack:** Unmodified `_deps/IsaacLab` `v3.0.0` + `newton==1.6.1` (`newton_mjwarp` / coupled `newton_vbd`) + `warp-lang==1.17.0` (ZLUDA Patch `0012`) + native `torch==2.11.0+rocm7.1` (`rsl_rl 5.5.1` / `rl_games` / `skrl` / `sb3`), **Headless**, `use_cuda_graph=True` default (`graph_conditional=False`).
- **Full 9-task + 4-framework matrix:** [`docs/ISAACLAB_ON_RADEON.md`](ISAACLAB_ON_RADEON.md). Key verified receipts:

| Task | Envs | Robot / Physics / Renderer | Steps / Iterations | Throughput & VRAM | Reproducer |
|---|---|---|---|---|---|
| **`Isaac-Cartpole-Direct`** | `8,192` | Cartpole (`newton_mjwarp` + CUDA Graph + `rsl_rl` PPO) | `15` PPO iters (`17 s` wall, graph capture `0.334 s`) | **`302,811 steps/s`** | `./scripts/run-isaaclab-radeon.sh train --task Isaac-Cartpole-Direct --num_envs 8192 --max_iterations 15` |
| **`Isaac-Cartpole-Direct`** | `256` | Cartpole (`newton_mjwarp`, Eager vs CUDA Graph A/B) | `300` raw steps (`76,800` env-steps) + `15` PPO iters | **`31,266 env-steps/s`** (`11.61×` vs eager `2,693`), **`0.0 MB` VRAM delta**; PPO **`20,873 steps/s`** (ep len `9.06 → 113.65`) | `./scripts/run-isaaclab-radeon.sh --verify` |
| **`Isaac-Reorient-Cube-Shadow-Direct`** | `256` | 24-DoF Shadow Dexterous Hand + cube (`newton_mjwarp` + CUDA Graph) | `5` PPO iters (`57 s` wall) | **`8,696 steps/s`** | `./scripts/run-isaaclab-radeon.sh train --task Isaac-Reorient-Cube-Shadow-Direct --num_envs 256 --max_iterations 5` |
| **`Isaac-Velocity-Rough-UnitreeGo2`** | `256` | Unitree Go2 quadruped + rough terrain + `RayCaster` (`newton_mjwarp` + CUDA Graph) | `5` PPO iters (`44 s` wall) | **`6,132 steps/s`** | `./scripts/run-isaaclab-radeon.sh train --task Isaac-Velocity-Rough-UnitreeGo2 --num_envs 256 --max_iterations 5` |
| **`Isaac-Velocity-Flat-G1`** | `256` | Unitree G1 humanoid (`newton_mjwarp` + CUDA Graph) | `5` PPO iters (`35 s` wall) | **`4,485 steps/s`** | `./scripts/run-isaaclab-radeon.sh train --task Isaac-Velocity-Flat-G1 --num_envs 256 --max_iterations 5` |
| **`Isaac-Cartpole-Camera-Direct` (Vulkan Path Tracer)** | `16` | Cartpole + kitless `RadeonPathTracerRenderer` (`160×160` RGB batched `640×640` atlas, `2 SPP`, SVGF, CUDA Graph ON) | `200` steps (`3,200` env-steps, `2.54 s`) | **`1,259.5 env-steps/s`**, batched GPU **`1.217 ms`** median (`p95 = 1.732 ms`), `blas_builds: 1→1`, VRAM **`2299.46 → 2299.46 MB` (`0.0 MB` delta)** | `./scripts/run-isaaclab-radeon.sh --verify-pathtracer` |
| **`Isaac-Lift-{Soft,Cable,Cloth}-Franka`** | `16` | Franka 7-DoF + coupled `MJWarp + VBD` deformables (`pytetwild`) | `3` PPO iters each | **`276` / `181` / `138 steps/s`** | `./scripts/run-isaaclab-radeon.sh train --task Isaac-Lift-Cloth-Franka --num_envs 16 --max_iterations 3` |

### 5.4 Unmodified Official Isaac Sim 6.0.1 Sensors, Replicator SDG, ROS 2, & Importers

All run unmodified against `$ISAAC_ROOT/standalone_examples/...` (**Headless**):

| Official Example / Workflow | Exact Verification Result |
|---|---|
| `isaacsim.sensors.experimental.rtx/camera_annotator_devices.py --test` | **`3/3 [PASS]`** (Warp `cuda:0` + pre-allocated `out=` vs CPU parity for RGB, depth, pointcloud) |
| `camera_opencv_pinhole.py --test`, `camera_opencv_fisheye.py --test`, `camera_tiled.py --test` | **PASS** (GPU OpenCV distortion & 2×2 tiled RGB/depth PNGs visually verified) |
| `isaacsim.replicator.examples/sdg_getting_started_01.py --test` | **`[SDG][Test][PASS]`** (`rgb_*.png`, `bounding_box_2d_tight_*.npy`, labels/prim-path JSONs) |
| `isaacsim.ros2.bridge/camera_periodic.py --test` & `rtx_lidar.py --test` | **PASS** — separate-process `rclpy` subscribers received `/rgb` (`1280×720` `rgb8`), `/depth` (`32FC1`), `/camera_info` (`plumb_bob`), `/point_cloud` (`5,760` pts `PointCloud2`), and `/scan` (`360` rays / `319` hits) |
| `scripts/probe-nav2-closed-loop-radeon.py` | **PASS** (`clock=101`, `odom=101`, `scan=17`, `cmd=210`; detected wall at `1.232 m`, turned `+70.5°`, cleared to `8.0 m`, traveled `1.086 m` in `7.97 s`) |
| `urdf_import.py --test` & `mjcf_import.py --test` | **PASS** (`carter.urdf → carter.usda`, `nv_ant.xml → nv_ant.usda`) |

---

## 6. Flagship Benchmark Cards (Full Experimental Conditions)

To make each headline result unambiguous—whether it exercises rigid-body mesh contacts, articulated robotics RL, or full-scene hardware path tracing—the cards below spell out every exact condition behind our five primary benchmarks.

### Benchmark Card 1: GPU PhysX 5 Complex-Mesh Manipulation RL

- **Tier:** Tier 3 (Application-Level E2E — non-convex mesh collision + GPU tensor RL; **not** a multi-joint arm)
- **Isaac Sim version:** `6.0.1-rc.7+release.42383.32955d8d.gl`
- **GPU / CPU:** AMD Radeon RX 7800 XT (`16 GiB`, `gfx1101`) / Ryzen 7 9800X3D
- **Physics backend:** Stock PhysX 5 GPU (`libPhysXGpu_64.so`) through patched ZLUDA (`0001`–`0013`) + `omni.physics.tensors` Warp `cuda:0` zero-copy to `torch 2.11.0+rocm7.1`
- **Environment count:** `16` (`4×4` grid, `2.0 m` spacing)
- **Actuator / Robot:** Velocity-controlled rigid cylindrical end-effector pusher (`UsdGeom.Cylinder`, `r = 0.065 m`, `h = 0.14 m`, `mass = 4.0 kg`, actuated via `RigidBodyView.set_velocities` on `cuda:0` — *not* an articulated manipulator; for articulated robots see Card 5)
- **Scene:** Procedural USD stage generated by `scripts/probe-physx-mesh-manipulation-rl.py` (`/World/Envs/env_00..15`)
- **What is being manipulated:** Each env contains a static concave tray (`1.6 m × 1.6 m`, `200 tris`) and a dynamic non-convex torus (`major_r = 0.14 m`, `minor_r = 0.045 m`, `320 tris`, `mass = 0.5 kg`). A PyTorch ROCm Gaussian MLP (`6→32→2`, `Tanh`, REINFORCE + Adam `lr=0.05`) learns from an adverse initial bias to push the torus `+0.38 m` in `+X` onto an emissive goal pad inside the concave tray.
- **Collision geometry:** Dynamic `convexDecomposition` torus (`320 tris`) vs static concave `triangleMesh` tray (`approximation="none"`, `200 tris`) + rigid cylinder pusher *(SDF-vs-SDF & SDF-vs-static are validated separately in Tier 2 `probe-zluda-physx-mesh-collisions.py`)*
- **Physics configuration:** `enableGPUDynamics=True`, `broadphase=GPU`, `solver=TGS`, `suppressReadback=True`, `gravity=9.81 m/s²`
- **Physics timestep:** `dt = 1/60 s` (`0.01667 s`)
- **Simulation duration:** `24` episodes × `45` steps = `1,080` physics steps (**`17,280` env-steps** in `9.93 s` wall time, plus 1 `45`-step greedy eval rollout and a `640×360` `4 SPP` `HdRadeonPathTracer` snapshot)
- **GPU physics enabled:** Yes (`cuda:0`, `suppressReadback=True`)
- **GUI or headless:** **Headless** (`SimulationApp({"headless": True})`, rate limit disabled)
- **Measured throughput & learning:** **`1,740.3 env-steps/s`** (`9.93 s`); mean reward `−0.4716 → −0.2047`; mean goal distance `0.3768 m → 0.053 m` (eval `0.1863 m`); max torus displacement `0.7475 m`; `0` GPU faults / overflows
- **VRAM & CPU/GPU utilisation:** Not separately logged in the original probe run; measure live with:
  ```bash
  python3 scripts/bench-telemetry.py -- ./python.sh -B scripts/probe-physx-mesh-manipulation-rl.py
  ```

### Benchmark Card 2: Official Omniverse Warehouse MDL Path Tracing + Newton GPU

- **Tier:** Tier 3 (Application-Level E2E — production Omniverse USD scenes + Newton GPU coexistence)
- **Isaac Sim version:** `6.0.1` (`compat/apps/isaacsim.exp.full.newton.kit`, `HdRadeonRendererPlugin` + `isaacsim.physics.newton`)
- **GPU:** AMD Radeon RX 7800 XT (`16 GiB`, Mesa `26.3.2` RADV)
- **Renderer / Physics backend:** Vulkan `VK_KHR_ray_query` `HdRadeonPathTracer v7.3` (`v0.7.15`) + Newton `1.6.1` (`cuda:0` via ZLUDA)
- **Scenes & complexity:**
  1. Official `Simple_Warehouse/full_warehouse.usd`: `3,471` MDL/UE4 materials, `131` remote S3 textures, `141` deduplicated BLASes
  2. Official `Digital_Twin_Warehouse/small_warehouse_digital_twin.usd`: `100` OmniPBR/OmniGlass materials, `125` remote textures, `117` deduplicated BLASes (stage-switch texture reclamation verified)
  3. Live Newton drop stage: `0.6 m` dynamic cube dropped from `z = 2.0 m` onto ground mesh (`65` steps)
- **Render configuration:** `1047×580`, `ISAAC_RADEON_PT_QUALITY=realtime` (`RenderScale=0.67` → `702×389` trace, `2 SPP/frame`, `4 bounces`, `maxSamples=32`, Split-NRD SVGF + Catmull-Rom + contrast-gated RCAS + FXAA, auto-OIDN gated to `>= 64 SPP`)
- **Benchmark duration:** `5` warmup + `40` moving-camera frames per warehouse scene; `65` physics steps for Newton coexistence + `tl.stop()` Reset-on-Stop
- **GUI or headless:** **Headless Kit viewport** (identical plugin/interop path as `./isaac-sim.newton.sh --radeon-pathtracer`)
- **Isaac Sim 6.2.0 GA Full Verification (2026-12-25):** Re-verified on official Isaac Sim `6.2.0-rc.14` (`PhysX 110.4.4`, `Kit 110.4`) on the same RX 7800 XT testbed: **`17/17` full regression suite PASS** (`442 s`, including `11/11` `official-compat`), **`61/61` modules / `485/485` PhysX 110.4.4 kernels**, `full_warehouse.usd` **`54.80 FPS`** (`18.25 ms`), `small_warehouse_digital_twin.usd` **`48.70 FPS`** (`20.54 ms`), Newton GPU drop `z = 0.2999 m`.
- **Isaac Sim 6.0.1 baseline (`v0.7.15` @ `61f9b49`):** `full_warehouse.usd` **`52.15 FPS`** (`19.17 ms/frame`), `small_warehouse_digital_twin.usd` **`42.05 FPS`** (`23.78 ms/frame`), Newton drop settled `z = 0.2999 m` (exact `0.3000 m`) and reset to `2.0 m`; `digital_twin` `1.0×` `floor_right_specular` `sp>10` **`96.8 → 0.0` (`−100%`)**, `hp2` **`−60.6%`**
- **VRAM & CPU/GPU utilisation:** Measure live on your host with:
  ```bash
  python3 scripts/bench-telemetry.py -- ./python.sh -B scripts/probe-warehouse-mdl-pathtracer.py
  ```

### Benchmark Card 3: 1080p Vulkan Path Tracing (Upscaling & 12-Light Multi-Light)

- **Tier:** Tier 2 (Renderer Subsystem)
- **GPU:** AMD Radeon RX 7800 XT (`16 GiB`, Mesa `26.3.1–26.3.2` RADV)
- **Config A (Kitless C ABI Upscaling):** `1920×1080` (`1.0×` native vs `0.67×` trace `1286×724` + Catmull-Rom + RCAS), `1 SPP`, `3 bounces`, Split-NRD SVGF, `8` iterations (median of last `6`), **Headless**; scene = `8,608 tris` (`6,144-tri` sphere + `2,450-tri` deformable cloth + PBR textured box + floor, `4` textures + HDRI, `1` key light)
- **Measured Result A:** Native **`18.82 ms` (`53.1 FPS`)** → Upscaled **`9.63 ms` (`103.8 FPS`, `1.95×`)**; BLAS compaction **`33.61%` BVH VRAM saved** (`1,366,848 → 907,392 B`); deformable cloth BLAS refit **`0.808 ms`**
- **Config B (Kit Hydra Multi-Light):** `1920×1080` (`1.0×`), `2`/`4 SPP`, `6 bounces`, Split-NRD SVGF (OIDN OFF), `8` warmup + `40` animated frames, **Headless**; scene = `12` colored lights (`6` Sphere + `6` Rect) + DomeLight + MaterialX glass sphere (`IOR 1.52`) + chrome sphere + moving matte cube
- **Measured Result B:** GPU renderPass **`25.02 ms` (`580.1 MRays/s`, `40.0 FPS`)** @ `2 SPP`; **`36.98 ms` (`785.1 MRays/s`, `27.0 FPS`)** @ `4 SPP` (`0` BLAS rebuilds)
- **Reproduction commands:**
  ```bash
  python3 scripts/bench-telemetry.py -- ./scripts/run-isaaclab-radeon.sh python -B scripts/probe-pathtracer-v73-and-kitless-v2.py
  python3 scripts/bench-telemetry.py -- ./python.sh -B scripts/probe-radeon-pathtracer-v72-materialx-udim-1080p.py --spp 4
  ```

### Benchmark Card 4: Full Kit + GPU PhysX 5 + Articulations + PointInstancer + Path Tracer Soak

- **Tier:** Tier 3 (Application-Level E2E — coupled physics + instancing + path tracing leak/stability soak)
- **Isaac Sim version:** `6.0.1` (`HdRadeonRendererPlugin` + GPU PhysX 5)
- **GPU:** AMD Radeon RX 7800 XT (`16 GiB`)
- **Scene & robot:** `8` dynamic articulations dropping onto a `TriangleMesh` floor collider + `256` `UsdGeom.PointInstancer` (`VtQuathArray`) background props
- **Physics & render config:** GPU PhysX 5 (`TGS + GPU broadphase`), `HdRadeonPathTracer` `1280×720`, `balanced` (`4 SPP`, `1.0×`), zero-copy Vulkan↔HgiGL interop
- **Duration / Mode:** **`300` consecutive frames** (`3.90 s`), **Headless Kit viewport**
- **Measured result & VRAM:** **`77.0 avg FPS`** (median `3.79 ms`, p95 `40.78 ms`), all `8` articulations settled at exact `z = 0.225 m`, VRAM **`2929.95 → 2926.22 MB` (`−3.73 MB` delta)**, `0` `rc=600` / page faults *(companion `1,024`-instance warehouse + `8` dynamic AMRs @ `720p` `4 SPP`: **`32.7–34.3 ms/frame`**, VRAM **`2541.62 → 2541.62 MB`**, `0.00 MB` delta)*

### Benchmark Card 5: Official NVIDIA Isaac Lab `v3.0.0` Articulated Robotics RL (CUDA Graph ON)

- **Tier:** Tier 3 (Application-Level E2E — unmodified official NVIDIA Isaac Lab v3.0.0 RL tasks)
- **Stack:** Unmodified `_deps/IsaacLab` `v3.0.0`, `newton==1.6.1` (`newton_mjwarp` / coupled `newton_vbd`), `warp-lang==1.17.0` (ZLUDA Patch `0012`), native `torch==2.11.0+rocm7.1`, `rsl_rl 5.5.1` PPO
- **GPU:** AMD Radeon RX 7800 XT (`16 GiB`, `cuda:0`)
- **GPU physics & CUDA Graph:** Yes (`use_cuda_graph=True` default, `graph_conditional=False`), **Headless**
- **Exact articulated robot workloads & results:**
  - `Isaac-Cartpole-Direct` (`8,192` envs, `15` PPO iters, `17 s` wall): **`302,811 steps/s`** (`CUDA graph took: 0.334 s`)
  - `Isaac-Reorient-Cube-Shadow-Direct` (`256` envs, **24-DoF Shadow Dexterous Hand** in-hand cube reorientation, `5` PPO iters, `57 s`): **`8,696 steps/s`**
  - `Isaac-Velocity-Rough-UnitreeGo2` (`256` envs, **Unitree Go2** quadruped on rough terrain + `RayCaster`, `5` PPO iters, `44 s`): **`6,132 steps/s`**
  - `Isaac-Velocity-Flat-G1` (`256` envs, **Unitree G1** humanoid, `5` PPO iters, `35 s`): **`4,485 steps/s`**
  - `Isaac-Cartpole-Camera-Direct` (`16` envs, kitless `RadeonPathTracerRenderer` `160×160` RGB batched `640×640` atlas `2 SPP` SVGF, `200` steps / `3,200` env-steps, `2.54 s`): **`1,259.5 env-steps/s`**, batched GPU **`1.217 ms`** median, VRAM **`2299.46 → 2299.46 MB` (`0.0 MB` delta)**
- **Reproduction commands:**
  ```bash
  python3 scripts/bench-telemetry.py -- ./scripts/run-isaaclab-radeon.sh train --task Isaac-Reorient-Cube-Shadow-Direct --num_envs 256 --max_iterations 5
  python3 scripts/bench-telemetry.py -- ./scripts/run-isaaclab-radeon.sh train --task Isaac-Velocity-Rough-UnitreeGo2 --num_envs 256 --max_iterations 5
  python3 scripts/bench-telemetry.py -- ./scripts/run-isaaclab-radeon.sh --verify-pathtracer
  ```

---

## 7. Headless vs Interactive GUI Viewport Scope

- **Automated CI / Probe Runs:** All scripts in `scripts/probe-*.py` and `scripts/run-radeon-regression-suite.sh` execute with `SimulationApp({"headless": True})` so they are deterministic and reproducible without an active display server, while still exercising the full Vulkan rendering pipeline (`HdRadeonPathTracer` / Hydra Storm), GPU PhysX 5, Newton, and ROS 2.
- **Interactive Desktop GUI Viewport:** `./isaac-sim.sh` and `./isaac-sim.newton.sh --radeon-pathtracer` run the full X11/Wayland Kit Editor viewport using the same `HdRadeonPathTracer` zero-copy Vulkan↔HgiGL path (expect ~5–15% compositor/UI overhead relative to headless viewport captures depending on desktop resolution and window layout).
- **Known Unsupported Boundaries:** Proprietary NVIDIA OptiX / `omni.hydra.rtx` / DLSS / TensorRT / NVENC, CUDA VMM (`VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED=0`), multi-GPU P2P, and arbitrary custom MDL expression graphs outside OmniPBR/OmniGlass/OmniSurface/UE4 presets remain explicitly unsupported and are never spoofed.
