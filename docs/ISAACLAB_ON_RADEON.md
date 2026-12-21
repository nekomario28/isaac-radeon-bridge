# Running Official NVIDIA Isaac Lab (v3.0.0+) on AMD Radeon Linux

Unmodified official **NVIDIA Isaac Lab `v3.0.0`** runs end-to-end on AMD Radeon GPUs (verified live on **AMD Radeon RX 7800 XT**) with **zero-copy GPU tensor sharing** between native **PyTorch ROCm** and **Warp / Newton** (via patched ZLUDA).

## Why This Architecture Works Cleanly

| Layer | Execution Backend on AMD Radeon | Why |
|---|---|---|
| **RL Policy / PPO (`rsl_rl`, `skrl`, `torch`)** | **Native PyTorch ROCm** (`torch==2.11.0+rocm7.1` on ROCm 7.x; `torch==2.9.1+rocm6.4` on ROCm 6.4) | Runs directly on `libamdhip64.so` + ROCm MIOpen/hipBLASLt at native speed (avoiding NVIDIA cu128 PyTorch fatbin incompatibility; pinned via pip constraints so downstream packages cannot overwrite ROCm torch). |
| **Physics Simulation (`newton==1.6.1` / `warp-lang==1.17.0`)** | **Patched ZLUDA** (`libcuda.so.1` → `libamdhip64.so`) | Compiles Warp PTX directly to native RDNA3 ISA on the same ROCm HIP runtime. |
| **PyTorch ↔ Warp Interop (`wp.from_torch` / `wp.to_torch`)** | **Zero-Copy Shared VRAM Pointer** | Both runtimes share the same HIP device pointer address space on `cuda:0` when `HIP_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` isolate the discrete Radeon GPU (auto-resolved via KFD topology in `scripts/common-env.sh`). |
| **CUDA Graph & Vision Renderers (`compat/isaaclab-radeon-site/sitecustomize.py`, `compat/isaaclab_radeon_renderer.py`)** | **Hardware CUDA Graph Replay (`use_cuda_graph=true` default) + `NewtonWarpRendererCfg` (default) / kitless Vulkan `RadeonPathTracerRendererCfg`** | Transparently disables `mujoco_warp` CUDA 12.4 `graph_conditional` while keeping full hardware CUDA Graph replay enabled (ZLUDA Patch `0012` fixes ROCm HIP's `AUTO_FREE_ON_LAUNCH` race), routes `get_default_renderer_cfg()` away from NVIDIA RTX to `NewtonWarpRendererCfg` (fast Warp BVH), and supports opt-in **`ISAAC_RADEON_RENDERER=pathtracer`** for native kitless Vulkan `VK_KHR_ray_query` path-traced RGB-D/Normal/Albedo/Instance-ID tensors with zero-copy Vulkan → HIP → PyTorch handoff. |

## Quick Start

```bash
# 1. Shallow-clone official Isaac Lab v3.0.0 and create isolated _deps/isaaclab-venv (includes pytetwild for volume deformables)
./scripts/run-isaaclab-radeon.sh --bootstrap

# 2. Verify PyTorch-ROCm <-> Warp-ZLUDA zero-copy interop + Cartpole PPO training (CUDA Graph ON)
./scripts/run-isaaclab-radeon.sh --verify

# 3. Verify kitless Vision RL (NewtonWarpRenderer) & native Vulkan RadeonPathTracerRenderer
./scripts/run-isaaclab-radeon.sh --verify-vision
./scripts/run-isaaclab-radeon.sh --verify-pathtracer

# 4. Train any official Isaac Lab task directly on AMD Radeon (with Hardware CUDA Graph ON by default)
./scripts/run-isaaclab-radeon.sh train --task Isaac-Cartpole-Direct --num_envs 4096 --max_iterations 15
./scripts/run-isaaclab-radeon.sh train --task Isaac-Velocity-Rough-UnitreeGo2 --num_envs 256 --max_iterations 10
ISAAC_RADEON_RENDERER=pathtracer ./scripts/run-isaaclab-radeon.sh train --task Isaac-Cartpole-Camera-Direct --num_envs 4 --max_iterations 5
```

## Measured RX 7800 XT Live Verification (Isaac Lab `v3.0.0`, Unmodified)

### Full Hardware CUDA Graph ON Matrix (`use_cuda_graph=true` default, ZLUDA Patch `0012`, `0` GPU faults)

| Task | Envs | Physics / Renderer | Throughput | Graph Capture & Timing |
|---|---|---|---|---|
| **`Isaac-Cartpole-Direct`** | **8,192** | Newton `1.6.1` (`newton_mjwarp`) + CUDA Graph + `rsl_rl` PPO | **`302,811 steps/sec`** | `CUDA graph took: 0.334 s`, 15 PPO iters in **17 s** — **PASS** |
| **`Isaac-Cartpole-Direct`** | **4,096** | Newton `1.6.1` (`newton_mjwarp`) + CUDA Graph + `rsl_rl` PPO | **`221,560 steps/sec`** | `CUDA graph took: 0.330 s`, 15 PPO iters in **16 s** — **PASS** |
| **`Isaac-Cartpole-Direct`** | 256 | Newton `1.6.1` (`newton_mjwarp`) + CUDA Graph + `rsl_rl` PPO | **31,266 env-steps/s** raw (**`11.61×`** vs eager); **20,873 steps/s** PPO | `--verify` (`0.373 s` capture) in **13.16 s**; ep len `9.06 → 113.65` — **PASS** |
| **`Isaac-Reorient-Cube-Shadow-Direct`** | **256** | 24-DoF Shadow Dexterous Hand + CUDA Graph + `rsl_rl` PPO | **`8,696 steps/sec`** | `CUDA graph took: 0.379 s`, 5 PPO iters in **57 s** — **PASS** |
| **`Isaac-Reach-Franka`** | **256** | Franka Panda 7-DoF reach + CUDA Graph + `rsl_rl` PPO | **`6,529 steps/sec`** | `CUDA graph took: 0.366 s`, 15 PPO iters — **PASS** |
| **`Isaac-Velocity-Rough-UnitreeGo2`** | **256** | Rough Terrain + `RayCaster` + CUDA Graph + `rsl_rl` PPO | **`6,132 steps/sec`** | `CUDA graph took: 0.580 s`, 5 PPO iters in **44 s** — **PASS** |
| **`Isaac-Velocity-Rough-AnymalD`** | **256** | Rough Terrain + `RayCaster` + CUDA Graph + `rsl_rl` PPO | **`5,401 steps/sec`** | `CUDA graph took: 0.402 s`, 5 PPO iters in **46 s** — **PASS** |
| **`Isaac-Velocity-Flat-G1`** | **256** | Unitree G1 Humanoid + CUDA Graph + `rsl_rl` PPO | **`4,485 steps/sec`** | `CUDA graph took: 0.416 s`, 5 PPO iters in **35 s** — **PASS** |
| **`Isaac-Cartpole-Camera-Direct`** | 16 | `NewtonWarpRenderer` (`96×96` tiled GPU cameras) + CUDA Graph | **`1,561.4 env-steps/s`** | `--verify-vision` (`shape=[16, 6, 96, 96]`, finite) — **PASS** |
| **`Isaac-Cartpole-Camera-Direct` (Vulkan Path Tracer)** | 4 | **Kitless `RadeonPathTracerRenderer`** (`160×160` 2 SPP + SVGF, `0` BLAS rebuilds, zero-copy Vulkan→HIP) | **`62.6 env-steps/s`** (`0.257 ms` GPU; `2.355 ms` @ `384×384` 8 SPP 5-AOV) | `--verify-pathtracer` (10/10 PASS, `docs/assets/isaaclab-radeon-pathtracer-renderer-rx7800xt.png`) |
| **`Isaac-Lift-Soft-Franka`** | 16 | Coupled MJWarp+VBD Soft Volume (`pytetwild`) + CUDA Graph | **`276 steps/sec`** | `CUDA graph took: 0.509 s`, 3 PPO iters in **25 s** — **PASS** |
| **`Isaac-Lift-Cable-Franka`** | 16 | Coupled MJWarp+VBD Deformable Cable + CUDA Graph | **`181 steps/sec`** | `CUDA graph took: 0.571 s`, 3 PPO iters in **28 s** — **PASS** |
| **`Isaac-Lift-Cloth-Franka`** | 16 | Coupled MJWarp+VBD Deformable Cloth + CUDA Graph | **`138 steps/sec`** | `CUDA graph took: 0.514 s`, 3 PPO iters in **66 s** — **PASS** |

### Additional Verified RL Frameworks & Tasks

| Task | Envs | Physics / Policy | Throughput | Convergence & Timing |
|---|---|---|---|---|
| **`Isaac-Cartpole-Direct`** | **4,096** | Newton `1.6.1` (`newton_mjwarp`) + HIP mempool + `rsl_rl 5.5.1` PPO (`torch 2.11.0+rocm7.1`) | **228,370 steps/sec** (`0.143 s` collection) | 20 iters / 1.31M steps in **9.34 s**; mean reward converged to **`+1.04`**, episode len **`131.2`** |
| **`Isaac-Cartpole-Direct`** | 256 | Newton `1.6.1` (`newton_mjwarp`) + `rsl_rl 5.5.1` PPO (`torch 2.11.0+rocm7.1`) | **20,628 steps/sec** (`0.20 s/iter`) | 30 iters / 122,880 steps in **7.36 s**; mean reward converged to **`+1.83`**, episode len **`122.5`** |
| **`Isaac-Ant-Direct`** | 256 | Newton `1.6.1` (`newton_mjwarp`) + `rsl_rl 5.5.1` PPO (`torch 2.11.0+rocm7.1`) | **17,579 steps/sec** | 15 iters in **11.77 s**; mean episode len climbed monotonically `138.5 → 307.5` |
| **`Isaac-Velocity-Rough-UnitreeGo2`** | 64 | Newton `1.6.1` + rough terrain curriculum + height scanner + `rsl_rl` PPO | **1,663 steps/sec** (`0.92 s/iter`) | 3 iters / 4,608 steps in **18.96 s** — **PASS** |
| **`Isaac-Velocity-Rough-AnymalD`** | 64 | Newton `1.6.1` + rough terrain + `RayCaster` height scanner + `rsl_rl` PPO | **1,566 steps/sec** (`0.98 s/iter`) | 3 iters in **10.49 s** — **PASS** |
| **`Isaac-Velocity-Flat-G1`** | 64 | Newton `1.6.1` Unitree G1 humanoid + `rsl_rl` PPO | **1,381 steps/sec** (`1.11 s/iter`) | 3 iters / 4,608 steps in **18.24 s** — **PASS** |
| **`Isaac-Lift-Franka`** | 64 | Newton `1.6.1` Franka Panda 7-DoF cube lift + `rsl_rl` PPO | **1,653 steps/sec** | 3 iters in **38.6 s** — **PASS** |
| **`Isaac-Reach-UR10`** | 64 | Newton `1.6.1` Universal Robots UR10 6-DoF reach + `rsl_rl` PPO | **1,442 steps/sec** (`1.06 s/iter`) | 3 iters / 4,608 steps in **20.58 s** — **PASS** |
| **`Isaac-Reorient-Cube-Shadow-Direct`** | 64 | Newton `1.6.1` 24-DoF Shadow Dexterous Hand + `rsl_rl` PPO | **1,420 steps/sec** (`0.72 s/iter`) | 3 iters / 3,072 steps in **45.93 s** — **PASS** |
| **`Isaac-Open-Drawer-Franka`** | 64 | Newton `1.6.1` Franka articulated cabinet drawer + `rsl_rl` PPO | **961 steps/sec** | 3 iters / 18,432 steps in **38.48 s** — **PASS** |
| **`Isaac-Cartpole-Camera-Direct`** | 32 | `NewtonWarpRenderer` (`96×96` tiled GPU cameras) + CNN PPO | **859 steps/s** (RGB) / **879** (Depth) / **794** (Albedo) | 5 iters in **17.86 s**; **`success_rate: 1.0000`** — **PASS** |
| **`Isaac-Cartpole-Direct` (`rl_games`)** | 512 | Newton `1.6.1` + `rl_games` PPO (`torch 2.11.0+rocm7.1`) | **61,746 step FPS** (**50,907 total FPS**) | 3 epochs / 32,768 frames in **5.7 s** — **PASS** |
| **`Isaac-Cartpole-Direct` (`skrl`)** | 64 | Newton `1.6.1` + `skrl 2.1.2` PPO | **3,065 steps/sec** (`47.90 it/s`) | 160 updates in **5.88 s**, checkpoint saved — **PASS** |
| **`Isaac-Cartpole-Direct` (`sb3`)** | 64 | Newton `1.6.1` + `stable-baselines3 2.9.2` PPO | **3,135 it/sec** | 2,048 timesteps in **3.56 s** — **PASS** |
| **PyTorch ↔ Warp Interop** | — | `wp.from_torch()` in-place GPU kernel on `cuda:0` + HIP mempool in CUDA Graph | Zero-copy shared VRAM pointer | **PASS** (`TORCH_ROCM_WARP_ZLUDA_INTEROP=PASS`, `in_graph_alloc_50x_ok=true`) |

> **High-VRAM Tuning Tip (16 GB RX 7800 XT / 24 GB RX 7900 XTX / 32 GB Radeon AI PRO R9700):** Scaling `--num_envs` from `256` to `4096` increases throughput **11.1×** on RX 7800 XT (`20.6k → 228.4k steps/s`) by saturating all 60 CUs and amortizing eager dispatch overhead. On 32 GB cards such as **AMD Radeon AI PRO R9700 (`gfx1201`)**, `--num_envs 8192`–`16384` can be used for even higher sample throughput.

## Notes & Known Requirements

1. **Discrete GPU Pinning**: On systems with an AMD Ryzen iGPU + discrete Radeon dGPU, `scripts/common-env.sh` (`isaac_radeon_detect_hip_dgpu_index`) automatically resolves the discrete Radeon HIP ordinal via KFD topology so both PyTorch ROCm and Warp ZLUDA agree on `cuda:0`.
2. **Hardware CUDA Graphs Enabled by Default (`use_cuda_graph=true`)**: `compat/isaaclab-radeon-site/sitecustomize.py` automatically sets `m.opt.graph_conditional = False` in `mujoco_warp._src.io.put_model` (avoiding CUDA 12.4 `CU_GRAPH_NODE_TYPE_CONDITIONAL` `WHILE` nodes not yet supported by ROCm HIP), while ZLUDA Patch `0012` fixes ROCm HIP's `hipGraphInstantiateFlagAutoFreeOnLaunch` async replay race on paired `MemAllocNode`/`MemFreeNode` graphs. This delivers up to **`11.61×` simulation speedup** (`2,693 → 31,266 env-steps/s` on 256-env `Isaac-Cartpole-Direct` with `0.0 MB` VRAM growth). Pass `env.sim.physics.use_cuda_graph=false` to opt out, or `ISAAC_RADEON_MJWARP_GRAPH_CONDITIONAL=1` / `ISAAC_RADEON_CAMERA_FALLBACK=0` to disable individual hooks.
3. **Clean Isolation**: `_deps/IsaacLab` and `_deps/isaaclab-venv` live entirely under gitignored `_deps/` and never modify `$ISAAC_ROOT`.
