# Running Official NVIDIA Isaac Lab (v3.0.0+) on AMD Radeon Linux

Unmodified official **NVIDIA Isaac Lab `v3.0.0`** runs end-to-end on AMD Radeon GPUs (verified live on **AMD Radeon RX 7800 XT**) with **zero-copy GPU tensor sharing** between native **PyTorch ROCm** and **Warp / Newton** (via patched ZLUDA).

## Why This Architecture Works Cleanly

| Layer | Execution Backend on AMD Radeon | Why |
|---|---|---|
| **RL Policy / PPO (`rsl_rl`, `skrl`, `torch`)** | **Native PyTorch ROCm** (`torch==2.11.0+rocm7.1`) | Runs directly on `libamdhip64.so` + ROCm MIOpen/hipBLASLt at native speed (avoiding NVIDIA cu128 PyTorch fatbin incompatibility). |
| **Physics Simulation (`newton==1.6.1` / `warp-lang==1.17.0`)** | **Patched ZLUDA** (`libcuda.so.1` → `libamdhip64.so`) | Compiles Warp PTX directly to native RDNA3 ISA on the same ROCm HIP runtime. |
| **PyTorch ↔ Warp Interop (`wp.from_torch` / `wp.to_torch`)** | **Zero-Copy Shared VRAM Pointer** | Both runtimes share the same HIP device pointer address space on `cuda:0` when `HIP_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` isolate the discrete Radeon GPU (auto-resolved via KFD topology in `scripts/common-env.sh`). |
| **CUDA Graph & Vision Fallback (`compat/isaaclab-radeon-site/sitecustomize.py`)** | **Hardware CUDA Graph Replay (`use_cuda_graph=true` default) + `NewtonWarpRendererCfg`** | Transparently disables `mujoco_warp` CUDA 12.4 `graph_conditional` while keeping full hardware CUDA Graph replay enabled (ZLUDA Patch `0012` fixes ROCm HIP's `AUTO_FREE_ON_LAUNCH` race), and routes `get_default_renderer_cfg()` away from NVIDIA RTX to `NewtonWarpRendererCfg`. |

## Quick Start

```bash
# 1. Shallow-clone official Isaac Lab v3.0.0 and create isolated _deps/isaaclab-venv
./scripts/run-isaaclab-radeon.sh --bootstrap

# 2. Verify PyTorch-ROCm <-> Warp-ZLUDA zero-copy interop + Cartpole PPO training
./scripts/run-isaaclab-radeon.sh --verify

# 3. Train any official Isaac Lab task directly on AMD Radeon
./scripts/run-isaaclab-radeon.sh train --task Isaac-Cartpole-Direct --num_envs 256 --max_iterations 30
./scripts/run-isaaclab-radeon.sh train --task Isaac-Ant-Direct --num_envs 256 --max_iterations 15
```

## Measured RX 7800 XT Live Verification (Isaac Lab `v3.0.0`, Unmodified)

| Task | Envs | Physics / Policy | Throughput | Convergence & Timing |
|---|---|---|---|---|
| **`Isaac-Cartpole-Direct` (CUDA Graph ON)** | 256 | Newton `1.6.1` (`newton_mjwarp`) + **Hardware CUDA Graph** (ZLUDA Patch `0012`) + `rsl_rl` PPO | **31,266 env-steps/s** raw sim (**`11.61×`** vs `2,693` eager, `0.0 MB` VRAM delta); **20,873 steps/s** full PPO | `--verify` (15 PPO iters, `CUDA graph took: 0.373 s`) in **13.16 s**; ep len `9.06 → 113.65` |
| **`Isaac-Reach-Franka` (CUDA Graph ON)** | 256 | Newton `1.6.1` (`newton_mjwarp`) + **Hardware CUDA Graph** + `rsl_rl` PPO (unmodified) | **6,529 steps/sec** (`0.875 s` collection, `CUDA graph took: 0.366 s`) | 15 PPO iters / 92,160 steps on RX 7800 XT — **PASS** (`0` GPU faults) |
| **`Isaac-Cartpole-Camera-Direct` (CUDA Graph ON)** | 16 | `NewtonWarpRenderer` (`96×96` tiled GPU cameras) + **Hardware CUDA Graph** | **1,561.4 env-steps/s** (`shape=[16, 6, 96, 96]`, `finite=true`, `motion_delta=0.00638`) | Full Vision-RL CUDA Graph replay + default-renderer fallback verified — **PASS** |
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
