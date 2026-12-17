# Running Official NVIDIA Isaac Lab (v3.0.0+) on AMD Radeon Linux

Unmodified official **NVIDIA Isaac Lab `v3.0.0`** runs end-to-end on AMD Radeon GPUs (verified live on **AMD Radeon RX 7800 XT**) with **zero-copy GPU tensor sharing** between native **PyTorch ROCm** and **Warp / Newton** (via patched ZLUDA).

## Why This Architecture Works Cleanly

| Layer | Execution Backend on AMD Radeon | Why |
|---|---|---|
| **RL Policy / PPO (`rsl_rl`, `skrl`, `torch`)** | **Native PyTorch ROCm** (`torch==2.11.0+rocm7.1`) | Runs directly on `libamdhip64.so` + ROCm MIOpen/hipBLASLt at native speed (avoiding NVIDIA cu128 PyTorch fatbin incompatibility). |
| **Physics Simulation (`newton==1.6.1` / `warp-lang==1.17.0`)** | **Patched ZLUDA** (`libcuda.so.1` → `libamdhip64.so`) | Compiles Warp PTX directly to native RDNA3 ISA on the same ROCm HIP runtime. |
| **PyTorch ↔ Warp Interop (`wp.from_torch` / `wp.to_torch`)** | **Zero-Copy Shared VRAM Pointer** | Both runtimes share the same HIP device pointer address space on `cuda:0` when `HIP_VISIBLE_DEVICES=0` and `CUDA_VISIBLE_DEVICES=0` isolate the discrete Radeon GPU. |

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

1. **Discrete GPU Pinning**: On systems with an AMD Ryzen iGPU + discrete Radeon dGPU, set `HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0` (handled automatically by `run-isaaclab-radeon.sh`) so both PyTorch ROCm and Warp ZLUDA agree on device ordinal `cuda:0`.
2. **Conditional CUDA Graphs (`env.sim.physics.use_cuda_graph=false`)**: While standalone Newton `SolverFeatherstone` CUDA Graph capture runs at `1.78M env-steps/s` (`scripts/probe-zluda-cuda-graph-newton-rl.py`), Isaac Lab's `newton_mjwarp` (`mujoco_warp`) solver invokes `wp.capture_while()`, which requires CUDA 12.4 Conditional Graph Nodes (`wp_cuda_graph_insert_while` / `CU_GRAPH_NODE_TYPE_CONDITIONAL`, not yet supported by ROCm HIP). Passing `env.sim.physics.use_cuda_graph=false` (defaulted automatically by `run-isaaclab-radeon.sh train`) runs eagerly at up to `228,370 steps/sec` with full PPO convergence.
3. **Clean Isolation**: `_deps/IsaacLab` and `_deps/isaaclab-venv` live entirely under gitignored `_deps/` and never modify `$ISAAC_ROOT`.
