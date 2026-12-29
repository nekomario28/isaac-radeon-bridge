# Running Official NVIDIA Isaac Lab (v3.0.0 / v3.1.0+) on AMD Radeon Linux

Unmodified official **NVIDIA Isaac Lab `v3.1.0`** (and `v3.0.0`) runs end-to-end **kitlessly** on AMD Radeon GPUs (verified live on **AMD Radeon RX 7800 XT**) with **zero-copy GPU tensor sharing** between native **PyTorch ROCm** and **Warp / Newton** (via patched ZLUDA).

## Why This Architecture Works Cleanly

| Layer | Execution Backend on AMD Radeon | Why |
|---|---|---|
| **RL Policy / PPO (`rsl_rl`, `skrl`, `torch`)** | **Native PyTorch ROCm** (`torch==2.11.0+rocm7.1` on ROCm 7.x; `torch==2.16.0+rocm10.2` on ROCm 10.2; `torch==2.9.1+rocm6.4` on ROCm 6.4) | Runs directly on `libamdhip64.so` + ROCm MIOpen/hipBLASLt at native speed (avoiding NVIDIA cu128 PyTorch fatbin incompatibility; pinned via pip constraints so downstream packages cannot overwrite ROCm torch). |
| **Physics Simulation (`v3.1.0`: `newton==1.9.0` / `warp-lang==1.20.1` / `mujoco-warp==4.1.0`; `v3.0.0`: `newton==1.6.1` / `warp-lang==1.17.0`)** | **Patched ZLUDA** (`libcuda.so.1` → `libamdhip64.so`) + CUDA 13.4 direct-PTX / shim guards | Compiles Warp PTX directly to native RDNA3 ISA on the same ROCm HIP runtime. For Warp `1.20.1` (CUDA 13.4 toolkit on ZLUDA Driver 13.0), `sitecustomize.py` loads `.ptx` directly via `cuModuleLoadData` (`ISAAC_RADEON_WARP_PTX_DIRECT=1`) and `libisaac-radv-uuid-shim.so` handles CUDA 13.4's empty-header export table GUID plus ZLUDA's `hipFuncGetAttribute` sticky-error leak guard. |
| **PyTorch ↔ Warp Interop (`wp.from_torch` / `wp.to_torch`)** | **Zero-Copy Shared VRAM Pointer** | Both runtimes share the same HIP device pointer address space on `cuda:0` when `HIP_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` isolate the discrete Radeon GPU (auto-resolved via KFD topology in `scripts/common-env.sh`). |
| **CUDA Graph & Vision Renderers (`compat/isaaclab-radeon-site/sitecustomize.py`, `compat/isaaclab_radeon_renderer.py`)** | **Hardware CUDA Graph Replay (`use_cuda_graph=true` default) + `NewtonWarpRendererCfg` (default) / kitless Vulkan `RadeonPathTracerRendererCfg` (v8.1)** | Transparently disables `mujoco_warp` CUDA 12.4 `graph_conditional` while keeping full hardware CUDA Graph replay enabled (ZLUDA Patch `0012` fixes ROCm HIP's `AUTO_FREE_ON_LAUNCH` race), routes `get_default_renderer_cfg()` and `v3.1.0`'s `newton_optix` preset away from NVIDIA RTX/OptiX to `NewtonWarpRendererCfg` (fast Warp BVH), and supports opt-in **`ISAAC_RADEON_RENDERER=pathtracer`** for native kitless Vulkan `VK_KHR_ray_query` + `VK_KHR_cooperative_matrix` path-traced RGB-D/Normal/Albedo/Instance-ID tensors (with v8.1 `denoiser_mode`, `upscaler`, `wavefront`, `radiance_cache` cfg overrides) and zero-copy Vulkan → HIP → PyTorch handoff. |

## Quick Start

```bash
# 1. Shallow-clone official Isaac Lab v3.1.0 (or ISAACLAB_TAG=v3.0.0) and create isolated _deps/isaaclab-venv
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

## Measured RX 7800 XT Live Verification (Isaac Lab `v3.1.0` & `v3.0.0`, Unmodified)

### Isaac Lab `v3.1.0` Kitless Matrix (`warp-lang==1.20.1` / CUDA 13.4, `newton==1.9.0`, `mujoco-warp==4.1.0`, `rsl-rl-lib-extras==6.0.0.2`)

| Verification Suite | Config | Measured Result (RX 7800 XT) |
|---|---|---|
| **`--verify` (`Isaac-Cartpole-Direct` PPO + CUDA Graph)** | `256` envs, `15` PPO iters, `use_cuda_graph=true` + PyTorch↔Warp zero-copy check | **`5,363–5,647 steps/s`**, `Graph capture: 0.0255 s`, `31.21 s` wall, `zero_copy_pass=true` — **PASS** |
| **`--verify-vision` (`NewtonWarpRenderer` + CUDA Graph)** | Kitless `Isaac-Cartpole-Camera-Direct` + `newton_optix` redirect | **`ISAACLAB_RADEON_VISION_VERIFY=PASS`** |
| **`--verify-pathtracer` (Kitless `RadeonPathTracerRenderer` v8.1)** | 4-env `160×160` batched + `384×384` 8-SPP 5-AOV showcase (`cuda:0` zero-copy) | **10/10 PASS**: **`1.323 ms`** batched 4-env GPU, **`4.577 ms`** 384×384 5-AOV, `blas_builds: 1→1` |
| **`probe-pathtracer-v73-and-kitless-v2.py`** | 1080p upscaling, BLAS compaction, cloth refit, 8 Replicator SDG annotators, 2-cam RL | **PASS**: **`62.4 FPS`** @ `0.67×→1080p`, **`33.61%`** BVH saved, **`0.879 ms`** refit, loss `0.181→0.0466` |
| **`probe-pathtracer-v73-adversarial.py`** | 100× FD churn, 120-frame soak, 11 scale transitions, 7 AOVs | **PASS**: `0` FD delta, **`0.0 MB` VRAM delta** (`6.64 s`) |
| **v8.1 `RadeonPathTracerRendererCfg` Knobs Live Check** | `denoiser_mode="neural-wmma"`, `upscaler="taau"`, `wavefront="1"`, `radiance_cache="on"` | **`V81_CFG_KNOBS_PASS=1`** (`1.337 ms` 2-env `160×160` batched, clean env restore) |

### Full Hardware CUDA Graph ON Matrix (`v3.0.0`, `use_cuda_graph=true` default, ZLUDA Patch `0012`, `0` GPU faults)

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

## ROCm 10.x PyTorch (`torch 2.16.0+rocm10.2`)

On a host with ROCm 10.x, `scripts/rocm-version.sh` selects the matching wheel index (validated: ROCm 10.2 on
`gfx1151` / Radeon 8060S; `ISAACLAB_RADEON_VERIFY=PASS`, regression suite 17/17 with the notes in the hardware matrix).
Four differences from the rocm7.x wheels are handled by the bridge:

1. **No TorchScript.** `torch.jit.script` / `trace` are gone, and Isaac Lab `v3.0.0` decorates about 50 math helpers
   with `@torch.jit.script`. `compat/python/isaac_radeon_torch_compat.py` restores the decorators as identity
   functions (the helpers run as plain Python, as they do under `PYTORCH_JIT=0`). Saving a scripted module is not
   available on these wheels: export policies with ONNX or `torch.export`.
2. **`typing_extensions`.** The wheel needs a newer one than Isaac Sim's prebundle; it is taken from the overlay.
3. **Lazy submodules under Kit.** Kit's extension importer answers for dotted names such as `torch._dynamo` (first
   imported by the first optimizer step) from Isaac Sim's bundled torch. The overlay finder now resolves submodules of
   overlay packages itself and stays first on `sys.meta_path` after `SimulationApp` starts.
4. **MIOpen find mode.** The default exhaustive find still fails on `gfx115x` (`miopenStatusUnknownError` on the first
   convolution). `scripts/radeon-compat-env.sh` exports `MIOPEN_FIND_MODE=FAST` on these APUs unless it is already set.

## Isaac Lab on Kit + GPU PhysX with cameras

A task that needs PhysX (for example SDF colliders) can run Isaac Lab `v3.0.0` on Kit instead of Newton, with its
cameras rendered by `RadeonPathTracerRendererCfg`:

- **Experience file.** Exclude `isaacsim.pip.newton` and `omni.warp.core` (as Isaac Lab's own kit files do) and put
  pip `warp-lang>=1.17`, `newton==1.6.1`, `newton-usd-schemas` and `mujoco-warp` on `PYTHONPATH`. Kit's bundled Warp
  1.13 cannot import Isaac Lab 3.0 (`@wp.struct` fails), and a mix of the two Warp copies fails at import.
- **`/physics/fabricUseGPUInterop=false`.** With it on, `omni.cubric` CUDA kernels fail under ZLUDA and Kit crashes
  once a camera exists. With it off, Fabric world poses of prims under moving bodies are stale, so
  `compat/python/isaac_radeon_lab_frames.py` corrects `FabricFrameView` world poses from the body transforms the scene
  data provider publishes (`ISAAC_RADEON_LAB_BODY_FRAME_POSES=0` turns that off). Set
  `CameraCfg.update_latest_camera_pose=True` on cameras mounted on moving links.
- **Render model.** Under PhysX the renderer builds a Newton model of the stage only to draw it. For that model it
  skips a second fixed joint between the same two bodies (Newton's importer cannot merge it; PhysX is unaffected),
  keeps rest poses for bodies PhysX does not publish (kinematic or disabled bodies), keeps authored meshes, and draws
  the gprims USD marks visible (so a prim that is both collider and visual is drawn; `ISAAC_RADEON_PT_USD_VISIBILITY=0`
  restores Newton's shape flags). `ISAAC_RADEON_PT_SCENE_DUMP=<file.json>` writes the list of shapes and whether each
  is drawn.
- **Lens distortion.** `spawn.distortion` (`OpenCvPinholeDistortionCfg` / `OpenCvFisheyeDistortionCfg`) is passed to
  the path tracer per camera. Measured on a Radeon 8060S with known-direction markers around a `k1 = -0.0656`
  equidistant fisheye (880x360): median 0.70 px, 95th percentile 2.7 px out to 70-90 degrees off axis.
- **Look taken from USD** (`ISAAC_RADEON_PT_USD_LOOK`, on by default when physics is not Newton; `0` restores the
  previous behaviour). The render model is built once, but events keep editing the stage, so the renderer reads the
  look from USD and follows it:
  - a shape's material is the one USD resolves for its prim (`ComputeBoundMaterial`, so a
    `strongerThanDescendants` binding on a parent wins); `UsdPreviewSurface`, OmniPBR (`diffuse_tint` times the
    constant) and OmniSurface inputs are read, and a library MDL referenced by URL without authored inputs (`Paper`,
    `Rubber_Smooth`, `Plastic_Thick_Translucent`, ...) gets an approximate default from a small table instead of
    mid-grey. Model colours, which Isaac Lab stores sRGB-encoded, are linearised;
  - material inputs and light inputs (intensity, exposure, colour, colour temperature, visibility) are checked each
    frame and pushed in place when they change;
  - static prims take pose and size from USD, so an event that moves, turns or rescales one (`xformOp:scale` on a
    unit cube) is drawn as the stage has it. A change of pose or size of a static prim, of a material binding, of
    visibility, or of the dome texture uploads the scene again (about 7 s for one environment with a 1k EXR sky);
  - light intensity times `2^exposure` is mapped proportionally, with one factor for lamps and the dome. The default
    mapping has floors, ceilings and a change of scale below 200, which turns exposure randomisation into jumps;
  - a dome with `visible_in_primary_ray=False` lights the scene and pixels whose primary ray leaves the scene are
    black, as in RTX. This is a mask applied after the render: silhouette pixels can keep a trace of the sky;
  - `.exr` dome textures load through OpenCV (`OPENCV_IO_ENABLE_OPENEXR=1` is set before the first decode).

  What stays different from RTX: tone mapping (ACES filmic here), absolute brightness (matched by eye and by mean
  level against RTX frames of the same scene, not photometric), image-driven transmission (such a surface is opaque),
  dome rotation after the upload, and depth of field.
- **Speed.** Measured on a Radeon 8060S with a manipulation scene of 8 envs, a 640x360 and an 880x360 camera per env
  (216 mesh instances), 2 samples per pixel, 4 bounces, denoiser on, while other jobs loaded the CPU:
  - mesh vertices are sent to the engine only when they change (before: every mesh, once per camera per step):
    0.69 -> 1.22 steps/s. `ISAAC_RADEON_PT_ALWAYS_UPLOAD_MESHES=1` restores the old behaviour;
  - `ISAAC_RADEON_PT_VIEWPORT_UPDATES=0` stops the Kit viewport's own frame per app update, which nothing looks at in
    a headless camera run: 1-5 %. It is not the default, because `render_mode="rgb_array"` reads the viewport;
  - cameras with equal renderer configs share one renderer and one engine, and an engine holds render targets for
    one tile size. Two camera sizes on one engine (here 640x360 and 880x360) make it free and reallocate every
    render target, and the Python side import the output buffers again, on every camera call; the renderer says so
    once. `RadeonPathTracerRendererCfg(engine_group="...")` gives a camera size its own renderer, engine and scene
    upload: 1.80 -> 1.94 steps/s, with frames that differ only in their noise pattern (the engine seeds it from its
    frame count);
  - a shared engine also loses its frame history at every call. To keep that behaviour with separate engines (each
    frame a function of the scene state alone, nothing carried over a reset) set `temporal_history=False`. With the
    history kept, the pinhole camera's frames had a quarter less noise and were 3 % brighter in the mean; the
    fisheye camera's frames did not change;
  - what remains is the path tracing itself: the GPU was 90 % busy during these runs;
  - `samples_per_frame=1` is 1.3x faster and 1-4 % darker after the denoiser; `max_bounces=3` is 1.1x faster and
    6-7 % darker, `max_bounces=2` 1.2-1.3x faster and 15-26 % darker in an enclosed scene; `render_scale` does nothing
    for batched views (the engine applies it to a single view only); without the denoiser the frames are not usable
    at these sample counts.

## One-Command LeRobot Visuomotor Policy (ACT & Official SmolVLA 450M) Closed-Loop Demo

To run an end-to-end vision-to-action manipulation pipeline (collection → `.npz` or official LeRobot `v3.0` Parquet+MP4 dataset → pure ROCm PyTorch ACT or official `lerobot/smolvla_base` fine-tuning → held-out closed-loop evaluation → optional Hugging Face bundle export) on AMD Radeon Linux with zero NVIDIA GPU and zero Kit:

```bash
# Fast builtin ROCm ACT (749K params, no extra deps beyond --bootstrap):
./scripts/run-isaaclab-radeon.sh demo-vla all --save-video /tmp/isaaclab-lerobot-vla.mp4

# Official LeRobot v3.0 (Parquet + SVT-AV1 MP4) + Eye-in-Hand Wrist Cam + SmolVLA 450M fine-tuning:
./scripts/run-isaaclab-radeon.sh --bootstrap-lerobot
./scripts/run-isaaclab-radeon.sh demo-vla all --policy smolvla --wrist-cam --save-video /tmp/isaaclab-smolvla.mp4

# Or evaluate a pre-trained RX 7800 XT checkpoint directly from Hugging Face:
#   ACT:     https://huggingface.co/nekomario28/isaac-radeon-franka-act-demo
#   SmolVLA: https://huggingface.co/nekomario28/isaac-radeon-franka-smolvla-demo
./scripts/run-isaaclab-radeon.sh demo-vla eval --ckpt /path/to/ckpt --eval-batches 2
```

- **ROCm-safe optional installer (`--bootstrap-lerobot`):** pins the exact installed `torch==<ver>+rocm*` wheel via constraints before installing `lerobot[smolvla,dataset]` and `pyarrow`, keeping `--bootstrap` light and never overwriting ROCm PyTorch.
- **Zero-extra-VRAM Eye-in-Hand Wrist Camera (`--wrist-cam`):** renders `observation.images.wrist` (`128×128`) rigidly attached to `panda_hand` by reusing the existing `RadeonPathTracerRenderer` batched Vulkan atlas (`rpt_render_batch`), with zero extra `TiledCameraCfg` or render-target allocation.
- **Zero privileged object pose:** both policies receive **only** live Vulkan Path Tracer `128×128` RGB stream(s) (`RadeonPathTracerRendererCfg` with `neural-wmma` + `taau` + `radiance_cache="on"`), 9-DoF Franka joint positions, and (for SmolVLA) the natural-language task prompt.
- **Measured RX 7800 XT receipts (Isaac Lab `v3.1.0`, Newton CUDA Graphs ON, `torch 2.11.0+rocm7.1`):**
  - **Official LeRobot SmolVLA 450M + Wrist Cam (`2026-12-29`, `demo-vla all --policy smolvla --wrist-cam`):**
    - `collect`: `128/128` (`100.0%`) lifts (`10,240` frames, `59.72 s`), exported via official `LeRobotDataset` `v3.0` (Parquet + SVT-AV1 MP4, `observation.images.top` + `observation.images.wrist`).
    - `train`: fine-tuned official `lerobot/smolvla_base` (`450,046,176` total / `99,880,992` trainable expert params) for `2,000` steps (`bs=16`, `lr=2e-4`, `chunk_size=20`, `bfloat16` AMP + ROCm AOTriton Flash Attention): `loss 2.0749 → 0.0183` in `1,119.48 s` (`559.7 ms/step`, **`4.33 GB` peak VRAM**).
    - `eval`: **`16/16` (`100.0%`)** held-out closed-loop vision+language lift success (`8/8` + `8/8`, `mean_lift_delta = +15.22 cm`, `19.31 ms` / 8-env step = `2.41 ms/env`), visually verified in `docs/assets/isaaclab-smolvla-closed-loop-rx7800xt.png` and published (with `model.safetensors`, processors, tokenizer, and 720p30 `replay.mp4`) at [`nekomario28/isaac-radeon-franka-smolvla-demo`](https://huggingface.co/nekomario28/isaac-radeon-franka-smolvla-demo).
  - **Builtin ROCm ACT (`2026-12-28`, `demo-vla all`, `749,465` params, ACT Temporal Ensembling):**
    - `collect`: `128/128` (`100.0%`) lifts (`10,240` frames, `mean_final_z = 0.592 m`).
    - `train`: `160` epochs (`bfloat16` AMP), `loss 1.1795 → 0.0181` in `280.84 s`.
    - `eval`: **`16/16` (`100.0%`)** held-out closed-loop RGB-only lift success (`8/8` + `8/8`, `mean_lift_delta = +16.53 cm`, `2.80 ms` / 8-env batch = `0.35 ms/env`), published at [`nekomario28/isaac-radeon-franka-act-demo`](https://huggingface.co/nekomario28/isaac-radeon-franka-act-demo).
