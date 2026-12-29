# Changelog

All notable changes to `isaac-radeon-bridge` are documented in this file.

This project follows [Semantic Versioning 2.0.0](https://semver.org/):
- Single source of truth: [`VERSION`](VERSION).
- Released tags are immutable (per SemVer Rule 3, published versions are never rewritten or rolled back).
- During `0.x.y` pre-1.0 development:
  - `0.x.y` (patch) absorbs backward-compatible fixes, performance optimizations, shader/material parity, and additive probe/tool improvements (avoiding rapid minor-version inflation).
  - `0.x.0` (minor) is reserved strictly for breaking CLI/API/packaging changes or coarse-grained architectural milestones.
  - `1.0.0` will be tagged once all target workflows are stable across RDNA2/RDNA3/RDNA4.

## [Unreleased]

## [0.9.0] - 2026-12-29

Minor architectural milestone release delivering **clean-room Vulkan WMMA Ray Reconstruction (`wmma-rr` / `alu-rr`)**, **WMMA Neural Denoiser v2 + `3×3` SVGF / `8×8` lockstep WMMA / `RL_FAST=1`**, **1-command kitless LeRobot ACT & SmolVLA 450M closed-loop visuomotor pipelines (`16/16 = 100%`, `5.83×` faster frozen-VLM cache, VA-API H.264)**, **generic Hydra `textureCoordinate` UV discovery + UE4 `AlphaSelection`**, **Isaac Sim 7.0 modular stack readiness (`ovstage 0.4.0` + `ovphysx 0.8.1` `488/488` + CUDA Graph `vosen/ZLUDA#731`)**, **GLSL `#include` modularization**, and the **`dev.sh` internal developer toolkit**.

### Added
- **Clean-Room Vulkan Ray Reconstruction (`wmma-rr` / `alu-rr`, opt-in for `v0.9.0`)**:
  - 1× native primary-ray G-Buffer (`shaders/radeon-pathtracer-gbuf-primary.comp`, `0.24 ms` @ 1080p) + 0.5× path tracing with 4-cycle 2×2 Bayer quad subpixel offsets + 4-pass `3×3` Split-NRD pre-filter + 1-pass `8×8` FP16 `VK_KHR_cooperative_matrix` MLP (`shaders/radeon-pathtracer-wmma-rr.comp`, `2,128` FP16 params trained on `5.17M` RX 7800 XT pixels via `scripts/train-radeon-wmma-rr.py` → `plugins/hdRadeonPathTracer/rr_denoise_weights.hpp`) and bit-exact portable RDNA2 ALU mirror (`shaders/radeon-pathtracer-alu-rr.comp`, `0.05 / 255` RMSE).
  - Controlled via `ISAAC_RADEON_PT_DENOISER={rr,wmma-rr,alu-rr}` (kept opt-in for `v0.9.0` due to 0.5× glass softening). Verified live on RX 7800 XT: `warehouse_like` **`92.1 FPS`** (`10.86 ms`, `3.24×` vs native WMMA, `PSNR 31.65 dB`), `robotics_table` **`161.6 FPS`** (`PSNR 36.06 dB`), and official Omniverse `full_warehouse.usd` in Kit **`80.7 FPS`** @ `1047×580` / **`36.2 FPS`** @ `1920×1080` (`+41.9%` vs `realtime` SVGF at `81.61` vs `57.49 FPS` pre-UV-fix; `small_warehouse_digital_twin.usd` **`71.95 FPS`**; `full_warehouse+Newton` **`79.9 FPS`**).
- **1-Command Kitless LeRobot ACT & Official SmolVLA 450M Closed-Loop Visuomotor Demos (`compat/python/vla_demo/`, `scripts/demo-isaaclab-lerobot-vla.py`)**:
  - **LeRobot ACT (`demo-vla all`)**: 8-env kitless Isaac Lab `v3.1.0` Franka tabletop pick-and-lift (Newton MJWarp CUDA Graphs + zero-copy Vulkan Path Tracer `128×128` RGB), smooth cosine trajectory + temporal ensembling: **`16/16 = 100%`** closed-loop lift success (`+16.53 cm`, `2.8 ms` / 8-env batch, `749K` params), published at [`nekomario28/isaac-radeon-franka-act-demo`](https://huggingface.co/nekomario28/isaac-radeon-franka-act-demo).
  - **Official LeRobot `v3.0` Parquet/MP4 + Eye-in-Hand Wrist Cam + SmolVLA 450M (`--bootstrap-lerobot`, `demo-vla all --policy smolvla --wrist-cam`)**: **`16/16 = 100%`** closed-loop lift success (`+15.22 cm`, `19.31 ms` / 8-env batch, `450M` total / `99.9M` trainable params), published at [`nekomario28/isaac-radeon-franka-smolvla-demo`](https://huggingface.co/nekomario28/isaac-radeon-franka-smolvla-demo) (upstream fix submitted as `huggingface/lerobot#5922`).
  - **Frozen-VLM Vision Cache, Global AOTriton & VA-API H.264**: lossless SigLIP embedding cache + `no_grad` VL-prefix KV + default `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` speeds up SmolVLA training **`5.83×`** (`559.7 → 96.0 ms/step`) and cuts peak VRAM **`46.9%`** (`4.33 → 2.30 GB`, cache hit load `0.10 s`); AMD VCN4 `h264_vaapi` hardware encoding with `libx264` fallback (`ISAAC_RADEON_VIDEO_ENCODER`).
  - Modularized `scripts/demo-isaaclab-lerobot-vla.py` (`2,278 → 278` lines) into `compat/python/vla_demo/{dataset_io,act_policy,smolvla_trainer,env_eval,video_io,hf_export}.py`.
- **WMMA Neural Denoiser v2 (`16→32→32[res]→16`, `2,128` FP16 params, Temporal Stabilization)**:
  - Trained on `5.17M` real RX 7800 XT path-traced pixels across 5 scenes with neighborhood-clamped motion-reprojected temporal stabilization (`neuralHistBuf_[2]`), delivering `21.41×` noise drop vs 1 SPP, `-24.8%` `Lap 1:1`, `-17.3%` flicker vs À-Trous, and `167.5 FPS` (`warehouse_like`) / `209.6 FPS` (`robotics_table`) @ `960×540` TAAU (`0.0601 / 255` WMMA↔ALU RMSE), published at [`nekomario28/isaac-radeon-wmma-denoiser`](https://huggingface.co/nekomario28/isaac-radeon-wmma-denoiser).
- **Isaac Sim 7.0 Modular Stack Readiness & External-Event CUDA Graph Capture (`scripts/probe-isaac7-ovstage-ovphysx.py`, `compat/zluda-radv-uuid-shim.c`)**:
  - Verified `ovstage 0.4.0` + `ovphysx 0.8.1` DirectGPU on RX 7800 XT: **`61/61` modules / `488/488` GPU kernels**, 16-env Ant Warp RL loop (`max_obs_err = 0.0`), and live kitless Vulkan Path Tracer rendering (`83.4–86.6 FPS` @ `1280×720`).
  - Fixed unmodified official `ovphysx 0.8.1` `rl_step_capture.py` CUDA Graph capture crash (upstream `ROCm/rocm-systems#17133` / `#18491`) via spec-exact explicit HIP Graph `EventRecord`/`EventWait` nodes (`compat/zluda-upstream-patches/0011-...`, submitted as `vosen/ZLUDA#731`).
- **Internal Developer Toolkit & SSOT Receipts (`scripts/devtools/`, `scripts/dev.sh`, `benchmarks/receipts.json`)**:
  - Added `dev.sh shaders` (parallel `glslangValidator` + `spirv-val`), `xray` (GLSL↔C++ `PushConstants` & LDS parity), `shader-lab` (cached 256-SPP MC GT, moving-camera flicker, 4-panel A/B sheets), `upstream` (Isaac Lab / `ovstage` / `ovphysx` / ZLUDA drift watch), `exp` (local experiment ledger), `usd-audit` (USD/MDL UV & parameter audit; 0 UV misses across 1,852 warehouse USDs), `check`/`quiet`/`brief`, `sync-docs` (SSOT receipt drift guard), and Vulkan GPU timestamp profiler (`HD_RADEON_PROFILE=1`).
- **README & Release Media**:
  - Added live unedited RX 7800 XT demo preview GIF (`docs/assets/demo-preview-rx7800xt.gif`) and social preview banner (`docs/assets/social-preview-ogp.png`).

### Changed & Optimized
- **Path Tracer Speedups: `3×3` SVGF À-Trous, `8×8` Lockstep WMMA Tile & `ISAAC_RADEON_PT_RL_FAST=1`**:
  - Replaced `5×5` (`25`-tap) SVGF À-Trous with canonical `3×3` (`kKernel3`, hoisted center tap, `pow64Fast()`): `svgf_atrous` @ 1080p **`15.97 → 6.44 ms` (`2.48×` faster)** while raising 720p Quality Gate PSNR `31.55 → 32.49 dB`.
  - Upgraded `radeon-pathtracer-neural-wmma.comp` from `local_size_x = 32` to `64` (`8×8` lockstep tile, Wave32/Wave64-agnostic loop): `neural_wmma` @ 1080p **`8.24 → 5.44 ms` (`1.51×` faster)**, `WMMA↔ALU RMSE 0.0622 / 255`.
  - Added 3-pass `atrous-fast` (`4.06 ms` @ 1080p) and 1-knob `ISAAC_RADEON_PT_RL_FAST=1` (`RadeonPathTracerRendererCfg.rl_fast`): **`36.2 FPS`** @ 1080p, kitless 4-env Cartpole **`32.2 → 44.6 env-steps/s` (`+38.5%`)**.
- **GLSL `#include` Modularization & Dead-Code Cleanup (`shaders/include/pt_*.glsl`)**:
  - Extracted canonical shared headers `pt_{common,bsdf,material,lights,restir,camera}.glsl`, cutting `shaders/radeon-pathtracer.comp` from **`3,695 → 1,424` lines (`-61.5%`)** and `radeon-pathtracer-gbuf-primary.comp` from `422 → 246` lines with zero behavioral drift; pruned dead `oidn-cpu` branch in `pt_device_init.cpp`.
- **Isaac Lab `v3.2` Kitless Readiness (`compat/isaaclab_radeon_renderer.py`)**:
  - Cached static camera projection matrices, extended dynamic USD material sync (`ior`, `opacity`, `coat_weight`, `coat_roughness`), and migrated `write_joint_state_to_sim` to `write_joint_state_to_sim_index` with `v3.0` fallback.

### Fixed
- **Generic Hydra `textureCoordinate` UV Discovery, Interpolation & Scale-Safe Auto-UV (`plugins/hdRadeonPathTracer/{hydra_prims,hydra_mdl_materialx,pt_scene_bvh}.cpp`, `compat/python/isaac_radeon_rtx_sdg.py`)**:
  - Replaced hardcoded 6-name UV whitelists with `GetPrimvarDescriptors()` discovery (`st_0`/`st_1`, `uv_0`/`uv_1`, `UVMap`, `TEXCOORD_0/1`, and any `HdPrimvarRoleTokens->textureCoordinate` primvar), indexed primvar expansion, exact `HdInterpolation` preservation, and local-bbox-normalized fallback `computeAutoUv()` — eliminating `full_warehouse.usd` forklift grid artifacts and fixing 10 ambiguous `faceVarying` meshes in `small_warehouse_digital_twin.usd`.
- **UE4 MDL `AlphaSelection` Cutout Mapping (`plugins/hdRadeonPathTracer/hydra_mdl_materialx.cpp`)**:
  - Mapped generic UE4 MDL `AlphaSelection` grayscale masks to `opacityTexPath`, eliminating dark decal borders on `full_warehouse.usd` floor stripes.
- **`wmma-rr` Real-World Kit Material & Render-Scale Bugs (`shaders/radeon-pathtracer-gbuf-primary.comp`, `plugins/hdRadeonPathTracer/{hdRadeonPathTracer,pt_pipelines}.cpp`)**:
  - Fixed inverted `inst.flags & 8u` (`triMaterialIds`) check, missing `uv1`/`UDIM`/`boxProjectUv` bindings (17 → 19), tangent-flip parity, primary-ray area-light ceiling blowout, and `QUALITY=realtime` overwriting `wmma-rr`'s default `0.5×` trace scale with `0.67×`.

## [0.8.2] - 2026-12-25

Patch release adding **full kitless official NVIDIA Isaac Lab `v3.1.0` support** (`warp-lang==1.20.1` / CUDA 13.4, `newton==1.9.0`, `mujoco-warp==4.1.0`), **CUDA 13.4 + hybrid PyTorch-ROCm ZLUDA interop guards**, **v8.1 `RadeonPathTracerRendererCfg` knobs**, **official Isaac Sim 6.2.0 GA 17/17 RX 7800 XT verification**, and refreshed **2027 project roadmap & repository hygiene**.

### Added
- **Official Isaac Lab `v3.1.0` Kitless Compatibility (`warp-lang==1.20.1` / CUDA 13.4, `newton==1.9.0`, `mujoco-warp==4.1.0`)**:
  - Updated `RadeonPathTracerRenderer` (`compat/isaaclab_radeon_renderer.py`) for Isaac Lab `v3.1.0` + `v3.0.0` dual compatibility (`__init__(self, cfg, *, sim=None)`, `is_graphable = False`, `is_reset_graphable = False`) and exposed optional v8.1 engine knobs (`denoiser_mode`, `upscaler`, `wavefront`, `radiance_cache`) cleanly scoped around `rpt_create()`.
  - Extended `compat/isaaclab-radeon-site/sitecustomize.py` to redirect `v3.1.0`'s `MultiBackendRendererCfg.newton_optix` (NVIDIA OptiX 9.1 only) on AMD Radeon and to load Warp `1.20+` `.ptx` modules directly via `cuModuleLoadData` when `toolkit_version > driver_version` (`13.4 > 13.0`, opt-out `ISAAC_RADEON_WARP_PTX_DIRECT=0`), bypassing embedded `nvPTXCompiler` CUBIN lowering.
  - Extended `compat/python/isaac_radeon_lab_frames.py` to cover both `isaaclab_physx` (`v3.0.0`) and `isaaclab_isaacsim` (`v3.1.0`).
  - Updated `scripts/run-isaaclab-radeon.sh` to auto-select `v3.1.x` vs `v3.0.x` dependency pins, dynamically discover editable `source/isaaclab*` packages, handle git worktrees, and default `--bootstrap` to `ISAACLAB_TAG=v3.1.0`.
- **CUDA 13.4 Export Table & HIP Sticky-Error Interop Guards (`compat/zluda-radv-uuid-shim.c`, `tests/test_zluda_radv_uuid_shim.py`)**:
  - Added `cuGetExportTable` interposer delegating to ZLUDA first and returning a 0-slot header `{ sizeof(void*) }` strictly for CUDA 13.4 `libcudart_static` GUID `21318c60-9714-3248-8ca6-41ff7324c8f2` when ZLUDA returns an error (opt-out `ISAAC_RADEON_DISABLE_CUDA134_EXPORT_TABLE_FALLBACK=1`).
  - Added `hipFuncGetAttribute` sticky-error guard and switched `resolve_real_hip()` to prefer `RTLD_NEXT` (with `LD_PRELOAD` shim-before-HIP ordering in `scripts/run-isaaclab-radeon.sh`), preventing ZLUDA's out-of-range cluster attribute queries (`>= 10`) from poisoning thread-local HIP `g_lastError` for subsequent PyTorch ROCm ops while returning `hipErrorInvalidValue` faithfully (opt-out `ISAAC_RADEON_DISABLE_HIP_ATTR_ERROR_GUARD=1`).

### Verified & Changed
- **Official Isaac Sim 6.2.0 GA Full RX 7800 XT Verification (`6.2.0-rc.14`, `Kit 110.4`, `PhysX 110.4.4`)**:
  - Verified **17/17** full regression suite PASS (`442 s`, including `11/11` unmodified official examples in `official-compat`), **`61/61` modules / `485/485` PhysX 110.4.4 kernels**, and `probe-warehouse-mdl-pathtracer.py` PASS (`full_warehouse.usd` **`54.80 FPS`**, `small_warehouse_digital_twin.usd` **`48.70 FPS`**, live Newton GPU drop `z = 0.2999 m`).
  - Updated remaining user-facing `6.0.1` references (`install.sh`, `isaac-sim.sh`, `isaac-sim.newton.sh`, `docker/Dockerfile.isaac-radeon-overlay`, `docker/compose.yml`, `scripts/install-official-compat.sh`, `scripts/setup-radeon-env.sh`, `scripts/probe-native-sensor-binding.py` → `"4.0.0"`, `scripts/static-audit.sh`, `.github/` templates, and docs) to Isaac Sim `6.2.0`.
- **Roadmap, Documentation & Repository Hygiene**:
  - Updated [`docs/ECOSYSTEM_INTEGRATION_ROADMAP.md`](docs/ECOSYSTEM_INTEGRATION_ROADMAP.md) (Phase 1–4 shipped status + Phase 5 forward roadmap toward Isaac Lab `v3.2+`, Isaac Sim `7.0`, upstream ZLUDA consolidation, and `v1.0.0`), [`docs/HARDWARE_COMPATIBILITY_MATRIX.md`](docs/HARDWARE_COMPATIBILITY_MATRIX.md), [`docs/INSTALL_AND_TROUBLESHOOTING.md`](docs/INSTALL_AND_TROUBLESHOOTING.md), [`docs/ZLUDA_UPSTREAM_PATCHES.md`](docs/ZLUDA_UPSTREAM_PATCHES.md), [`docs/README.md`](docs/README.md), [`scripts/README.md`](scripts/README.md), and [`README.md`](README.md).
  - Removed stray analyzer artifact `cpuPrimDataProvider.plist` and 2 unused asset PNGs (`showcase-multiphysics-step{0,20}.png`), moved `RUNBOOK_FISH.md` to `docs/research/RUNBOOK_FISH.md`, and archived `probe-zluda-cuda-graph-newton-rl.py` under `scripts/legacy/`.

## [0.8.1] - 2026-12-25

Patch release completing a **fundamental path-tracer image quality, physical parity, and repository modularization overhaul** on top of `v0.8.0`: eliminates optical-glass Total Internal Reflection (TIR) black rim dots, shattered internal Fresnel highlights, low-frequency ceiling/wall cloud blotches, SVGF wide-step corner ringing, Specular ReSTIR double-counting/erasure, and Wavefront energy loss (`20.14 → 30.57 dB` PSNR), adds native 1:1 Halton(2,3) DLAA + SHaRC early termination + 256-SPP unbiased Ground Truth quality gating, and cuts incremental shader/C++ rebuild times by `4–16×`.

### Added
- **256-SPP Unbiased Monte Carlo Ground Truth Quality Gate (`scripts/verify-pathtracer-quality.py`, `./scripts/dev.sh quality`)**:
  - Evaluates whole-frame PSNR vs 256-SPP unbiased MC Ground Truth, per-region 1:1 Laplacian noise (`lap_mean`, `lap_p95`), **8× downsampled low-frequency blotch detection (`lap8`)** on ceiling & walls, **glass TIR black-pixel detection (`dark_pct`)**, floor reflection bias, Specular ReSTIR non-regression, WMMA↔ALU RMSE (`0.055 / 255`), and Wavefront↔Megakernel PSNR (`33.02 dB`).
- **Modular Architecture & Fast Dev Runner (`scripts/dev.sh`, `shaders/include/*.glsl`, `plugins/hdRadeonPathTracer/pt_*.cpp`, `plugins/hdRadeonPathTracer/hydra_*.cpp`, `compat/python/rpt_primitives.py`, `compat/python/radeon_replicator_writers.py`, `compat/radeon_renderer/`)**:
  - Split monolithic C++ engine/Hydra files, extracted 5 shared GLSL headers (`pbr_ggx.glsl`, `color_math.glsl`, `common_structs.glsl`, `radiance_cache.glsl`, `denoise_common.glsl`) as a single source of truth across Megakernel, Wavefront, SVGF, and WMMA/ALU denoisers, deduplicated Python ctypes/mesh builders & USD/Replicator helpers, and added `./scripts/dev.sh` (`build` `~0.2–1.5 s`, `quality`, `gpu`, `audit`, `docker`, `clean-pyc`).
- **SHaRC Early Termination, Off-Screen Seeding & Primary QMC (`shaders/radeon-pathtracer.comp`, `shaders/radeon-pathtracer-wf-shade.comp`)**:
  - Adds stochastic tangent-plane jittered `rcQueryJittered()` with SHaRC early termination on specular→diffuse (`bounce >= 1`) and diffuse (`bounce >= 2`) paths, bounce-1 off-screen cache seeding (`rcB1Valid`) for walls/ceilings reflected inside chrome & glass, and per-pixel Cranley-Patterson R2/Golden-Ratio QMC stratification across primary BRDF, lobe selection, Fresnel, and area-light NEE (active even at `1 SPP/frame`).

### Fixed
- **Glass TIR Black Dots & Shattered Internal Highlights (`shaders/radeon-pathtracer.comp`, `shaders/radeon-pathtracer-wf-shade.comp`, `plugins/hdRadeonPathTracer/pt_render_pass.cpp`)**:
  - Separated glass/transmission bounce budgets (`+8` Megakernel / `+6` Wavefront) from opaque `maxBounces` so grazing glass Total Internal Reflection rays always exit instead of terminating black.
  - Extended deterministic Split-Fresnel to cover **emissive geometry meshes** on front surfaces AND **internal back-surface exit reflections** (eliminating 1-SPP Fresnel coin-flip confetti on glass and glass-in-chrome highlights), with Golden-Ratio QMC fallback.
- **Hybrid Cascaded Split-NRD → WMMA Denoiser & Low-Frequency Blotch/Ringing Elimination (`plugins/hdRadeonPathTracer/pt_render_pass.cpp`, `shaders/radeon-pathtracer-denoise.comp`, `shaders/radeon-pathtracer-neural-{wmma,alu}.comp`, `shaders/include/denoise_common.glsl`, `plugins/hdRadeonPathTracer/neural_denoise_weights.hpp`)**:
  - Cascades 5-pass Split-NRD À-Trous (`step=1,2,4,8,16`, ±65 px diffuse GI footprint while specular self-caps at `step<=4`) into the retrained 816-weight FP16 WMMA neural reconstruction network (`ceil_flat lap8: 2.39 → 0.96`, `-60%`, 1080p lossless PNG `2.7 MB → 668 KB`, `20.97×` noise drop, `glass lap=0.56 p95=2.0`).
  - Adds deterministic 4×4 Bayer sub-step jitter + wide-step luma tightening on `step >= 8` to eliminate SVGF straight-line corner crease echo, curvature-friendly chrome normal power (`mix(28, 14)`) with chroma edge-stopping (`glassChromaWeight`), and disables eager CPU OIDN initialization when `denoiserMode_` is `neural*`.
- **Post-Denoise Halton(2,3) Native 1:1 DLAA / TAAU & Pure Silhouette G-Buffers (`plugins/hdRadeonPathTracer/pt_render_pass.cpp`, `shaders/radeon-pathtracer.comp`, `shaders/radeon-pathtracer-taau.comp`)**:
  - Wires real Halton(2,3) camera-wide jitter into `cam.clipRange.zw` and `tpc.jitter{X,Y}`, runs native `1.0×` DLAA with zero RCAS halo & exact static `1/N` SSAA convergence, and prevents foreground/background surface mixing before denoising.
- **Specular ReSTIR & Wavefront Physical Parity (`shaders/radeon-pathtracer-restir-spec.comp`, `shaders/radeon-pathtracer-wf-{intersect,shade,shadow,resolve}.comp`, `shaders/radeon-pathtracer-post.comp`, `compat/python/rpt_primitives.py`)**:
  - Normalized Specular ReSTIR Pairwise MIS (`canonMisW`) and switched to direct-preserving indirect delta updates (stopped erasing direct specular reflections on floors/metals).
  - Added Wavefront `ltype == 3/5/7` (Disk/Cylinder/EmissiveTri), analytical area-light Veach MIS, rayQuery-free Split-Fresnel glass (`1.5×` queue), glass-transmissive shadow rays, real `specHitDist`, and clearcoat bounce sampling — raising Wavefront PSNR from **`20.14 → 29.39+ dB`** (`33.02 dB` vs Megakernel) at **`1.41×`** speedup.
  - Fixed HDR bloom threshold exposure domain in `radeon-pathtracer-post.comp` and upgraded `make_sphere` default tessellation to `64×32`.

## [0.8.0] - 2026-12-25

Architectural milestone release combining the **Isaac Sim 6.2.0 base transition** (`Kit 110.4`, `PhysX 110.4.4`, `Warp 1.17.0`), **Strix Halo (`gfx1151`) & ROCm 10.x PyTorch support**, and **`HdRadeonPathTracer v8.0`** delivering clean-room **RTX Real-Time 2.0 architectural parity** natively on Vulkan 1.2 + AMD Radeon hardware (World-Space Radiance Hash-Grid Cache, GPU Post-FX Stack, Motion-Vector TAAU, 6-stage Wavefront Path Tracing with 16-bucket Material/Direction SER sorting, Specular ReSTIR, and Vulkan `VK_KHR_cooperative_matrix` 16×16×16 FP16 WMMA Neural Denoiser trained on RX 7800 XT ROCm PyTorch with portable RDNA2 ALU fallback).

### Added
- **Track 1 — World-Space Spatiotemporal Radiance Hash-Grid Cache & GPU Post-FX Stack (`shaders/radeon-pathtracer-rc-resolve.comp`, `shaders/radeon-pathtracer-post.comp`, `shaders/radeon-pathtracer.comp`)**:
  - 262,144-entry camera-adaptive LOD + 6-face normal-shifted hash-grid radiance cache (NRC-equivalent infinite-bounce GI tail + EMA resolve & idle eviction), delivering **`+2.51` sRGB** 2-bounce GI gain on RX 7800 XT at `~0.3 ms` overhead (`ISAAC_RADEON_PT_RADIANCE_CACHE`).
  - 6-mode GPU Post-FX pipeline: 64-bin log-luminance histogram eye-adaptation Auto-Exposure (`ISAAC_RADEON_PT_AUTO_EXPOSURE`), Karis half-res Physical HDR Bloom (`ISAAC_RADEON_PT_BLOOM`, `ISAAC_RADEON_PT_BLOOM_THRESHOLD`), and depth-aware velocity Motion Blur (`ISAAC_RADEON_PT_MOTION_BLUR`).
- **Track 2 — Motion-Vector Temporal Upscaling (`shaders/radeon-pathtracer-taau.comp`, `ISAAC_RADEON_PT_UPSCALER=taau|spatial`)**:
  - Jitter-aware 3×3 closest-depth velocity dilation, 5-tap sharpened Catmull-Rom history reprojection, YCoCg variance clipping with glass/mirror reactive mask, and contrast-gated RCAS.
  - Verified live on RX 7800 XT (`0.67× → 1080p`): **`12.41 ms` (`80.6 FPS`, `2.67×` over native 1080p À-Trous)** paired with trained Neural WMMA (`|mean diff|=0.29`, `lap=1.86` cleaner than native 5-pass À-Trous `2.08`).
- **Track 3 — 6-Stage Wavefront Path Tracing with 16-Bucket Material/Direction Sorting (`shaders/radeon-pathtracer-wf-{raygen,intersect,sort,shade,shadow,resolve}.comp`, `ISAAC_RADEON_PT_WAVEFRONT=1`)**:
  - Separates primary raygen, pure `rayQueryEXT` BVH intersect, 16-bucket Material×Direction radix scatter (AMD SER equivalent, skipped on bounce-0 coherent primary rays), sorted coherent shading (including clearcoat & dual-channel FP16 shadow rays cutting bounce-0 shadow traffic by 50%), pure terminate-on-first-hit shadow rays, and Split-NRD temporal resolve via `vkCmdDispatchIndirect`.
  - Verified live on RX 7800 XT (1080p 4-bounce multi-material gold/chrome/glass Cornell box): **`25.90 ms` (`38.6 FPS`, `1.28×` speedup over Megakernel `33.11 ms`)**; **`20.23 ms` (`49.4 FPS`)** paired with Neural WMMA.
- **Track 4 — Specular ReSTIR & Vulkan `VK_KHR_cooperative_matrix` FP16 WMMA Neural Denoiser (`shaders/radeon-pathtracer-restir-spec.comp`, `shaders/radeon-pathtracer-neural-{wmma,alu}.comp`, `plugins/hdRadeonPathTracer/neural_denoise_weights.hpp`, `scripts/train-radeon-neural-denoiser.py`)**:
  - Pass 1.6 roughness-adaptive GGX glossy reflection reservoir reuse (`ISAAC_RADEON_PT_RESTIR_SPEC`, `0.51 ms` at native 1080p).
  - Parallel Wave32 4-scale `17×17` bilateral pyramid + 3-layer 16×16×16 FP16 WMMA cooperative-matrix neural denoiser (`ISAAC_RADEON_PT_DENOISER=neural|neural-wmma|neural-alu`), trained on **3.26M real RX 7800 XT path-traced pixels** in ROCm PyTorch (`3.02×` FP16 log-L1 reduction), achieving **`3.31×`** live HF noise reduction (`26.58 ms` vs `33.11 ms` 5-pass À-Trous) and **`0.107 / 255` RMSE** bit-parity with the portable RDNA2 ALU shader.
- **Verification, Stats, & Config Catalog (`scripts/probe-pathtracer-v8-rtxrt2.py`, `tests/test_pathtracer_v8_rtxrt2.py`, `compat/python/radeon_config.py`, `plugins/hdRadeonPathTracer/hdRadeonPathTracer.cpp`)**:
  - Exposed all 7 v8.0 telemetry flags in `HdRadeonPathTracer::GetRenderStats()`, registered all v8.0 env controls in `ENV_CATALOG`, updated Docker/CMake/prebuilt packaging for all 16 SPIR-V shaders, and consolidated upstream ZLUDA patch triage (`docs/ZLUDA_UPSTREAM_PATCHES.md`: Patch `0013` Cargo 1.100 confirmed fixed in `vosen/ZLUDA` `master`).

### Changed
- **Isaac Sim 6.2.0 base (`Kit 110.4`, `PhysX 110.4.4`, `Warp 1.17.0`)**: app files, extension registry, and Warp version now follow the installed Isaac Sim 6.2.0 release (`compat/apps/*.kit`, `apps/*.kit`, `scripts/common-env.sh`, `scripts/port/`, `tests/test_port_tools.py`); 6.0.1 no longer starts with these app files.
- **App files, extension registry and Warp follow the installed release** (`compat/apps/*.kit`, `scripts/common-env.sh`): the registry line comes from the tree's `VERSION`, and the Warp default is the tree's own `omni.warp.core` outside 6.0.x. An explicit `ISAAC_RADEON_WARP_VERSION` is kept.
- **`apps/*.kit` exact pins and the `static-audit.sh` lock table** are 6.2.0's.
- A defaulted `ISAAC_RADEON_WARP_VERSION` is no longer exported to child processes; only an explicit one is.

### Added (Strix Halo, ROCm 10.x, & Porting Tools)
- **`scripts/port/`**: GPU-free checks for porting to a new Isaac Sim release (ABI and kernel inventories, app-file sync, a start without a GPU, plugin and patch checks), with `tests/test_port_tools.py`.
- **ROCm 10.x PyTorch overlay** (`scripts/rocm-version.sh`, `scripts/setup-radeon-env.sh`, `scripts/run-isaaclab-radeon.sh`, `scripts/install-prebuilt-bundle.sh`): the wheel index follows the host ROCm (`torch==2.16.0+rocm10.2` on ROCm 10.2; rocm7.2 instead of rocm7.1 on `gfx115x`, where the 7.1 wheel crashes in hsa-runtime).
- **TorchScript decorator shim** (`compat/python/isaac_radeon_torch_compat.py`): identity `torch.jit.script` / `export` / `unused` / `ignore` on torch builds without TorchScript, so Isaac Lab `v3.0.0` imports.
- **Body-mounted camera poses without Fabric GPU interop** (`compat/python/isaac_radeon_lab_frames.py`).
- **Lens distortion for Isaac Lab cameras** (`compat/isaaclab_radeon_renderer.py`): `spawn.distortion` reaches `set_camera_distortion` per camera.
- **Look taken from USD under a render-only model** (`compat/isaaclab_radeon_renderer.py`, `ISAAC_RADEON_PT_USD_LOOK`): materials resolved through USD bindings (including `strongerThanDescendants`), OmniPBR tint, default looks for library MDL materials referenced by URL, sRGB model colours linearised; material and light inputs followed per frame; static prims follow USD pose and `xformOp:scale`; proportional intensity and exposure mapping with colour temperature; domes hidden from cameras (`visibleInPrimaryRay`) drawn black behind the scene; `.exr` dome textures through OpenCV.
- **`RadeonPathTracerRendererCfg.engine_group`** and **`temporal_history`**: an engine of its own per camera size (cameras of different sizes on one engine rebuild every render target on each camera call; the renderer now says so once), and frames rendered from scratch on request.
- **`ISAAC_RADEON_PT_SCENE_DUMP`**, **`ISAAC_RADEON_PT_USD_VISIBILITY`**, **`ISAAC_RADEON_LAB_BODY_FRAME_POSES`**, **`ISAAC_RADEON_PT_VIEWPORT_UPDATES`**, **`ISAAC_RADEON_PT_ALWAYS_UPLOAD_MESHES`** environment switches.
- `tests/test_strix_halo_rocm10_and_lab_kit.py`.

### Fixed
- **Kit startup deadlock** on many-core hosts: carb plugins are pre-loaded before `SimulationApp` (`compat/python/sitecustomize.py`).
- **Vulkan ray-query device selection** on a single-APU host (`tools/p15-vulkan-ray-backend.cpp`).
- **Mixed torch under Kit**: lazily imported submodules (`torch._dynamo`) and `typing_extensions` now come from the ROCm overlay, not Isaac Sim's bundled torch.
- **MIOpen on `gfx115x`**: `MIOPEN_FIND_MODE=FAST` by default (`scripts/radeon-compat-env.sh`).
- **Per-step mesh vertex uploads** (`compat/isaaclab_radeon_renderer.py`): `update_geometries` sent every mesh's vertices to the engine once per camera per step (a vertex copy, a normal rebuild and a BLAS refit per instance), rigid or not. A mesh is now sent only when its vertices differ from what the engine holds. Isaac Lab manipulation scene with 8 envs, 2 cameras and 216 mesh instances on a Radeon 8060S: 0.69 -> 1.22 steps/s.
- **`RadeonPathTracerRenderer` under PhysX** (`compat/isaaclab_radeon_renderer.py`): no `KeyError` for bodies the scene data provider does not publish (they keep their rest pose); a duplicate fixed joint no longer stops the render model's USD import; collider-and-visual prims are drawn.

## [0.7.15] - 2026-12-21

Patch release completing a **deep 7-track shader/denoiser/ReSTIR/scene-sync de-graining and convergence overhaul** of `HdRadeonPathTracer`, eliminating root-cause Pass-0 SVGF variance type confusion, oblique-floor perspective depth rejection, isolated firefly bleed, glossy specular shelf speckling, metallic demodulation blowup, RNG pixel collisions, ReSTIR-DI emissive double-counting, ReSTIR-GI multi-SPP bias & blotch snowballing, flat-surface RCAS noise amplification, no-op scene-sync accumulation resets, and premature 32-SPP CPU OIDN stalls/blotches.

### Fixed
- **Split-NRD SVGF Denoiser (`shaders/radeon-pathtracer-denoise.comp`)**:
  - **Pass-0 Variance Type Confusion & Units**: Pass-0 neighbor taps previously read `inDiff[sIdx].a` / `inSpec[sIdx].a` (history length `1..128`) as luminance variance; now reads temporal variance directly from `moments[sIdx]` divided by `max(histLen, 1.0)`, scales Pass-0 center moment variance by `1/histLen` (variance of accumulated mean), and computes exact scalar-luminance variance (`dLumM1`/`dLumM2`, `sLumM1`/`sLumM2`) in the 3×3 spatial bootstrap.
  - **Projective `1/z` Oblique-Floor Tangent-Plane Depth**: Replaced linear `z` extrapolation (which rejected coplanar warehouse floor taps at coarse steps 8/16 due to perspective `1/y` curvature) with reciprocal-depth `invZ = 1/z` linear tangent-plane extrapolation (`sigmaInvZ = max((0.025 + 0.0012 * step) * invZ0, 1e-5)`), restoring full 65×65 px floor denoising while tightening thin-shelf edge rejection.
  - **Pass-0 Neighbor Firefly Clamp & Glossy/Frosted Specular Filtering**: Clamps Pass-0 neighbor taps against the center 3×3 upper envelope (`hiDiffNb`/`hiSpecNb`) so isolated 1 px fireflies cannot bleed into 24 neighbors; tightens the mirror/clear-glass zero-blur guard to `rough < 0.025` (mirrors) / `rough < 0.04` (clear glass) with smooth `smoothstep(0.022, 0.055, r0)` specular blending and frosted-glass filtering (`step <= 2..4`), eliminating the `0.045–0.09` specular noise shelf on polished concrete floors and painted metal.
- **Path Tracer Core, ReSTIR-DI/GI, & Contrast-Gated RCAS (`shaders/radeon-pathtracer.comp`, `shaders/radeon-pathtracer-restir-gi.comp`, `shaders/radeon-pathtracer-aa.comp`)**:
  - **Exact Camera-Center Perspective Depth**: Stores `primaryCamDist = isOrtho ? tHit : length(hitPos - vInvView[3].xyz)` in `gbufNormalDepth.w`, `giOrigTHit`, and ReSTIR-DI `expectedPrevZ` to match `computeExpectedPrevZ()` with zero near-plane offset error while preserving `primaryTHit` for specular hit-distance tracking.
  - **Specular Demodulation & Zero-Collision RNG**: Raises the metallic specular demodulation floor from `0.08` to `0.28` (`12.5× → 3.57×` max amplification, `~12×` lower variance on dark metals), adds a post-demodulation primary specular firefly clamp (`lum <= 48.0`), and replaces linear XOR pixel RNG seeds (which had 24.5% neighbor collisions) with a full-avalanche `hashU32()` bijection in both the primary path tracer and ReSTIR-GI spatial pass.
  - **ReSTIR-DI Emissive Dedup, Unbiased ReSTIR-GI `P_elig`, & Anti-Blotch Spatial Tuning**: Prevents bounce-1 emissive mesh double-counting when bounce-0 used ReSTIR-DI; normalizes `giKdAoScalar` by `giProbActive = 1 - (1 - diffProb)^spp` so Pass 1.5 conditional expectation stays unbiased across all `spp >= 1`; tightens ReSTIR-DI spatial reuse (`rad = 1.5..4.5`, `maxTapM = 4`) and ReSTIR-GI spiral radius (`10..16 px`) + M-feedback (`0.25×`, cap `10.0`) to eliminate 16–33 px correlated floor blotches.
  - **Contrast-Gated RCAS**: Gates Catmull-Rom RCAS sharpening by `edgeGate = smoothstep(0.035, 0.10, localContrast)` so flat low-contrast walls and floors incur zero RCAS grain amplification while high-contrast signage and silhouettes remain crisp.
- **Engine Convergence, Auto-OIDN Gating, & Hydra MDL/Preset Parity (`plugins/hdRadeonPathTracer/radeon_pathtracer_vk.hpp`, `plugins/hdRadeonPathTracer/hdRadeonPathTracer.cpp`)**:
  - **No-Op Scene Sync Early-Out & Float-Tolerance Camera Check**: `updateTransformsMaterialsLightsFast()` skips TLAS rebuilds and progressive resets when transforms, instance metadata, materials, and lights are unchanged; `HdRadeonRenderPass` uses float-precision `1e-5f` matrix tolerance (`mat4Close`) to avoid double-precision LSB jitter resets; direct `renderPass()` callers auto-detect `viewProj` drift `> 1e-5f` and transition cleanly to temporal reprojection.
  - **Converged-Only `>= 64 SPP` Auto OIDN**: `auto` mode triggers CPU OIDN only on final converged frames with `>= 64` accumulated samples (`balanced`/`high`/`ultra` at convergence, or 64-SPP checkpoints when `maxSamples == 0`), keeping `realtime` (`maxSamples=32`, `0.67×`) 100% on GPU Split-NRD SVGF (eliminating both 106–161 ms CPU stalls and low-SPP raw-input OIDN blotches) and removing mid-convergence 64-SPP popping. Explicit `oidn`/`oidn-always` modes remain unrestricted.
  - **MDL Constructor Defaults & Quality Presets**: Parses `float(...)`, `int(...)`, and `bool(...)` constructors in `parseMdlDefaultsFromText()` (matching core `OmniPBR.mdl` defaults) and wires `"production"` (`8 SPP / 256 max`) and `"cinematic"` (`16 SPP / 512 max`) presets into `applyQualityPreset()`.
- **Verification & Showcase Refreshes (`tests/test_pathtracer_v73_and_sdg.py`, `scripts/probe-radeon-pathtracer-v7-features.py`, `scripts/probe-radeon-pathtracer-mdl-advanced.py`, `docs/assets/`)**:
  - Live RX 7800 XT quantitative Track-7 before/after on `small_warehouse_digital_twin.usd` (`1.0× realtime` 32 SPP): `floor_right_specular` `hp2_rms 3.22 → 1.27` (`-60.6%`), `sp>10 96.8 → 0.0` (`-100%`), `sp>5 259.5 → 0.0` (`-100%`), mean across all 6 patches `sp>10 17.4 → 1.2` (`-93%`, `0.2` in `balanced` 80-SPP pure SVGF, outperforming `v0.7.14` 64-SPP OIDN `7.8`) and `0.67× realtime` `0.0` speckles across all 6 patches; `full_warehouse.usd` (`1.0× realtime`): `floor_center_specular` `hp2 1.29 → 0.65` (`-50%`), `16–33 px` blotches `405.3 → 11.6` (`-97%`), `wall_upper_flat` `sp>5 28.9 → 0.0` (`-100%`), while sustaining `52.15 FPS` (`full_warehouse`) / `42.05 FPS` (`digital_twin`) moving-camera in `realtime` mode.
  - Aligned `probe-radeon-pathtracer-v7-features.py` ReSTIR-GI threshold with 128-SPP unbiased Monte Carlo ground truth (`6.67` vs `6.40` MC) and masked `probe-radeon-pathtracer-mdl-advanced.py` clearcoat peak check to `SphereCoat`'s interior disk (`0.4092` vs `0.2435` off), passing **8/8** live RX 7800 XT probes and refreshing the warehouse + MDL showcase renders in `docs/assets/`.

## [0.7.14] - 2026-12-21

Patch release delivering **GPU OpenCV Pinhole & Equidistant Fisheye camera distortion + C ABI v5**, **Isaac Sim 6.0.1 `isaacsim.sensors.experimental.rtx` & `omni.replicator.core` SDG drop-in compatibility** (Warp `cuda:0` / `out=` buffers, `DiskBackend`/`BasicWriter`, real Session-Layer `UsdRender.Product` prims), **upgraded ROS 2 OmniGraph camera & 3D RTX LiDAR routing** (live separate-process `rclpy` subscriber delivery verified on unmodified `camera_periodic.py --test` and `rtx_lidar.py --test`), **Newton zero-extent Box collider Session-Layer auto-sanitization** (`small_warehouse_digital_twin.usd` plays cleanly under Newton GPU physics), and **5 Path Tracer graininess/noise root-cause fixes** (~37% floor high-frequency noise reduction with zero FPS regression on RX 7800 XT).

### Added
- **Path Tracer Optics, C ABI v5, & Live GUI Render Settings (`shaders/radeon-pathtracer.comp`, `plugins/hdRadeonPathTracer/hdRadeonPathTracer.cpp`, `radeon_pathtracer_vk.hpp`, `radeon_pathtracer_capi.h`, `radeon_pathtracer_capi.cpp`, `compat/isaaclab_radeon_renderer.py`, `scripts/probe-pathtracer-v73-adversarial.py`)**:
  - Adds GPU OpenCV Pinhole (radial/tangential `k1..k6, p1, p2`) and Equidistant Fisheye distortion (`rpt_set_camera_distortion`), near/far `clippingRange` enforcement (`rpt_set_camera_clip_range`), spotlight `shaping:focus` cone falloff, left-handed (`leftHanded`) mesh winding orientation, live GUI Render Settings synchronization in `HdRadeonPathTracer`, and C ABI v5 handshake (`rpt_abi_version() == 5`, verified in both native Arch and Ubuntu 24.04 Docker container builds).
- **Isaac Sim 6.0.1 `isaacsim.sensors.experimental.rtx` & `omni.replicator.core` SDG Compatibility (`compat/python/isaac_radeon_rtx_sdg.py`, `compat/python/isaac_radeon_sensors.py`, `compat/python/sitecustomize.py`, `scripts/radeon-compat-env.sh`, `docker/Dockerfile.isaac-radeon-overlay`)**:
  - Provides non-invasive default-on overlays (preserving upstream writer registries and non-RTX physics sensors) for `RtxCamera`, `CameraSensor`, `TiledCameraSensor`, `Lidar`, and `LidarSensor` backed by Vulkan `HdRadeonPathTracer` + P17 Ray-Query with Warp `cuda:0` outputs and pre-allocated `out=` buffers (live RX 7800 XT verified on unmodified `camera_annotator_devices.py --test` `3/3 [PASS]`, `camera_opencv_pinhole.py --test`, `camera_opencv_fisheye.py --test`, and `camera_tiled.py --test`).
  - Implements `omni.replicator.core` `DiskBackend`, `BasicWriter`, `rep.functional.create`/`modify`, `rgb`, `distance_to_camera`, `bounding_box_2d_tight`/`loose`, `bounding_box_3d`, `motion_vectors`, and `device="cuda"` — passing unmodified official `sdg_getting_started_01.py --test` (`[SDG][Test][PASS]`) with real PNG/NPY/JSON outputs.
  - Defines real USD `UsdRender.Product` prims (`/Render/RadeonRenderProduct_*`) in the USD Session Layer so downstream Isaac Sim nodes (`OgnIsaacCreateRenderProduct`, `OgnROS2CameraInfoHelper`, `ViewportManager.get_camera`) resolve without errors.
- **ROS 2 OmniGraph Router Upgrade (`extensions/isaac.radeon.stage.autoroute/isaac_radeon_stage_autoroute/ros2_og_router.py`)**:
  - Upgrades `ROS2RtxLidarHelper` to publish 3D `sensor_msgs/msg/PointCloud2` (`x,y,z,intensity`) alongside 2D `LaserScan`, upgrades `ROS2CameraHelper` to publish Vulkan PathTracer RGB + distortion-populated `CameraInfo` + extra AOVs, and honors `SDGPipeline` `IsaacSimulationGate` throttling.
  - Verified live on RX 7800 XT with separate-process `rclpy` subscribers receiving real messages from unmodified official `camera_periodic.py --test` (`/rgb` `1280×720` `rgb8`, `/depth` `32FC1`, `/camera_info` `plumb_bob`) and `rtx_lidar.py --test` (`/point_cloud` `5,760` pts `PointCloud2`, `/scan` `360` rays / `319` valid hits `LaserScan`).
- **Newton Zero-Extent Collider Auto-Sanitization & Launcher Parity (`extensions/isaac.radeon.stage.autoroute/isaac_radeon_stage_autoroute/extension.py`, `isaac-sim.fabric.sh`, `isaac-sim.streaming.sh`)**:
  - Auto-sanitizes degenerate zero-extent non-plane colliders in the USD Session Layer (never modifying source USD layers), enabling `small_warehouse_digital_twin.usd` (`6` sanitized colliders) to play cleanly under Newton 0.6.1 GPU physics without `Only plane shapes are allowed to have a size of zero` errors.
  - Brings `./isaac-sim.fabric.sh` and `./isaac-sim.streaming.sh` to `--radeon-pathtracer` parity and verifies unmodified official `urdf_import.py --test` and `mjcf_import.py --test`.

### Fixed
- **Path Tracer Graininess & Specular Noise Root Causes (`shaders/radeon-pathtracer.comp`, `shaders/radeon-pathtracer-denoise.comp`, `shaders/radeon-pathtracer-aa.comp`, `plugins/hdRadeonPathTracer/radeon_pathtracer_vk.hpp`, `plugins/hdRadeonPathTracer/oidn_denoiser.hpp`, `tests/test_pathtracer_v73_and_sdg.py`)**:
  - Fixed 5 non-intentional grain/noise root causes (~37% floor high-frequency noise reduction on RX 7800 XT warehouse captures with zero FPS regression while keeping sharp mirrors, glass, and textures):
    1. Macro-blended normal-map G-buffer (`Nmacro` blended with `Nface` at `0.28`) so high-frequency normal maps stop breaking SVGF spatial weights and temporal reprojection.
    2. Glossy dielectric specular bounce floor (`minDielectricSpec = mix(0.32, 0.15, smoothstep(0.10, 0.55, effRough))`) reducing low-SPP specular variance on glossy warehouse floors without extra rays.
    3. SVGF sentinel specular hit-distance guard (`hitDist0 < 500.0 && sHitDist < 500.0`) and mirror/glass roughness preservation (`rough < 0.045` / `smoothstep(0.045, 0.09, r0)`).
    4. Noise-guarded RCAS sharpening (`cleanGate = 1.0 - smoothstep(0.015, 0.06, spikeAmt)`) preventing amplification of residual Monte Carlo speckles, plus full scaled-frame FXAA edge search (`kUpSteps[10]`) and Catmull-Rom OIDN output upscaling.
    5. Retained full 5-pass A-Trous denoising (`blend = 1.0`) through `64` accumulated samples to avoid premature raw-noise re-injection.
  - Added deterministic pytest structural invariants across `tests/test_pathtracer_v73_and_sdg.py`, `tests/test_radeon_pathtracer.py`, and `tests/test_radeon_pathtracer_v4_and_sensors.py`, and refreshed warehouse showcase renders (`docs/assets/radeon-pathtracer-full-warehouse-mdl-rx7800xt.png`, `docs/assets/radeon-pathtracer-digital-twin-warehouse-rx7800xt.png`).

## [0.7.13] - 2026-12-21

Patch release delivering **official Omniverse Warehouse MDL / UE4 / OmniPBR / OmniGlass real-time Vulkan path tracing** (`full_warehouse.usd` with **3,471 MDL materials / 131 remote S3 textures / 141 deduplicated BLASes @ `52.8–56.9 FPS`** and `small_warehouse_digital_twin.usd` with **100 MDL materials / 125 remote textures / 117 deduplicated BLASes @ `45.8 FPS`** at `1047×580` `realtime` preset on RX 7800 XT), **1024 bindless texture slots with stage-switch texture reclamation**, **64-bit content-hash BLAS deduplication with safe per-instance material isolation**, and **seamless Newton GPU Physics (`cuda:0` via ZLUDA) + `HdRadeonPathTracer` GUI launch & live visual viewport coexistence** (`./isaac-sim.newton.sh --radeon-pathtracer`).

### Added
- **Direct Omniverse MDL (`UsdUtilsStageCache` + `.mdl` Source Parsing) & Parallel Remote `ArResolver` Texture Loader (`plugins/hdRadeonPathTracer/hdRadeonPathTracer.cpp`, `CMakeLists.txt`, `scripts/build-ubuntu-pathtracer-docker.sh`)**:
  - Extracts MDL surface shaders directly via `UsdUtilsStageCache::Get().GetAllStages()` + `UsdShadeMaterial::ComputeSurfaceSource("mdl")` without advertising `"mdl"` in `GetMaterialRenderContexts()` (which otherwise causes OpenUSD `UsdImaging` to collapse `outputs:surface` to `void`).
  - Parses `.mdl` source text via `ArResolver` (supporting local, USDZ, and remote HTTPS/S3 Omniverse assets) across all three official warehouse MDL patterns: preset wrappers (`OmniPBR` / `OmniGlass` / `OmniSurface`), UE4 material functions (`MI_Floor_01`, `MI_LampCeilingA`, `M_Glow`, `M_AisleSign` `Text`, `MI_SignB` `TextureSelection`), and inline `let { texture_2d(...) }` bodies (`M_TrafficCone.mdl`, `M_WetFloorSign.mdl`).
  - Supports `project_uvw` triplanar UVs, `U_Tiling`/`V_Tiling`/`MainTiling`, ORM channel mapping, opacity cutouts, emissive fixtures, and Omniverse photometric `UsdLux` (`RectLight`/`SphereLight`/`DiskLight`/`CylinderLight`) normalization.
  - Expands bindless texture capacity (`kMaxTextures` / `uTextures[]`) from `512` to **`1024`** with lock-free parallel `ArResolver` + `HioImage` decode, URI deduplication, and automatic empty-stage texture reclamation (`maybeReclaimTexturesOnEmptySceneLocked()`) across all Rprim/Material/Light `Finalize()` paths so browsing multiple warehouse scenes in one GUI session never accumulates stale VRAM or exhausts texture slots.
  - Adds 64-bit content-hash BLAS deduplication (`computeGeometryHash()`) compressing thousands of repeated warehouse meshes down to `141` BLASes (`full_warehouse.usd`) / `117` BLASes (`small_warehouse_digital_twin.usd`), paired with `resolveTriMaterialId()` instance flag gating (`(instances[instIdx].flags & 8u) == 0u`) to prevent cross-instance material aliasing.
- **Newton GPU Physics + `HdRadeonPathTracer` GUI Coexistence & Visual Sync (`isaac-sim.newton.sh`, `compat/apps/isaacsim.exp.full.newton.kit`, `extensions/isaac.radeon.stage.autoroute/isaac_radeon_stage_autoroute/extension.py`, `compat/python/radeon_config.py`)**:
  - Wires `ensure-hd-radeon-pathtracer.sh` and `PXR_PLUGINPATH_NAME` into `./isaac-sim.newton.sh --radeon-pathtracer` (full parity with `./isaac-sim.sh`) and updates `isaacsim.exp.full.newton.kit` window title and `capture_graph_physics_step = false`.
  - Adds `_apply_newton_radeon_compat()` in `isaac.radeon.stage.autoroute` to disable unsupported CUDA 12.4+ conditional graph capture (`wp_cuda_graph_insert_while` / CUDA error `801`) in `isaacsim.physics.newton` on ZLUDA without patching Isaac Sim's installed extension files.
  - Adds `_NewtonFabricToUsdBridge` (Session-Layer dynamic body sync with scale & nested-parent preservation and clean `restore()` Reset-on-Stop) for non-FSD (`useFabricSceneDelegate=false`) sessions, while staying zero-overhead when Fabric Scene Delegate is active.
  - Syncs `ISAAC_RADEON_PT_QUALITY` catalog with `realtime` / `60fps` / `upscale` presets.
- **Live Warehouse MDL + Newton Visual Drop Verification Probe & Offline Structural Guards (`scripts/probe-warehouse-mdl-pathtracer.py`, `tests/test_pathtracer_v73_and_sdg.py`, `tests/test_official_compat.py`, `tests/test_radeon_pathtracer_v4_and_sensors.py`)**:
  - Verifies `full_warehouse.usd` (`52.8–56.9 FPS` moving @ `1047×580`, `3,471` MDL mats, `131` textures), `small_warehouse_digital_twin.usd` (`45.8 FPS` moving, stage-switch texture reclamation to `125` textures), and live Newton GPU drop (`z = [1.9985, 1.6358, 0.6352, 0.2999]` vs exact `0.3000 m` resting height) with visually verified `HdRadeonPathTracer` captures (`orange_top: 13,716 → 0`, `orange_bot: 0 → 14,144`) and clean Reset-on-Stop (`z = 2.0000 m`).

### Fixed
- **Autoroute `_on_update()` Per-Frame `stage.Traverse()` Bottleneck (`extensions/isaac.radeon.stage.autoroute/isaac_radeon_stage_autoroute/extension.py`)**: gated Storm photometric light normalization strictly on `HdStormRendererPlugin` and stage-change/throttled ticks, eliminating full-stage CPU traversal every frame while running `HdRadeonPathTracer` on large warehouse scenes.

## [0.7.12] - 2026-12-21

Patch release delivering **`HdRadeonPathTracer v7.3`** (**`99.9–103.8 FPS` @ 1080p** via Catmull-Rom + RCAS spatial upscaling [`1.91–1.95×` over native], **`33.61%`** RADV Vulkan BLAS compaction VRAM savings, **`0.809 ms`** in-place deformable/UsdSkel BLAS refit, and **8/8 AMD-native Replicator SDG annotators**), **Kitless `RadeonPathTracerRenderer v2`**, **8 rendering/shader/OIDN/upscaler visual bug fixes** (visually verified on live RX 7800 XT), a **6-scenario PhysX 5 GPU (ZLUDA) vs CPU 1-to-1 trajectory & contact-force parity + bit-exact GPU determinism gate (`physx-gpu-cpu-parity`)**, a **clean-room structural bug-prevention architecture** (canonical C ABI v4 handshake, fail-closed Vulkan↔HIP PCI BDF coherence, monotonic AOV generations, single-authority HIP external-memory importer, unified C/C++/Python JSONL trace `ISAAC_RADEON_TRACE_LOG`, and centralized typed C++/Python env config), **all 10/10 upstream `vosen/ZLUDA` `master` PRs submitted (`#707`–`#725`) + `RenderKit/oidn#312` + ZLUDA Patch `0013` (Cargo 1.100+ build layout)**, **Hosted two-process P22 `rosidl::BufferBackend` qualification**, **RDNA2 `gfx1036` iGPU live smoke + RDNA4/3.5 unified-memory GTT fallback**, and a **17-gate 1-command integrated regression suite (`17/17 PASS`) with CI baseline receipt guard**.

### Added
- **`HdRadeonPathTracer v7.3` & Kitless `RadeonPathTracerRenderer v2` (`plugins/hdRadeonPathTracer/`, `shaders/radeon-pathtracer*.comp`, `compat/isaaclab_radeon_renderer.py`, `compat/radeon_replicator_annotators.py`, `scripts/probe-pathtracer-v73-and-kitless-v2.py`)**:
  - **1080p Spatial Upscaling (`rpt_set_render_scale` / `ISAAC_RADEON_PT_RENDER_SCALE`)**: 16-tap Catmull-Rom bicubic upscale + RCAS sharpening in `radeon-pathtracer-aa.comp` with exact per-AOV exported dimensions (`aovWidth`/`aovHeight`). Live RX 7800 XT: **`10.01 ms` (`99.9 FPS`)** (`9.63 ms` / `103.8 FPS` peak) at `0.67→1080p` vs **`19.08 ms` (`52.4 FPS`)** native (**`1.91–1.95×` speedup**).
  - **Vulkan BLAS Compaction**: `VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR` + `VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR` + `vkCmdCopyAccelerationStructureKHR`, saving **`33.61%` BVH VRAM** on RX 7800 XT (`1,366,848 B → 907,392 B`), reported via `rpt_get_stats_v2` and Hydra `GetRenderStats()`.
  - **In-Place Deformable Mesh / `UsdSkel` BLAS Refit (`rpt_update_mesh_vertices`)**: updates vertex SSBO, recomputes smooth normals, and refits BLAS in **`0.809 ms`** (2,450-tri cloth, `0` BLAS rebuilds).
  - **Domain Randomization API & 2D PBR Texture / HDRI Extraction**: `rpt_update_materials` / `rpt_update_lights` update GPU materials, lights, and dome HDRI yaw with `0` BLAS rebuilds (`sphere_rgb_delta=1.0171`); connected USD `UsdUVTexture` / MaterialX 2D albedo/normal/roughness/metallic/opacity/emissive/AO maps + `DomeLight` HDRI upload; single-submit multi-view tiled atlas rendering (`rpt_render_batch`, `1.217 ms` for 16 envs).
  - **AMD-Native Replicator SDG Annotator Layer (`compat/radeon_replicator_annotators.py`)**: produces all **8/8** annotators (`rgb`, `distance_to_camera`, `distance_to_image_plane`, `normals`, `instance_id_segmentation`, `semantic_segmentation`, `bounding_box_2d_tight`, `bounding_box_3d`) directly from `HdRadeonPathTracer` Vulkan AOVs with explicit `backend="HdRadeonPathTracer-Vulkan"` and GPU-clone-first ROCm external-memory readback safety.
- **PhysX 5 GPU (ZLUDA) vs CPU 1-to-1 Parity & Determinism Gate (`scripts/probe-physx-gpu-vs-cpu-parity.py`, integrated as `physx-gpu-cpu-parity` in `scripts/run-radeon-regression-suite.sh` & `ci/rx7800xt-regression-baseline.json`)**:
  - Compares PhysX 5 GPU (`cuda:0` via Warp/ZLUDA) against PhysX 5 CPU (`cpu`) from identical tensor-initialized states across 6 isolated subprocess scenarios (note: compares against local host PhysX 5 CPU, not an NVIDIA GPU):
    - `ballistics_and_bounce`: max position error **`2e-6 m`**, bounce apex error **`0.0 m`** (`0.8524 m` vs `0.8524 m`).
    - `friction_sliding`: max position error **`6.4e-5 m`**, final stopping distance error **`4e-5 m`** (`1.12190 m` vs `1.12194 m`, analytic `1.14679 m`).
    - `stacked_boxes_and_contacts` (4-box tower): max box error **`0.46 mm`**, summed vertical contact force **`39.323 N`** vs CPU **`39.249 N`** (`0.188%` rel error; expected weight `39.240 N`).
    - `articulation_drive_and_pendulum` (2-DoF PD-driven shoulder + passive pendulum): `q0` RMSE **`0.000121 rad`**, `q1` RMSE **`0.0110 rad`**, max joint error **`0.0249 rad`**.
    - `mesh_convex_decomp_vs_trimesh` (convex-decomposition torus dropped into concave triangle-mesh bowl): final `z` error **`1e-5 m`**, radial error **`2e-5 m`**, early free-fall RMSE **`0.0 m`**.
    - `gpu_determinism_repeat` (two fresh GPU subprocesses): max joint diff **`0.0 rad`**, max velocity diff **`0.0 rad/s`** (bit-exact repeatability).
- **Structural Bug-Prevention Architecture (`plugins/hdRadeonPathTracer/radeon_pathtracer_capi.h`, `compat/radeon_trace.h`, `compat/radeon_env.hpp`, `compat/python/radeon_config.py`, `compat/radeon_pathtracer_tensor_bridge.py`, `docs/research/ARCHITECTURAL_HARDENING_AND_GHOST_COMPARISON.md`)**:
  - **Canonical C ABI v4 Handshake & Offline Parity Guard**: `rpt_abi_version()` (`4u`), `rpt_struct_sizes()`, and `rpt_device_pci_bus_id()` checked at library load plus AST header↔ctypes parity test in `pytest`.
  - **Fail-Closed Vulkan ↔ HIP Physical GPU PCI BDF Coherence**: exports `VK_EXT_pci_bus_info` BDF (`dddd:bb:dd.f`) from `PathTracerEngine` and validates against `hipDeviceGetPCIBusId()` before any `VK_KHR_external_memory_fd` export/import (live-verified on RX 7800 XT `0000:03:00.0` vs RDNA2 APU `0000:73:00.0`).
  - **Monotonic AOV Generations & Single-Authority HIP External-Memory Importer**: `rpt_aov_generation()` / `hdRadeonPathTracerAovGeneration()` prevents stale Vulkan buffer UAF across resizes/scale changes; all Python `hipImportExternalMemory` callers consolidated into `import_external_memory_aov_fd()` with unconditional FD close (eliminating 2 OS FD leaks in probes).
  - **Unified C / C++ / Python JSONL Decision Trace & Typed Env Parsing**: single opt-in `ISAAC_RADEON_TRACE_LOG` JSONL schema across `SHIM`, `PT_VK`, `PT_HYDRA`, `OIDN`, `ENV`, `PT_ENV`, `PT_CAPI`, and `HIP_INTEROP` (zero I/O when unset), backed by `isaac_radeon::envBool/envInt/envFloat/envChoice` in C++ and `radeon_config.py` in Python (eliminating raw `std::getenv` in guarded C++ paths and raw env parsing in both `sitecustomize.py` hooks).
- **ZLUDA Upstream Submission Sync, Patch `0013`, & Hosted P22 Two-Process Qualification (`compat/zluda-upstream-patches/0013-*`, `compat/zluda-upstream-master-prs/`, `scripts/verify-ros2-rolling-colcon-docker.sh`, `docs/ZLUDA_UPSTREAM_PATCHES.md`, `docs/CURRENT_P22_FRONTIER.md`)**:
  - Submitted all **10/10** PR-eligible `vosen/ZLUDA` `master` patches (`#707` & `#713` merged; `#711`, `#712`, `#716`, `#720`, `#721`, `#723`, `#724`, `#725` open `MERGEABLE`) and filed Intel OIDN issue `RenderKit/oidn#312` (RDNA3 `gfx1101` WMMA nondeterminism vs clean RDNA2 `gfx1036`).
  - Added legacy Patch `0013` (`llvm_zluda/build.rs`) walking `OUT_DIR` ancestors to `"build"` so both Cargo `<= 1.99` and Cargo `>= 1.100` resolve build profiles cleanly (`ZLUDA_PATCH_SERIES_VERIFY=PASS count=13`).
  - Extended `verify-ros2-rolling-colcon-docker.sh` (hardened with quoted `<<'DOCKER_EOF'` heredoc) with `fork()` two-process `rosidl::BufferBackend` `AF_UNIX` `SCM_RIGHTS` + `SO_PEERCRED` byte-exact roundtrip and P21 `retire_loan()` stale-token rejection.
  - Added RDNA4 (`7552` RX 9070 GRE) and RDNA3.5 Krackan Point (`1114` `gfx1152`) PCI IDs + Vulkan `makeBuffer()` `VK_ERROR_OUT_OF_DEVICE_MEMORY` unified-memory GTT fallback.
- **17-Gate Integrated Regression Runner, CI Receipt Guard, & Community `--report` (`scripts/run-radeon-regression-suite.sh`, `scripts/check-regression-receipt.py`, `ci/rx7800xt-regression-baseline.json`, `scripts/setup-radeon-env.sh`, `scripts/package-prebuilt-bundle.sh`)**:
  - Expanded 1-command regression runner to **17 gates** (`4` `--offline` / `11` `--quick` / `17` `--full`, `17/17 PASS` in `369 s` on RX 7800 XT with `--check-baseline`), added `./isaac-sim.compatibility_check.sh --report` Markdown generator, tier-aware multi-gen `ISAAC_RADEON_PT_RENDER_SCALE` auto-tuning (`RDNA2`/`3`/`3.5`/`4`), prebuilt manifest provenance fields, and archived 23 legacy one-shot probes to `scripts/legacy/`.

### Fixed
- **Rendering, Shader, Upscaling, & OIDN Visual Defects (`shaders/radeon-pathtracer*.comp`, `plugins/hdRadeonPathTracer/radeon_pathtracer_vk.hpp`, `oidn_denoiser.hpp`, `hdRadeonPathTracer.cpp`)**:
  - **Batched Multi-View Scaled Tile Seam Bleed & `FXAA=0` Bypass (`radeon-pathtracer-aa.comp`)**: clamped 16-tap Catmull-Rom + 5-tap RCAS taps strictly to each view's trace-resolution tile bounds (`tileCols`/`tileRows`) and executed clean bicubic upscale when `enableAa == 0` at `render_scale < 1.0` (visually & numerically verified zero cross-tile bleed on 2×2 0.67-scaled atlas with both `FXAA=1` and `FXAA=0`).
  - **OIDN Trace-Resolution Buffer Size, Scratch Allocation, & Reallocation Thrash (`oidn_denoiser.hpp`, `radeon_pathtracer_vk.hpp`)**: ran OIDN at trace resolution (`width_×height_`) using dedicated reusable staging scratch with NaN/Inf sanitization, fixing scaled OIDN corruption (`1080p @ 0.67` glass refraction & chrome reflections visually verified clean) and avoiding per-frame render-target thrashing.
  - **End-to-End NaN/Inf Radiance Sanitization (`radeon-pathtracer.comp`, `radeon-pathtracer-denoise.comp`, `radeon-pathtracer-aa.comp`, `radeon-pathtracer-restir-gi.comp`)**: added `sanitizeRadiance()` guards across all 4 shader stages plus `max(0.0)` albedo/emission clamping so singular grazing BRDF/PDF edge cases cannot poison SVGF temporal history or produce black-square NaN blooms.
  - **ReSTIR-GI Spatial Moment Update (`radeon-pathtracer-restir-gi.comp`)**: fixed first-moment accumulation (`float newM1 = max(mom.x + dl, 0.0);`), preventing biased variance inflation in dark/indirect regions.
  - **External-Memory Trace vs Output AOV Sizing, Semantic LUT OOB, C ABI Bounds, & Null-Index Refit (`radeon_pathtracer_vk.hpp`, `radeon_pathtracer_capi.cpp`, `hdRadeonPathTracer.cpp`, `compat/radeon_replicator_annotators.py`, `compat/isaaclab_radeon_renderer.py`)**: reported exact trace-vs-output AOV dimensions, guarded semantic LUT against negative/OOB prim IDs, fail-closed C ABI render/atlas bounds (`<= 16384`), guarded null-index BLAS refit, and cloned mapped external-memory tensors on GPU before host readback.
  - **Thread-Safe Multi-Prototype `UsdGeom.PointInstancer` & In-Place TLAS (`hdRadeonPathTracer.cpp`, `radeon_pathtracer_vk.hpp`)**: eliminated TBB worker-thread `VtArray::_DetachIfNotUnique()` SIGSEGV, added `VtQuathArray`/`VtQuatfArray`/`VtQuatdArray` + nested parent instancer composition, and eliminated per-update TLAS buffer reallocations (`0.219 ms` median, `0.0 MB` VRAM delta across 200 updates).
  - **Docker Overlay & Ubuntu PathTracer Build Include Paths (`docker/Dockerfile.isaac-radeon-overlay`, `scripts/build-ubuntu-pathtracer-docker.sh`)**: added `-Icompat` / `-v "$ROOT/compat:/src/compat:ro"` so containerized builds resolve `radeon_trace.h` and `radeon_env.hpp` cleanly.

## [0.7.11] - 2026-12-20

Patch release delivering hardware CUDA Graph replay across Isaac Lab v3.0.0 (**11.61×** speedup via ZLUDA Patch `0012` fixing ROCm HIP's `AUTO_FREE_ON_LAUNCH` async UAF race; **302,811 steps/s** at 8,192 envs on RX 7800 XT), a standalone zero-USD / zero-Kit Isaac Lab v3.0.0 **`RadeonPathTracerRenderer`** backend (`libradeon_pathtracer_engine.so` + zero-copy Vulkan → HIP → PyTorch AOVs), **`HdRadeonPathTracer v7.2`** (Bitterli Eq. 49 ReSTIR-GI Spatial Reuse, MaterialX multi-hop node graphs, Multi-UV `st0`/`st1`, `<UDIM>` multi-tile textures, double-buffered ping-pong zero-copy 1080p pipeline, OIDN 2.5.1 determinism guard, and global Hydra `simpleLight` leak fix), multi-camera zero-copy Vision-RL + 16-env PhysX 5 GPU complex-mesh RL probes, and upstream `vosen/ZLUDA` PRs `#720` / `#721` + staged `0009`.

### Added
- **ZLUDA Upstream Patch `0012` — Hardware CUDA Graph `AUTO_FREE_ON_LAUNCH` Race Guard & Default CUDA Graph ON in Isaac Lab (`compat/zluda-upstream-patches/0012-zluda-guard-graph-auto-free-on-launch-race.patch`, `compat/isaaclab-radeon-site/sitecustomize.py`, `scripts/run-isaaclab-radeon.sh`)**:
  - Root-caused MuJoCo-Warp / Warp CUDA Graph replay GPU page faults (`0xfee30000`) to an asynchronous use-after-free race in ROCm HIP's `hipGraphInstantiateFlagAutoFreeOnLaunch` (`flag 0x1`), where launch `N+1` unmapped in-graph `MemAllocNode` VRAM pages while launch `N` kernels were still executing on the stream.
  - Inspects `hipGraphGetNodes` at instantiation: strips `AUTO_FREE_ON_LAUNCH` with zero runtime sync overhead when all `MemAllocNode` allocations are already paired with `MemFreeNode` nodes inside the graph (matching Warp's transient scratch graph structure), and synchronizes before relaunch only when unpaired allocations or child graphs exist (`ZLUDA_PATCH_SERIES_VERIFY=PASS count=12 whitespace_clean=true byte_exact_with_monolith=true`).
  - Transparently sets `m.opt.graph_conditional = False` in `mujoco_warp._src.io.put_model` via `sitecustomize.py`, enabling hardware `use_cuda_graph=true` by default across unmodified Isaac Lab v3.0.0 tasks, and adds `pytetwild[all]>=0.3.0,<0.4` to `--bootstrap` for volumetric deformable tasks.
  - **Live RX 7800 XT Hardware CUDA Graph ON Matrix (9/9 PASS, 0 GPU faults, `vram_delta_mb=0.0`)**:
    - `Isaac-Cartpole-Direct` 256 envs × 300 steps: `2,693.4` → **`31,265.6 env-steps/s` (`11.61×` speedup)**.
    - `Isaac-Cartpole-Direct` **8,192 envs**: **`302,811 steps/s`** (15 PPO iters, `17 s`); **4,096 envs**: **`221,560 steps/s`**.
    - `Isaac-Reorient-Cube-Shadow-Direct` (24-DoF Shadow Hand, 256 envs): **`8,696 steps/s`**; `Isaac-Reach-Franka` (256 envs): **`6,529 steps/s`**; `Isaac-Velocity-Rough-UnitreeGo2` (256 envs): **`6,132 steps/s`**; `Isaac-Velocity-Rough-AnymalD` (256 envs): **`5,401 steps/s`**; `Isaac-Velocity-Flat-G1` (256 envs): **`4,485 steps/s`**.
    - Coupled MuJoCo-Warp + VBD Deformables (16 envs): `Isaac-Lift-Soft-Franka` **`276 steps/s`**, `Isaac-Lift-Cable-Franka` **`181 steps/s`**, `Isaac-Lift-Cloth-Franka` **`138 steps/s`**.
- **Kitless Isaac Lab v3.0.0 Native `RadeonPathTracerRenderer` Backend (`plugins/hdRadeonPathTracer/radeon_pathtracer_capi.cpp`, `compat/isaaclab_radeon_renderer.py`, `scripts/probe-isaaclab-radeon-pathtracer-renderer.py`)**:
  - Built standalone zero-OpenUSD / zero-Kit Vulkan RT C ABI library `libradeon_pathtracer_engine.so` (only `libvulkan.so.1`, `libstdc++`, `libm`, `libgcc_s`, `libc`, zero RPATH; bundled in both Arch ROCm 7 and Ubuntu 24.04 ROCm 6.4 prebuilt tarballs).
  - Implemented `RadeonPathTracerRendererCfg` & `RadeonPathTracerRenderer` (`isaaclab.renderers.BaseRenderer`, `launcher_type = None`, opt-in via `ISAAC_RADEON_RENDERER=pathtracer` and `--verify-pathtracer`) with 1:1 `NewtonBackend.model` geometry extraction, BLAS deduplication, zero-BLAS-rebuild `rpt_update_transforms` TLAS sync, and zero-copy `VK_KHR_external_memory_fd` → ROCm HIP → `torch.Tensor` (`cuda:0`) AOV export (`rgb`, `rgba`, `rgb_hdr`, `albedo`, `depth`, `distance_to_camera`, `distance_to_image_plane`, `normals`, `instance_id_segmentation_fast`).
  - **Live RX 7800 XT Verification (`10/10 PASS`)**: unmodified `Isaac-Cartpole-Camera-Direct` (4 envs, `160×160`, CUDA Graph ON) renders in **`0.257 ms` GPU** (`62.6 env-steps/s`, `blas_builds: 1→1`, `tlas_updates: 21`); `384×384` 8-SPP + SVGF 5-AOV showcase renders in **`2.355 ms` GPU** (`docs/assets/isaaclab-radeon-pathtracer-renderer-rx7800xt.png`).
- **`HdRadeonPathTracer v7.1` & `v7.2` — ReSTIR-GI Spatial Reuse, MaterialX Multi-Hop Node Graphs, Multi-UV (`st0`/`st1`), `<UDIM>` Multi-Tile Textures, & 1080p Ping-Pong Pipeline (`plugins/hdRadeonPathTracer/`, `shaders/`, `scripts/probe-radeon-pathtracer-restir-gi-spatial.py`, `scripts/probe-radeon-pathtracer-v72-materialx-udim-1080p.py`)**:
  - Added Pass 1.5 ReSTIR-GI Spatial Reuse (`shaders/radeon-pathtracer-restir-gi.comp`, 64-byte GI reservoirs, Bitterli 2022 Eq. 49 Pairwise MIS, exact geometric solid-angle Jacobian `computeJacobian`, `K=6` golden-angle spiral neighbors, `GL_EXT_ray_query` opaque visibility, G-buffer normal/depth/plane rejection, `ISAAC_RADEON_PT_RESTIR_GI_SPATIAL=0` opt-out). **Live RX 7800 XT 8/8 PASS** (Denoiser OFF, 640×360 indirect cove + 6 cm thin-wall barrier): energy ratio `1.018`, HF noise `-71.4%` vs MC (`19.938` vs `69.733`), PSNR **`+9.45 dB`** vs MC / **`+6.53 dB`** vs temporal-only, `+0.16 ms` overhead, **`0.0` light leakage**.
  - Added MaterialX multi-hop node-graph evaluation (`ND_standard_surface_surfaceshader`, `ND_open_pbr_surface_surfaceshader`, `ND_tiledimage`, `ND_place2d`, `ND_texcoord`, `ND_normalmap`, `ND_separate*`, `ND_multiply*`, `ND_mix*`), secondary UV channel `uvs1[]` (Binding 34: `st1`/`uv1`/`map2`), and `<UDIM>` tile table `udimTiles[]` (Binding 35: tiles `1001..1099`).
  - Eliminated **265.5 MB/frame** (`531 MB/frame` DRAM R+W at 1080p) of redundant per-frame `vkCmdCopyBuffer` history copies via double-buffered ping-pong descriptor sets (`descriptorSets_[2]`, `giSpatialSets_[2]`, `denoiseSets_[4]`) and channel-gated A-Trous denoising.
  - **Live RX 7800 XT v7.2 Verification (`8/8 PASS`)**: MaterialX multi-hop + Multi-UV + `<UDIM>` 4-tile cards visually and numerically verified (`docs/assets/radeon-pathtracer-v72-materialx-udim-rx7800xt.png`); 1920×1080 12-light + glass + moving cube hits **`25.02 ms` (`580.1 MRays/s`, `40.0 FPS` GPU)** at 2 SPP and **`36.98 ms` (`785.1 MRays/s`, `27.0 FPS` GPU)** at 4 SPP with `0` BLAS rebuilds (`tlasOnlyUpdates=47`).
- **Multi-Camera Zero-Copy Vision-RL Bridge & 16-Env PhysX 5 GPU Complex-Mesh Manipulation RL (`compat/radeon_pathtracer_tensor_bridge.py`, `scripts/probe-radeon-pathtracer-multicam-zerocopy-rl.py`, `scripts/probe-physx-mesh-manipulation-rl.py`)**:
  - Reusable Vulkan→HIP→PyTorch zero-copy AOV bridge verified across 4 cameras × 5 AOVs (`5/5 zero_copy_ptr_match=true`, `0.265 s`, PyTorch ROCm 7-DoF CNN loss `0.002962 → 0.000560`).
  - 16-env GPU PhysX 5 `convexDecomposition` torus × concave `triangleMesh` tray RL verified at **`1,740.3 env-steps/s`** (reward `-0.4716 → -0.2047`, goal distance `0.3768 m → 0.053 m`, zero PhysX faults).
- **Upstream `vosen/ZLUDA` `master` PR Submissions & Triage (`compat/zluda-upstream-master-prs/0007`–`0009`, `docs/ZLUDA_UPSTREAM_PATCHES.md`)**:
  - Audited all local patches against `vosen/ZLUDA` `master` (`e9959ef`), opened **`vosen/ZLUDA#720`** (`cuLaunchHostFunc` + `cuMemcpy{2D,3D}Async_v2`) and **`vosen/ZLUDA#721`** (`cuMipmappedArray*` + HIP external memory interop), and staged RX 7800 XT-tested `0009` (pure HIP external semaphore interop).

### Fixed
- **Global Hydra `simpleLight` Origin Leak Fix (`plugins/hdRadeonPathTracer/hdRadeonPathTracer.cpp`)**:
  - Suppressed Kit's synthetic origin `HdPrimTypeTokens->simpleLight` headlight whenever at least one real stage `UsdLux` light exists (matching Storm shadow shim semantics), eliminating phantom illumination inside dark/walled interiors.
- **OIDN 2.5.1 HIP (`gfx1101`) Determinism Guard & Quality Selector (`plugins/hdRadeonPathTracer/oidn_denoiser.hpp`)**:
  - Isolated RDNA3 `gfx1101` (`ck_conv_wmma.cpp`) nondeterministic HIP corruption (`maxDiff = 0.17..3.98`) vs clean RDNA2 `gfx1036` (`maxDiff = 0.0205`), adding a 2-run determinism + accuracy self-test (`maxDiff < 0.05 && maxRunDelta < 1e-3`) plus `ISAAC_RADEON_OIDN_QUALITY=fast|balanced|high` (`9800X3D` AVX-512 @ 1080p: `fast = 161.7 ms`, `high = 280.9 ms`).
- **ZLUDA Patch Series Strict Whitespace Verification (`scripts/verify-zluda-upstream-patch-series.sh`, `compat/zluda-upstream-patches/0002-*`)**:
  - Cleaned trailing blank-line noise in Patch `0002` and enforced `git apply --whitespace=error` in the series verifier.

## [0.7.10] - 2026-12-19

Patch release delivering full PhysX 5 GPU mesh-to-mesh collision stability under ZLUDA (fixing LLVM 21 `noundef`/`poison` UB miscompilation on PTX `.reg` allocas), ZLUDA CUDA Graph async memory-node APIs (`0011`), KFD topology HIP dGPU auto-selection for Ryzen+Radeon hosts, Isaac Lab Vision RL (`NewtonWarpRenderer`) live verification, `HdRadeonPathTracer v7` lighting/material/GI parity (Emissive & AO texture maps, Emissive Mesh Light NEE, `UsdLux.CylinderLight`, `UsdLux.PortalLight`, ReSTIR-GI, and 5-AOV Vulkan → HIP / ZLUDA zero-copy external memory export), and live Kit `carb.cudainterop` verification.

### Added
- **ZLUDA Upstream Patch `0010` — PTX Scalar/Vector `.local` Alloca Zero-Initialization & Automatic Cache Invalidation (`compat/zluda-upstream-patches/0010-ptx-zero-initialize-scalar-vector-local-allocas.patch`)**:
  - Zero-initializes scalar and vector `StateSpace::Local` allocas (converted from PTX `.reg` declarations by `insert_explicit_load_store`) in `ptx/src/pass/llvm/emit.rs` and bumps ZLUDA's SQLite cache `compiler_version` to `"builtin-regzero"` so stale pre-fix ELF entries auto-invalidate.
  - Root-causes and eliminates the LLVM 21 `noundef` + `poison` UB misoptimization where PhysX warp-cooperative guards (`if (lane < 4) val = ptr[lane]; shfl.sync(val, ...)`) were deleted, fixing page faults and contact-buffer overflows across all 5 GPU PhysX mesh-to-mesh collision combinations.
  - **Live RX 7800 XT Verification (`scripts/probe-zluda-physx-mesh-collisions.py`)**: **5/5 PASS** (`convexHull_vs_trimesh`, `convexDecomp_vs_convexDecomp`, `convexDecomp_vs_trimesh`, `sdf_dyn_vs_static`, `sdf_dyn_vs_dyn`) with `0` page faults and `0` contact buffer overflows, plus non-regression PASS on `scripts/probe-zluda-physx-convex-and-particles.py`.
- **ZLUDA Upstream Patch `0011` — CUDA Graph MemAlloc/MemFree Node Inspection & Capture Dependencies (`compat/zluda-upstream-patches/0011-zluda-wire-graph-mem-alloc-free-nodes-and-capture-de.patch`)**:
  - Wires `cuGraphMemAllocNodeGetParams`, `cuGraphMemFreeNodeGetParams`, and `cuStreamUpdateCaptureDependencies{,_ptsz}` to ROCm HIP (`hipGraphMemAllocNodeGetParams` / `hipGraphMemFreeNodeGetParams` / `hipStreamUpdateCaptureDependencies`), completing 11 atomic upstream patches verified byte-exact (`ZLUDA_PATCH_SERIES_VERIFY=PASS count=11`).
- **KFD Topology HIP dGPU Auto-Selection & Isaac Lab Vision RL Verification (`scripts/common-env.sh`, `scripts/radeon-compat-env.sh`, `scripts/run-isaaclab-radeon.sh`, `scripts/probe-isaaclab-vision-and-graph.py`)**:
  - Replaced hardcoded `HIP_VISIBLE_DEVICES=0` with KFD topology detection (`isaac_radeon_detect_hip_dgpu_index`) so discrete Radeon GPUs are selected automatically even on Ryzen+Radeon APU+dGPU hosts where the iGPU enumerates first.
  - Verified Isaac Lab `Isaac-Cartpole-Camera-Direct` (`NewtonWarpRenderer` + `CNNModel` PPO) end-to-end on RX 7800 XT (**13.0 s**, **585 steps/s**, finite responsive RGB/depth tensor `shape=[4, 6, 96, 96]`, `motion_delta_mean=0.007273`), plus standard `wp.ScopedCapture` & `torch.cuda.CUDAGraph` hardware capture/replay and `m.opt.graph_conditional=False` fallback for MuJoCo-Warp.
- **`HdRadeonPathTracer v7` Lighting, Material, GI, & Zero-Copy AOV Export (`plugins/hdRadeonPathTracer/`, `shaders/radeon-pathtracer.comp`, `scripts/probe-radeon-pathtracer-v7-features.py`)**:
  - Extended `GpuMaterialData` (320 → 352 bytes) with `extraTexIds` & `extraParams` for `UsdPreviewSurface` / MaterialX **Emissive texture maps** and **Ambient Occlusion (`occlusion`) texture maps**.
  - Added **Emissive Mesh Light NEE** (auto-extracting up to 128 highest-power emissive mesh triangles with area-weighted CDF & indirect MIS), analytical **`UsdLux.CylinderLight`** intersection + visible-half-cylinder NEE, **`UsdLux.PortalLight`** (`portalLight` / `pluginLight`) sky-dome importance sampling, and **ReSTIR-GI** (32-byte/pixel spatiotemporal 1-bounce indirect diffuse reservoirs, bindings 32–33, `ISAAC_RADEON_PT_RESTIR_GI`).
  - Exported all 5 GPU AOVs (`color`, `depth`, `normal`, `albedo`, `ids`) via `VK_KHR_external_memory_fd` (`hdRadeonPathTracerExportAovFd`) for zero-copy Vulkan → ROCm HIP (`hipImportExternalMemory`) and Vulkan → ZLUDA CUDA Driver API (`cuImportExternalMemory`) consumption.
  - **Live RX 7800 XT Verification (`scripts/probe-radeon-pathtracer-v7-features.py`)**: **7/7 PASS** (`emissive_texture`: `231.12` vs `9.57`, `ao_texture`: `141.57` vs `35.73`, `mesh_light_nee`: `225.18` warm with 0 USD lights, `cylinder_light`: `148.85` cyan, `portal_light`: `165.46`, `restir_gi`: indirect red bounce `+21.23` with 0 direct/sky light, `vulkan_hip_zero_copy_aovs`: **5/5 AOVs** imported live into HIP VRAM), plus **live Kit `carb.cudainterop` + ZLUDA `cuImportExternalMemory` / `cuDeviceGetUuid` (`00000000030000000000000000000000`)** reading `536,676` live rendered bytes straight from Vulkan VRAM with `0` errors.

### Fixed
- **OIDN 2.5.x HIP Safety on RDNA3 / Isaac Sim (`plugins/hdRadeonPathTracer/oidn_denoiser.hpp`)**:
  - Root-caused both standalone OIDN 2.5.1 HIP numerical corruption on `gfx1101` (`maxDiff = 1.322` on constant `0.5` grey) and in-process ROCm 7.1 vs 7.17 `libhsa-runtime64.so` ABI collision when `libOpenImageDenoise_device_hip.so` is dlopened inside Isaac Sim. Defaulted OIDN to the safe AVX-512 CPU backend (zero HIP plugin load) while preserving discrete-Radeon physical device enumeration + 64×64 numerical self-test + CPU fallback behind explicit opt-in `ISAAC_RADEON_OIDN_BACKEND=hip`.
- **`UsdLux.DomeLight` Zero-Intensity Dark Stage Clamping (`plugins/hdRadeonPathTracer/hdRadeonPathTracer.cpp`)**:
  - Fixed `domeScale` clamping `intensity = 0.0` up to `0.1f`, allowing indoor/night/GI-only scenes with an explicit `intensity=0` `DomeLight` to render truly black sky instead of ambient blue tint.

## [0.7.9] - 2026-12-18

Patch release eliminating remaining 2-SPP specular/refraction speckle and texture-shimmer artifacts in `HdRadeonPathTracer v5.2`: world-space accumulated ray-cone mip LOD, Toksvig normal-map specular AA, secondary clearcoat lobe-splitting suppression, and variance-adaptive mirror/glass SVGF denoising.

### Fixed
- **World-Space Accumulated Ray-Cone Mip LOD & Toksvig Specular AA (`shaders/radeon-pathtracer.comp`)**:
  - Transformed triangle edges `e1, e2` by `modelMat` for exact world-space `triWorldArea` on scaled USD meshes and tracked accumulated `totalRayDist` across reflection/refraction bounces (fixing MIP-0 texture & normal-map aliasing sparkles inside chrome reflections and glass refractions).
  - Added normal-map mip anti-aliasing (`+0.35` LOD bias, distance bump attenuation, and Toksvig-style roughness widening) to eliminate moiré / shimmer on fine weaves (carbon fiber, brushed metal).
  - Disabled noisy stochastic clearcoat lobe splitting on secondary bounces at low SPP (`bounce > 0 && spp <= 4`) and tuned specular temporal anti-ghosting thresholds so moving chrome & glass surfaces accumulate smoothly instead of self-flushing.
- **Variance-Adaptive Specular & Glass SVGF Denoising (`shaders/radeon-pathtracer-denoise.comp`)**:
  - Replaced rigid step-1-only mirror filtering with variance-guided adaptive filtering up to `step = 4` (`runFilter = (step == 1) || (filteredStd > 0.08)`): crisp sky reflections (`filteredStd < 0.05`) remain razor-sharp while noisy indirect floor reflections & glass refractions smooth cleanly with zero speckles.
  - **Live RX 7800 XT 720p Verification**: 2-SPP animated robotics lab **`43.43 FPS` (`23.02 ms/frame`)** with speckle-free chrome/glass & silky carbon-fiber weave; 128-SPP + OIDN showcase **`0.883 s` (`55.21 ms/pass`)**, `0` OpenGL errors.

## [0.7.8] - 2026-12-18

Patch release delivering `HdRadeonPathTracer v5.1` visual polish: dedicated post-tonemap FXAA 3.11 Quality compute anti-aliasing (`radeon-pathtracer-aa.comp`), silhouette G-buffer sky-depth averaging fix, physically accurate glass reflection & path-space SDS firefly regularization, and responsive specular/glass temporal reprojection.

### Added
- **Post-Tonemap FXAA 3.11 Quality Edge Anti-Aliasing (`shaders/radeon-pathtracer-aa.comp`, `plugins/hdRadeonPathTracer/`)**:
  - Added a dedicated ~0.15 ms Vulkan compute FXAA 3.11 pass (perceptual sRGB contrast detection + 12-step bidirectional edge-span search → linear `Float16Vec4` output, `ISAAC_RADEON_PT_FXAA=0` opt-out) active on interactive frames (`< 64 SPP`), eliminating jagged staircase artifacts on cube corners, warehouse racks, robot silhouettes, and thin geometry.
  - Bundled `radeon-pathtracer-aa.comp.spv` across `CMakeLists.txt`, `scripts/ensure-hd-radeon-pathtracer.sh`, `scripts/build-ubuntu-pathtracer-docker.sh`, and `scripts/package-prebuilt-bundle.sh` for both Arch ROCm 7 and Ubuntu 24.04 ROCm 6.4 prebuilt bundles.

### Fixed
- **Glass Reflections, Chrome Indirect Fireflies, & Silhouette G-Buffer Depth (`shaders/radeon-pathtracer.comp`, `shaders/radeon-pathtracer-denoise.comp`)**:
  - Removed the coarse geometry-hit grey approximation in Split-Fresnel glass reflection: sky/HDRI reflections remain exact Split-Fresnel while geometry reflections fall through to stratified full multi-bounce Fresnel shading.
  - Enabled adaptive temporal reprojection with strict anti-ghosting on smooth mirrors/glass (`roughness < 0.15`, `maxHist = 4.5–8.0`), added path-space roughness regularization + post-rough-surface indirect SDS firefly clamping, and lifted destructive `kClip = 1.5` mirror clipping (`kClip = 3.2`, step-1-only tight polish).
  - Fixed silhouette G-buffer averaging so object-against-sky edge pixels average normals/depth strictly over geometry-hit samples (`primaryHitCount`) instead of blending valid depth with the `1e5` sky sentinel.
  - **Live RX 7800 XT 720p Verification**: 2-SPP animated robotics lab hit **`47.87 FPS` (`20.89 ms/frame`)**; 24-light animated warehouse hit **`40.67 FPS` (`24.59 ms/frame`, `floor_hf_noise = 0.253`, `conv_fps = 554.6 FPS`)** with crisp anti-aliased edges and natural glass optics (`0` OpenGL errors).

## [0.7.7] - 2026-12-18

Patch release delivering `HdRadeonPathTracer v5`: Vulkan ↔ OpenGL zero-copy `HdRenderBuffer::GetResource()` (`VK_KHR_external_memory_fd` + `GL_EXT_memory_object_fd` PBO → `HgiGL` GPU texture), lazy on-demand AOV staging allocation (`0.61 GB` idle 720p VRAM), zero-copy transform-only Hydra scene sync, exact per-instance object motion vectors (`prevModelRow0..2`), and unbiased spatiotemporal ReSTIR-DI for multi-light scenes.

### Added
- **Vulkan ↔ OpenGL Zero-Copy `HdRenderBuffer::GetResource()` (`plugins/hdRadeonPathTracer/radeon_pathtracer_vk.hpp`, `hdRadeonPathTracer.cpp`, `CMakeLists.txt`, `scripts/build-ubuntu-pathtracer-docker.sh`)**:
  - Exports `DEVICE_LOCAL` color (`RGBA16F`) and depth (`R32F`) render targets via `VK_KHR_external_memory_fd` (`VkMemoryDedicatedAllocateInfo` + `VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT`), imports once per resize into Mesa RadeonSI via `GL_EXT_memory_object_fd` + `GL_PIXEL_UNPACK_BUFFER` (`glBufferStorageMemEXT`), and updates the `HgiGL` GPU texture 100% GPU-to-GPU in VRAM (bypassing `HdxAovInputTask` CPU readback & `glTexSubImage2D`; lazy `glGetTexImage` fallback on CPU `Map()` preserves `ByteCapture`, OIDN, and all 8 AOVs; `ISAAC_RADEON_PT_ZEROCOPY=0` opt-out).
  - **Live RX 7800 XT 720p Benchmark**: converged viewport jumped from `11.99 ms` (`83.4 FPS`) → **`1.73–1.74 ms` (`575–578 FPS`, 6.9× faster)** with zero OpenGL errors; animated 2-SPP path tracing hit **`12.94 ms` (`77.3 FPS`)** on simple scenes and **`41.49 FPS` (2 SPP) / `47.74 FPS` (1 SPP, `4.16–4.48 ms` GPU render)** on the 7-texture + HDRI robotics showcase even under 77–98% concurrent GPU load.
- **Lazy On-Demand Staging Buffers & Zero-Copy Transform Sync (`plugins/hdRadeonPathTracer/`)**:
  - Converted all 6 CPU readback staging buffers (`stageHalfBuf_`, `stageDepthBuf_`, `stageColorBuf_`, `stageAlbedoBuf_`, `stageNormalBuf_`, `stageIdsBuf_`) to lazy on-demand allocation (`ensureStagingBuf`) and lazy `HdRadeonRenderBuffer` CPU backing — total idle Isaac Sim 6.0.1 + Kit + Hydra + `HdRadeonPathTracer` 720p VRAM delta measured at **`625.9 MB` (`0.61 GB`)** on RX 7800 XT.
  - Eliminated per-frame CPU vertex/normal/UV/index vector deep copies on transform-only animation frames via `hasMatchingLayout()` and in-place `param->meshes` transform updates.
- **Per-Instance Object Motion Vectors (`prevModelRow0..2`) & Spatiotemporal ReSTIR-DI (`shaders/radeon-pathtracer.comp`, `radeon_pathtracer_vk.hpp`, `scripts/probe-radeon-pathtracer-v5-restir.py`)**:
  - Extended `GpuInstanceData` (112 → 160 bytes) with `prevModelRow0..2` and packed `prevCamPos` into `GpuCameraParams` padding for exact previous-frame world-space reprojection & depth validation on moving robots and rotating props (eliminating ghosting on animated diffuse/textured surfaces at 1–2 SPP).
  - Added compact 16-byte/pixel `prevReservoirs` / `curReservoirs` SSBO ping-pong and unbiased **ReSTIR-DI** (`evalDirectLightingReSTIR`: 8-candidate power-CDF local RIS + motion-vector temporal reuse + 2-tap `±6 px` spatial neighbor reuse, `ISAAC_RADEON_PT_RESTIR=0` opt-out) for multi-light scenes (`>1` light).
  - **Live RX 7800 XT 24-Light Animated Warehouse A/B (`scripts/probe-radeon-pathtracer-v5-restir.py`, 1280×720)**: raw 2-SPP (`DENOISE=0`) ReSTIR-DI ON vs OFF cut floor high-frequency noise by **21.3%** (`5.921` vs `7.521`) while running **8.0% faster** (`36.54` vs `33.84 FPS`, exact energy parity `mean_luma=131.57` vs `130.13`); denoised 2-SPP floor noise dropped to **`0.325`** with `577.3 FPS` converged viewport (`docs/assets/radeon-pathtracer-v5-warehouse-24lights-2spp.png`).
- **SVGF Albedo-Demodulated 5-Pass Tangent-Plane Denoiser, Unfrozen Motion RNG/TAA, & Split-Fresnel Glass (`shaders/radeon-pathtracer*.comp`, `radeon_pathtracer_vk.hpp`)**:
  - Fixed frozen RNG seed and R2 subpixel TAA jitter on motion frames (`frameIdx == 0`) by packing monotonic `totalFrameCounter_` into `uCam.dims.z` — every moving frame now receives independent samples, fresh ReSTIR-DI candidates, and genuine temporal anti-aliasing.
  - Upgraded `radeon-pathtracer-denoise.comp` to full **NRD/SVGF-style Albedo Demodulation & Remodulation** across **5 A-Trous passes (`step = 1, 2, 4, 8, 16`, 65×65 px support)** with exact **screen-space tangent-plane depth edge-stopping** — eliminating low-frequency wall/floor blotches while preserving 100% native-pixel texture sharpness on carbon fiber and floor tiles.
  - Added deterministic **Split-Fresnel** primary glass evaluation (`bounce == 0`) and tighter mirror firefly suppression (`kClip = 1.5`), dramatically cleaning up 1–2 SPP glass and chrome surfaces.
  - **Live RX 7800 XT 720p Benchmark**: converged viewport **`1.70 ms` (`588.1 FPS`, 7.1× faster than CPU fallback)**; animated 7-texture + HDRI robotics showcase **`44.00 FPS` (`22.73 ms/frame`)** at 2 SPP and **`47.74 FPS`** (`4.16–4.48 ms` GPU render) at 1 SPP; simple animated cube **`77.3 FPS` (`12.94 ms`)**; idle 720p VRAM delta **`625.9 MB` (`0.61 GB`)**.
- **Community & Prebuilt Packaging**:
  - Enabled **GitHub Discussions** on `nekomario28/isaac-radeon-bridge` for RDNA2/RDNA3/RDNA3.5/RDNA4 community reports and Q&A.
  - Refreshed portable zero-RPATH `libhdRadeonPathTracer.so` in both Arch ROCm 7 and Ubuntu 24.04 ROCm 6.4 (`glibc 2.39`) release bundles.

## [0.7.6] - 2026-12-17

Patch release delivering `HdRadeonPathTracer v4` rendering & VRAM upgrades (SVGF-lite temporal reprojection + variance-guided A-Trous denoising, hardware bindless `VkImage` `sampler2D` textures with 4× VRAM reduction, power-weighted 512-light CDF NEE, Orthographic camera & physical thin-lens DoF, `HdBasisCurves` & `HdPoints` primitives, zero-scratch direct render-buffer readback), portable zero-RPATH `libhdRadeonPathTracer.so` bundled in **both** Arch ROCm 7 and Ubuntu 24.04 ROCm 6.4 prebuilts, and expanded transparent sensor / `omni.replicator.core` hooks.

### Added
- **`HdRadeonPathTracer v4` Engine & Shader Upgrades (`plugins/hdRadeonPathTracer/`, `shaders/radeon-pathtracer*.comp`)**:
  - **SVGF-lite Temporal Reprojection & Variance-Guided A-Trous Denoiser**: added 2×2 geometric-consistent temporal reprojection (`prevViewProj`, `prevAccum`, `prevGbufNormalDepth`, `prevIds`, `moments`) with responsive anti-ghosting luma clamping and 3×3 Gaussian-filtered temporal variance guiding edge-stopping `sigmaL` (`ISAAC_RADEON_PT_TEMPORAL=0` opt-out). Automatically preserves history across camera orbits and transform-only animations while invalidating on material/light/topology edits.
  - **Hardware Compressed Bindless `VkImage` `sampler2D[512]` (`GL_EXT_nonuniform_qualifier`)**: replaced uncompressed `vec4` float32 SSBO texture storage with hardware `VkImage` textures (`VK_FORMAT_R8G8B8A8_SRGB` / `VK_FORMAT_R8G8B8A8_UNORM` = **4× lower VRAM**, `VK_FORMAT_R16G16B16A16_SFLOAT` for HDRI = **2× lower VRAM**) and single-instruction hardware TMU `textureLod(...)` trilinear mipmap sampling.
  - **Power-Weighted Multi-Light CDF NEE**: raised light limit from `64` to **`512`** and added O(4) stratified binary-search power-weighted importance sampling (`LightCdfBuf`) with exact MIS when scenes contain >8 lights (retaining zero-variance all-lights evaluation for ≤8 lights).
  - **Orthographic Camera & Physical Thin-Lens Depth of Field (DoF)**: reads OpenUSD `HdCamera` `GetProjection()`, `GetFStop()`, `GetFocalLength()`, and `GetFocusDistance()` for exact orthographic ray footprints and Shirley-Chiu concentric-disk thin-lens bokeh.
  - **`HdBasisCurves` & `HdPoints` Hydra Rprims**: added `HdRadeonBasisCurves` (linear & cubic Catmull-Rom parallel-transport circular tubes for cables/wires/trajectories) and `HdRadeonPoints` (smooth-normal octahedra for LiDAR/MPM/PBD point clouds).
  - **Readback & VRAM Path Optimization**: moved `outDepthBuf_` to `DEVICE_LOCAL` + staging copy (eliminating PCIe write-combining stalls) and added direct `HdRadeonRenderBuffer::RawDataForFormat()` writes (eliminating redundant per-frame scratch `memcpy` passes).
  - **Live RX 7800 XT Verification (`scripts/probe-radeon-pathtracer-v4-features.py`)**: `RADEON_PATHTRACER_V4_PROBE`: `v4_features_pass=true` (all 7 features live in 5.67 s; `orbit_svgf` `red_curve_px=28,485`, `green_points_px=8,120`, `dof_mean_abs_delta=47.899`, `ortho_mean_abs_delta=54.782`); `probe-radeon-pathtracer-aovs.py`: 8/8 AOVs PASS with zero-RPATH `.so`.
- **Portable Ubuntu 24.04 `libhdRadeonPathTracer.so` Prebuilt Bundling (`scripts/build-ubuntu-pathtracer-docker.sh`, `scripts/package-prebuilt-bundle.sh`, `plugins/hdRadeonPathTracer/CMakeLists.txt`)**:
  - Added `ISAAC_RADEON_PORTABLE_RPATH` option in `CMakeLists.txt` (zero machine-specific `RUNPATH` in release `.so` binaries) and `scripts/build-ubuntu-pathtracer-docker.sh` + `--pathtracer-plugin-dir` packaging so **both** `arch-rocm7` and `ubuntu24.04-rocm6.4` prebuilts now include `hd_radeon_pathtracer=plugin` out of the box (no 3.1 GiB OpenUSD dev download needed on Ubuntu 24.04).
- **Expanded Transparent Sensor & Replicator Hooks (`compat/python/isaac_radeon_sensors.py`, `compat/python/sitecustomize.py`, `tests/test_radeon_pathtracer_v4_and_sensors.py`)**:
  - Added submodule & legacy import interception for `isaacsim.sensors.camera.camera`, `isaacsim.sensors.rtx.lidar_rtx`, and `omni.isaac.sensor` (`Camera`, `LidarRtx`).
  - Added `RadeonRenderProduct`, `RadeonAnnotatorRegistry`, and opt-in `ISAAC_RADEON_REPLICATOR_COMPAT=1` interception for `omni.replicator.core` (`AnnotatorRegistry`, `create.render_product`, `orchestrator.step`) without shadowing real installed `omni.*` packages.

### Updated
- **Isaac Lab CUDA Graph Root Cause (`docs/ISAACLAB_ON_RADEON.md`)**: documented live RX 7800 XT verification confirming `newton_mjwarp` (`mujoco_warp`) calls `wp.capture_while()` → CUDA 12.4 Conditional Graph Nodes (`wp_cuda_graph_insert_while`, unsupported by ROCm HIP), explaining why standalone Newton runs CUDA Graphs at 1.78M env-steps/s while `newton_mjwarp` uses `use_cuda_graph=false`.

## [0.7.5] - 2026-12-15

Patch release focused on build reliability, shader/C/Python correctness, cross-ROCm compatibility, and upstream `vosen/ZLUDA` PR synchronization.

### Fixed
- **Disk-Staged OpenUSD Dev Extraction & Fast Shader Rebuilds (`scripts/bootstrap-usd-dev.sh`, `scripts/ensure-hd-radeon-pathtracer.sh`)**:
  - Staged Packman's ~3.1 GiB OpenUSD dev package extraction under `_deps/.packman-tmp.*` instead of RAM-backed `/tmp` (preventing tmpfs out-of-space failures on hosts with small `/tmp`).
  - Decoupled SPIR-V shader compilation from C++ CMake rebuilds and Packman downloads in `ensure-hd-radeon-pathtracer.sh` (shader-only rebuilds now finish in <1 s) and wired shared `isaac_radeon_detect_isaac_root` auto-detection.
- **Path Tracer Shader NaN Guards & Pedantic C Hygiene (`shaders/radeon-pathtracer.comp`, `compat/zluda-radv-uuid-shim.c`)**:
  - Added degenerate half-vector (`length(V + L) < 1e-6`) and tangent-projection (`length(orthoT) < 1e-6`) NaN guards in `evalCookTorranceBRDF` and normal-map orthonormalization; verified live on RX 7800 XT (`probe-radeon-pathtracer-aovs.py`: 8/8 AOVs PASS).
  - Replaced non-ISO `(fn_ptr)dlsym(...)` casts in `compat/zluda-radv-uuid-shim.c` with `memcpy` (`gcc -Wall -Wextra -Wpedantic` builds with zero warnings).
- **Prebuilt Packaging & Cross-ROCm Isaac Lab Bootstrap (`scripts/package-prebuilt-bundle.sh`, `scripts/run-isaaclab-radeon.sh`, `install.sh`)**:
  - Fixed missing `mkdir -p "$STAGE/build/hd-radeon-pathtracer"` in `scripts/package-prebuilt-bundle.sh --from-docker` so Docker-extracted prebuilt bundles reliably include `HdRadeonPathTracer` SPIR-V shaders (`hd_radeon_pathtracer=spirv-only`).
  - Auto-detected host ROCm ABI (`libamdhip64.so.7` → `rocm7.1` vs `libamdhip64.so.6` → `rocm6.4`) in `scripts/run-isaaclab-radeon.sh` instead of hardcoding `rocm7.1` (while preserving `PYTORCH_ROCM_INDEX` / `PYTORCH_ROCM_SPEC` overrides).
  - Fixed truncated `./install.sh --help` output (`sed -n '4,25p'`).
- **Python Static-Analysis & Portability Fixes (`scripts/`, `compat/python/`, `extensions/`, `experiments/`, `tests/`)**:
  - Fixed `UnboundLocalError` (`F823`) in `scripts/probe-cpu-provider-physx-coexist.py` (local `import omni.physx` shadowing global `omni`) and loop-variable closure binding (`B023`) in `scripts/audit-native-sensor-backend.py`.
  - Removed the last hardcoded home path in `scripts/verify-radeon-pathtracer-v3-features.py` (now `TURTLEBOT3_LIME_USD` + `Path.home()`), repaired broken historical links in `CHANGELOG.md`, fixed `0644` permissions on `docs/assets/radeon-pathtracer-mdl-advanced-rx7800xt.png`, and resolved all `ruff` bug-rule and unused-import findings across core modules and tests.

### Updated
- **Upstream `vosen/ZLUDA` PR Queue (`docs/ZLUDA_UPSTREAM_PATCHES.md`)**: recorded [`vosen/ZLUDA#713`](https://github.com/vosen/ZLUDA/pull/713) (PTX `red`) merged upstream and [`vosen/ZLUDA#716`](https://github.com/vosen/ZLUDA/pull/716) (`cuStreamGetId` / `cuStreamGetCtx` / `cuStreamGetDevice` / `cuStreamGetFlags`) submitted.
- **Documentation Indexes (`docs/README.md`, `scripts/README.md`, `docs/HARDWARE_COMPATIBILITY_MATRIX.md`)**: added missing documentation/script entries and synchronized `v0.7.5` validation receipts.

## [0.7.4] - 2026-12-11

Patch release adding in-process native ROCm PyTorch GPU support for unmodified `isaac-python` / `./python.sh` scripts (eliminating `cudaErrorSymbolNotFound` from Isaac Sim 6.0.1's SASS-only `torch 2.11.0+cu128` bundle), one-command `./install.sh` + `./scripts/docker-isaac.sh` onboarding, and synced upstream `vosen/ZLUDA` PR receipts (`#707` merged; `#711`–`#713` submitted).

### Added
- **In-Process Native ROCm PyTorch Overlay for `isaac-python` (`compat/python/sitecustomize.py`, `scripts/radeon-compat-env.sh`, `scripts/setup-radeon-env.sh`, `install.sh`)**:
  - Automatically detects a Python 3.12 native ROCm PyTorch overlay (`_deps/rocm-torch`, `_deps/isaaclab-venv/lib/python3.12/site-packages`, or active `$VIRTUAL_ENV`) and exports `ISAAC_RADEON_ROCM_TORCH_DIR` plus `CUDA_VISIBLE_DEVICES` alongside `HIP_VISIBLE_DEVICES` (opt out via `ISAAC_RADEON_DISABLE_ROCM_TORCH=1`).
  - Preloads system `libdrm.so.2` / `libdrm_amdgpu.so.1` with `RTLD_GLOBAL` before importing ROCm PyTorch (preventing PyTorch's bundled `libdrm_amdgpu.so` from shadowing Mesa RADV Vulkan) and pre-imports ROCm `torch` before `SimulationApp.__init__` starts Kit (`omni.isaac.ml_archive`).
  - Live RX 7800 XT verification: unmodified `./python.sh` runs bare `torch.randn(..., device="cuda")`, `SimulationApp`-first + `nn.Sequential` + `backward()` + `Adam.step()` + `wp.from_torch()` zero-copy + PhysX 5 GPU `World(backend="torch", device="cuda:0")` + `HdRadeonPathTracer`, and `torch`-first + `SimulationApp` all in one process with zero errors.
  - Added `./scripts/setup-radeon-env.sh --install-rocm-torch`, `./install.sh --with-rocm-torch`, and `--doctor` `rocm_torch_overlay` reporting.
- **One-Command Installer & Docker Wrapper (`install.sh`, `scripts/docker-isaac.sh`, `docker/compose.yml`)**:
  - Added `./install.sh` to check missing host deps, bootstrap prebuilt/native runtimes, install `~/.local/bin` official CLI shims, and wire reversible in-place `~/isaacsim` drop-in wrappers (`*.nvidia-orig` backup, `--uninstall` restoration) with custom `ISAAC_ROOT` auto-detection.
  - Added `./scripts/docker-isaac.sh` thin wrapper auto-forwarding `/dev/dri`, `/dev/kfd`, caches, X11 display, and `$PWD -> /workspace`.

### Updated
- **Upstream `vosen/ZLUDA` PR Queue (`compat/zluda-upstream-master-prs/`, `docs/ZLUDA_UPSTREAM_PATCHES.md`)**: recorded [`vosen/ZLUDA#707`](https://github.com/vosen/ZLUDA/pull/707) merged (`f483e62` / `v7-preview.23`), rebased remaining patches onto `f483e62`, and submitted [`#711`](https://github.com/vosen/ZLUDA/pull/711) (CUDA Graph APIs with explicit `CUgraphNodeType` mapping), [`#712`](https://github.com/vosen/ZLUDA/pull/712) (`FatbinFileHeader::sm_version` sorting), and [`#713`](https://github.com/vosen/ZLUDA/pull/713) (PTX `red` atomic reduction).
- **Documentation & Guides (`README.md`, `docs/INSTALL_AND_TROUBLESHOOTING.md`, `docs/HARDWARE_COMPATIBILITY_MATRIX.md`, `CONTRIBUTING.md`)**: synchronized Quick Start, badges, Isaac Sim 6.0.1 install options, ROCm PyTorch troubleshooting, and hardware matrix receipts.

## [0.7.3] - 2026-12-09

Patch release eliminating secondary Ryzen iGPU (`device 1`) multi-GPU error noise in unmodified `SimulationApp` Python scripts on dGPU+iGPU Linux hosts.

### Fixed
- **Single-GPU Default for Unmodified `SimulationApp` Scripts (`compat/python/sitecustomize.py`, `scripts/radeon-compat-env.sh`, `tests/test_official_compat.py`)**:
  - Added an opt-in post-import loader wrapper (`ISAAC_RADEON_SINGLE_GPU_DEFAULT=1`, auto-exported by `radeon-compat-env.sh`) that defaults `SimulationApp.DEFAULT_LAUNCHER_CONFIG["multi_gpu"] = False` across `simulation_app.simulation_app`, `isaacsim.simulation_app.simulation_app`, and `omni.isaac.kit.simulation_app`.
  - Preserves explicit user `SimulationApp({"multi_gpu": True})` and `ISAAC_RADEON_ALLOW_MULTI_GPU=1` opt-out while leaving default Python outside project launchers untouched.
  - Live RX 7800 XT + Ryzen 7 9800X3D iGPU verification: unmodified `./python.sh` and `./isaac-sim.sh --headless` both run with **0** `No CUDA device found for graphics device 1`, **0** `CUDA error 101`, **0** `Peer Memory Copies`, and **0** `CommandList::~CommandList()` assertions.

## [0.7.2] - 2026-12-08

Patch release adding ZLUDA Patch `0009` (`cuStreamGetId` / `cuStreamGetCtx` / `cuStreamGetDevice` / `cuStreamGetFlags`), physical advanced MDL & MaterialX BSDF lobes in `HdRadeonPathTracer` (Anisotropic GGX metal, backlit Subsurface Scattering, dual-lobe tinted Clearcoat, Charlie Sheen velvet), remote NVIDIA S3 / `ArResolver` texture & 4K HDRI loading, `UsdLux` photometric light scale / `normalize` / `colorTemperature`, Storm photometric normalization, and unified default launcher renderer selection.

### Added
- **ZLUDA Patch `0009` (`compat/zluda-upstream-patches/0009-zluda-implement-cuStreamGetId-Ctx-Device-Flags.patch`)**:
  - Implemented `cuStreamGetId{,_ptsz}`, `cuStreamGetCtx{,_ptsz}`, `cuStreamGetDevice{,_ptsz}`, and `cuStreamGetFlags{,_ptsz}` in ZLUDA (process-wide monotonic stream ID registry + current context/device resolution, ABI-portable across ROCm 6.4/7.1/10.2).
  - Eliminated `Warp CUDA error 801 (get_stream_id)` and `Warp CUDA error 101 (radix_sort_pairs_device)` in live RX 7800 XT Isaac Lab `Isaac-Lift-Franka` training (`ZLUDA_PATCH_SERIES_VERIFY=PASS count=9`).
- **Advanced Custom MDL & MaterialX BSDFs in `HdRadeonPathTracer` (`plugins/hdRadeonPathTracer/`, `shaders/radeon-pathtracer.comp`)**:
  - Extended `GpuMaterialData` (`256 → 320 bytes`) and `HdRadeonMaterial::Sync` with full `OmniSurface` / `OmniPBR` / `UsdPreviewSurface` / MaterialX (`ND_standard_surface`, `ND_open_pbr_surface`) parameter support:
    - **Anisotropic GGX Microfacet Metal/Dielectric**: Heitz (2018) Anisotropic GGX VNDF (`sampleGGX_Aniso_VNDF`, `D_GGX_Aniso`, `G1_GGX_Aniso`) with rotated UV tangent frames (`specular_anisotropy`, `specular_rotation` / `anisotropy_rotation`).
    - **Subsurface Scattering (SSS)**: thickness-aware Beer-Lambert backlit slab transmittance + front-side wrap scatter + multi-bounce random-walk volume transmission (`subsurface_weight`, `subsurface_scattering_color`, `subsurface_scale` / `subsurface_radius`).
    - **Dual-Lobe Tinted Clearcoat**: dedicated isotropic GGX dielectric coat layer with authored `coat_roughness`, `coat_ior`, `coat_color` attenuation, and exact MIS PDF (`coat_weight` / `clearcoat`).
    - **Charlie Sheen Velvet/Cloth**: Estevez & Kulla (2017) `D_Charlie` grazing-angle microfiber lobe (`sheen` / `sheen_weight`, `sheen_color`, `sheen_roughness`).
  - Live RX 7800 XT A/B verification (`scripts/probe-radeon-pathtracer-mdl-advanced.py`): 4/4 PASS (`aniso_rot0=1.576` vs `rot90=1.193`, `sss_red_gain=+0.367` / `R/B=2.78`, `coat_p99=0.929` vs `0.841`, `sheen_lum=0.134` vs `0.108`; `docs/assets/radeon-pathtracer-mdl-advanced-rx7800xt.png`).

### Fixed & Cleaned Up
- **Remote NVIDIA S3 / `omniverse://` / `.usdz` Texture & HDRI Loading (`plugins/hdRadeonPathTracer/hdRadeonPathTracer.cpp`)**: removed the filesystem-only `std::filesystem::exists(path)` gate in `loadTextureHio()` so OpenUSD `HioImage` + `ArResolver` loads remote assets directly (verified live with S3 `abandoned_parking_4k.hdr` 2048×1024 Linear HDR).
- **Photometric Blowout & `UsdLux` Light Physics (`hdRadeonPathTracer.cpp`, `compat/pxr-storm-shadow-shim.cpp`, `extension.py`)**: applied world transform scale to `RectLight`/`SphereLight`/`DiskLight`, added `UsdLux` `inputs:normalize` + Planckian `colorTemperature`, added Storm-only Session Layer photometric normalization, and fixed Storm synthetic headlight suppression on DomeLight-only scenes (`pct_white`: `100.0% → 0.0%` on official Franka & MoveIt scenes).
- **Unified Launcher Renderer Selection & Build Sync (`scripts/radeon-compat-env.sh`, `isaac-sim.sh`, `isaac-sim.newton.sh`, `python.sh`, `scripts/ensure-hd-radeon-pathtracer.sh`)**: unified `--radeon-pathtracer` / `--storm` and auto-enabling `HdRadeonRendererPlugin` when built; fixed `ensure-hd-radeon-pathtracer.sh` to unconditionally sync compiled `.spv` shaders into `plugin/`; dropped 3 unreferenced bringup scripts and dead `g_scene_light_seen`.

## [0.7.1] - 2026-12-08

Patch release consolidating `HdRadeonPathTracer` v3 performance/parity (`5.5×` faster ReBAR+Half4, mipmaps, AA G-buffer, OmniPBR P0, `UsdSkel` skinning, 8 Robotics AOVs), `RadeonCamera` / Replicator AOVs, ZLUDA Patch `0007`–`0008` (`50/50` PhysX symbols + Vulkan external memory/semaphore interop), `omni.physx.tensors`, Isaac Lab Locomotion/Manipulation/Vision RL/4 RL libraries, official Franka/MoveIt standalone parity, and closed-loop ROS 2 Nav2 verification.

### Added
- **`UsdSkel` Hardware-Raytraced Skinning (`plugins/hdRadeonPathTracer/hdRadeonPathTracer.cpp`, `extensions/isaac.radeon.stage.autoroute/isaac_radeon_stage_autoroute/extension.py`)**:
  - Added native C++ `HdPrimTypeTokens->extComputation` (`HdExtComputation` + `HdExtComputationUtils::GetComputedPrimvarValues` + `DirtyComputationPrimvarDesc`) in `HdRadeonPathTracer` for OpenUSD `UsdImagingDelegate` / `SimpleSceneDelegate` workflows, plus a zero-overhead Session-Layer `_FsdUsdSkelBridge` in `isaac.radeon.stage.autoroute` for Isaac Sim's default Fabric Scene Delegate (`usdrt::hydra::SceneDelegate`).
  - Live RX 7800 XT verification (`scripts/probe-radeon-pathtracer-usdskel.py`): PASS in both default FSD (`centroid_dx_px = +26.78 px`, right-half `0 → 1,625 px`) and `--no-fsd` native C++ `HdExtComputation` (`centroid_dx_px = +26.52 px`, right-half `0 → 1,539 px`).
- **Full Robotics & Replicator AOV Suite on `RadeonCamera` & `HdRadeonPathTracer` (`compat/python/isaac_radeon_sensors.py`, `plugins/hdRadeonPathTracer/`)**:
  - Exposed 8 Hydra AOVs (`color`, `depth`, `cameraDepth`, `normal`, `Neye`, `albedo`, `primId`, `instanceId`) in `HdRadeonPathTracer` (`scripts/probe-radeon-pathtracer-aovs.py`: `aovs_pass=true`, 8/8 accepted).
  - Wired `distance_to_camera`, `normals`, `prim_id`, `instance_id_segmentation`, `instance_segmentation`, `semantic_segmentation` (USD `SemanticsAPI` / `SemanticsLabelsAPI`), `bounding_box_2d_tight`, `pointcloud`, and `RadeonReplicatorAnnotator` (`create_radeon_annotator`) onto `isaacsim.sensors.camera.Camera` (`RadeonCamera`) backed by hardware Vulkan Ray-Query P17 + live viewport capture (`scripts/probe-camera-replicator-aovs.py`: `camera_replicator_aovs_pass=true`, exact `2.600 m` depth & `-1.000` normal, 7/7 annotators PASS).
- **ZLUDA Patches `0007`–`0008` (`compat/zluda-upstream-patches/0007..0008`, `compat/zluda-v7-preview.3-physx-sm-selection.patch`)**:
  - Patch `0007`: Vulkan ↔ CUDA/HIP zero-copy external memory (`cuImportExternalMemory`, `cuExternalMemoryGetMappedBuffer`, `cuExternalMemoryGetMappedMipmappedArray`, dynamic `dlsym` for PyTorch ROCm 7.1 ABI compatibility) and binary/timeline external semaphore interop via Linux DRM `syncobj` + `hipLaunchHostFunc` (`scripts/probe-zluda-vulkan-external-interop.sh`: `ZLUDA_VULKAN_EXTERNAL_INTEROP=PASS`).
  - Patch `0008`: `cuStreamQuery` / `cuStreamQuery_ptsz` → `hipStreamQuery`, bringing `libPhysXGpu_64.so` driver symbol coverage to **50/50 (100%)** (`ZLUDA_PATCH_SERIES_VERIFY=PASS count=8`).
- **Expanded Real-World Robotics Battle-Testing (RX 7800 XT)**:
  - `omni.physx.tensors` live GPU probe (`scripts/probe-zluda-physx-tensors.py`): `ArticulationView` (`0.75 → 0.749985 rad`, `1.5e-5 rad` err) + `RigidContactView` (`431.40 N` peak force) → `physx_tensors_gpu_pass=true`.
  - Official unmodified Isaac Lab `v3.0.0` Manipulation, Locomotion, Vision RL & all 4 RL libraries: `Isaac-Lift-Franka` (**1,653 steps/s**), `Isaac-Reach-UR10` (**1,442 steps/s**), `Isaac-Reorient-Cube-Shadow-Direct` (**1,420 steps/s**), `Isaac-Open-Drawer-Franka` (**961 steps/s**), `Isaac-Velocity-Rough-UnitreeGo2` (**1,663 steps/s**), `Isaac-Velocity-Rough-AnymalD` (**1,566 steps/s**), `Isaac-Velocity-Flat-G1` (**1,381 steps/s**), `Isaac-Cartpole-Camera-Direct` Vision CNN (**859–879 steps/s**, `success_rate=1.0000`), `rl_games` (**61,746 step FPS**), `skrl` (**3,065 steps/s**), `stable-baselines3` (**3,135 it/s**).
  - Official unmodified Isaac Sim 6.0.1 standalone manipulation & ROS 2 MoveIt scripts: `franka/pick_place.py --test --device cuda` (all 7 phases PASS on `cuda:0`), `franka/stacking.py --test --device cuda` (2-cube stack PASS on `cuda:0`), `isaacsim.ros2.bridge/moveit.py --test` (S3 `simple_room.usd` + `franka.usd` + ROS 2 ActionGraph PASS).
  - Live closed-loop ROS 2 Nav2 navigation (`scripts/probe-nav2-closed-loop-radeon.py`): native `/clock` + `/odom` + `/cmd_vel` + auto-routed Vulkan P17 `/scan` detected wall at `1.250 m`, pivoted `+70.5°` clear to `8.0 m`, and advanced `1.086 m` collision-free (`nav2_closed_loop_pass=true`).

### Improved & Fixed
- **`HdRadeonPathTracer` ~5.5× Render-Pass Speedup & Visual Parity (`plugins/hdRadeonPathTracer/`, `shaders/`)**:
  - Fixed `memoryType()` / `makeUploadSsbo()` to prioritize ReBAR VRAM (`DEVICE_LOCAL | HOST_VISIBLE`) over System RAM, and moved ACES tone mapping + `packHalf2x16` (`Float16Vec4`) to GPU (halving readback `14.7 → 7.37 MB`): animated 720p render pass dropped **`~28.5 ms → 5.12 ms/frame`** (`1,250–1,300 MRays/s`, **`38.80 FPS`** full Kit wall clock, `30/30` zero-BLAS TLAS, `0` GL errors).
  - Eliminated silhouette jaggies via full-SPP/temporal AA-accumulated G-buffers, OIDN `cleanAux=false` (OIDN CPU time `326 → 173 ms`), and `1.5 px` Tent pixel filter.
  - Added linear-space box-filtered mipmap pyramids + ray-cone trilinear LOD (`sampleTex2DMip`), relaxed HDR radiance clamps, v3 USD asset parity (`HdGeomSubset`, uniform normals, `UsdTransform2d`, alpha cutout, `SpotLight`, auto Y/Z-up, `DomeLight` 3×3 rotation, `purpose="guide"` filter), and OmniPBR/OmniGlass/OmniSurface P0 parity (`enable_emission`, `ORM_texture`, `diffuse_tint`, `bump_factor`, `thin_walled`).

## [0.7.0] - 2026-12-08

Major Milestone: **Film-Grade Linear HDR (`HdFormatFloat16Vec4`) + Intel OpenImageDenoise (OIDN 2.x) AI Denoiser + 2D HDRI CDF Importance Sampling** in `HdRadeonPathTracer`.

### Fixed
- **Eliminated Double-Gamma & 8-Bit Color Quantization in `omni.hydra.pxr` (`plugins/hdRadeonPathTracer/hdRadeonPathTracer.cpp`)**:
  - Disassembly of `libomni.hydra.pxr.plugin.so` (`SimpleUsdGLEngine::SetColorCorrectionSettings` → `HdxTaskController::SetColorCorrectionParams`) confirmed that OpenUSD's `HdxColorCorrectionTask` applies `linear → sRGB` on top of the `color` AOV buffer. Previously returning sRGB-encoded `HdFormatUNorm8Vec4` caused double gamma (`x^(1/4.84)`), washing out shadows, colors, and glass.
  - Upgraded `GetDefaultAovDescriptor(HdAovTokens->color)` to **`HdFormatFloat16Vec4`** (16-bit half-float scene-linear HDR) and added `HdRadeonRenderBuffer::WriteLinearRgba4`, restoring true contrast, deep shadows, saturated PBR materials, and crystal-clear glass.

### Added
- **Intel OpenImageDenoise 2.x AI Denoiser Integration (`plugins/hdRadeonPathTracer/oidn_denoiser.hpp`)**:
  - Zero-link-dependency `dlopen("libOpenImageDenoise.so.2")` runtime loader with automatic numerical 64×64 self-test (guards against upstream ROCm/HIP kernel corruption on affected builds, falling back seamlessly to OIDN CPU AVX-512, and to built-in Vulkan A-Trous when OIDN is not installed).
  - Hybrid scheduling: interactive/moving frames stay on `~1.2 ms` Vulkan A-Trous (`35–65 FPS` GPU, 0 BLAS rebuilds), while converged final frames run full linear HDR + Albedo + Normal guided **OIDN `OIDN_QUALITY_HIGH`** (~0.35 s once).
  - Configurable via `ISAAC_RADEON_PT_DENOISER=auto|oidn|oidn-cpu|atrous|off`.
- **2D HDRI DomeLight CDF Importance Sampling (`shaders/radeon-pathtracer.comp`, `radeon_pathtracer_vk.hpp`)**:
  - Builds a `sin(theta)`-weighted luminance marginal + conditional 2D CDF (`binding = 15`, `EnvCdfBuf`) in `uploadTextures()` and importance-samples equirectangular `.hdr`/`.exr` DomeLights in `evalDirectLighting()` with Veach power-heuristic MIS.
- **Live RX 7800 XT Verification (`1280×720`, 128 SPP, 0 OpenGL errors)**:
  - Studio Optics (`radeon-pathtracer-studio-rx7800xt.png`, `452 KB`): **`1.33 s`** total (128 SPP + OIDN High Quality).
  - Robotics Lab (`radeon-pathtracer-robot-rx7800xt.png`, `460 KB`): **`1.12 s`** total (128 SPP + OIDN High Quality).
  - Textured + Normal-Mapped + Radiance `.hdr` Lab (`radeon-pathtracer-v2-textured-hdri-rx7800xt.png`, `712 KB`): **`2.45 s`** total (128 SPP + 7 textures + 2D HDRI CDF MIS + OIDN High Quality).

## [0.6.2] - 2026-12-08

Patch upgrade: **Veach Power-Heuristic MIS + Exact Smith-GGX + Path Space Regularization + R2 QMC + Firefly-Suppressing A-Trous Denoiser** for film-smooth Radeon Path Tracing.

### Improved
- **`HdRadeonPathTracer` Noise & Quality Overhaul (`shaders/radeon-pathtracer.comp`, `shaders/radeon-pathtracer-denoise.comp`, `plugins/hdRadeonPathTracer/radeon_pathtracer_vk.hpp`)**:
  - Added analytical `RectLight` / `SphereLight` / `DiskLight` ray intersection (`evalAreaLightIntersection`) paired with Veach power-heuristic **Multiple Importance Sampling (MIS)** on NEE (`misPowerHeuristic`, `evalBrdfPdf`), eliminating specular fireflies on metallic/glossy surfaces while producing crisp softbox reflections in chrome, gold, and glass.
  - Replaced Schlick-Beckmann `G1` with exact **Smith-GGX `G1_GGX`** matching Heitz (2018) VNDF sampling, added **Path Space Regularization** on indirect bounces, deterministic clearcoat blending, and **Martin Roberts R2 Quasi-Monte Carlo** subpixel jitter.
  - Added pass-0 **3×3 statistical firefly outlier suppression** and dedicated mirror/glass reflection denoising (`roughness < 0.06` narrow kernel) to `radeon-pathtracer-denoise.comp`, plus 2-pass fine edge-preserving polish (`stepSize = 1, 2`, `~0.8 ms`) at high SPP.
  - Re-rendered all 4 live RX 7800 XT showcase PNGs (`1280×720`, 0 OpenGL errors, `15.3 ms` GPU @ 2 SPP animated with `30/30` zero-BLAS TLAS updates, `0.42–1.15 s` @ 128 SPP).

## [0.6.1] - 2026-12-08

Patch fix: **Eliminate per-frame Mesa OpenGL `GL_INVALID_OPERATION (1282)` error in `carb::glinterop::GLInteropContext::signalSemaphoreAsync`**.

### Fixed
- **Mesa OpenGL Binary-Semaphore Interop Guard (`compat/pxr-storm-shadow-shim.cpp`)**:
  - Root cause: NVIDIA's `carb.glinterop.plugin` (`signalSemaphoreAsync`) unconditionally calls `glSemaphoreParameterui64vEXT(sem, 0x9595 /* GL_TIMELINE_SEMAPHORE_VALUE_NV */, &val)` immediately after `glSignalSemaphoreEXT()` + `glFlush()` even when `sem` is a Linux binary Vulkan-imported FD semaphore (`GL_SEMAPHORE_TYPE_BINARY_NV = 0x95B4`). Per the `GL_NV_timeline_semaphore` specification, Mesa RadeonSI strictly raises `GL_INVALID_OPERATION (1282)` on every frame (flooding GUI/headless logs with thousands of `OpenGL error on exit of ... signalSemaphoreAsync, 1282` warnings).
  - Fix: `libisaac-pxr-storm-shadow-shim.so` patches `libGLEW`'s `__glewSemaphoreParameterui64vEXT` pointer on `glFlush()` (covering both GLX GUI and headless EGL) and checks `glGetSemaphoreParameterivNV(sem, GL_SEMAPHORE_TYPE_NV)`: timeline semaphores (`0x95B5`) and all other pnames are forwarded untouched, while `0x9595` on binary semaphores becomes a clean no-op (opt-out via `ISAAC_RADEON_DISABLE_GLINTEROP_SEMAPHORE_FIX=1`).
  - Live RX 7800 XT verification: **`OpenGL error` count = `0`** across both `HdRadeonPathTracer` v2 (`verify-radeon-pathtracer-v2.py --mode animate`) and `HdStormRendererPlugin` (`run-radeon-visual-fidelity.sh`, 4/4 PASS).

## [0.6.0] - 2026-12-08

Major Milestone: **AMD Radeon Hardware Path Tracer v2** (UV Textures + Tangent-Space Normal Maps + Radiance `.hdr` DomeLight IBL + Zero-BLAS-Rebuild 61 FPS Incremental TLAS Animation + 3-Pass Edge-Preserving A-Trous Spatial Denoiser) + Prebuilt Bundle & Setup Integration + Upstream `vosen/ZLUDA#707` & 5-PR `master` Queue.

### Added
- **AMD Radeon Hardware Path Tracer v2 (`plugins/hdRadeonPathTracer/`, `shaders/radeon-pathtracer.comp`, `shaders/radeon-pathtracer-denoise.comp`)**:
  - **2D UV Textures via OpenUSD `HioImage` (`libusd_hio.so`)**: zero external image dependencies; supports `UsdUVTexture` connections on `UsdPreviewSurface` AND direct `OmniPBR` `SdfAssetPath` parameters for **Albedo** (sRGB→Linear), **Tangent-Space Normal Map** (per-triangle UV derivative TBN frame), **Roughness**, and **Metallic**, with both vertex-interpolated and `faceVarying` UV primvars (`HdMeshUtil::ComputeTriangulatedFaceVaryingPrimvar`).
  - **Equirectangular HDRI `DomeLight` IBL**: loads `.hdr` / `.exr` / `.png` / `.jpg` `texture:file` assets directly into the Vulkan path tracer for true high-dynamic-range reflections, refractions, and multi-bounce diffuse illumination.
  - **BLAS Geometry Cache + Zero-BLAS-Rebuild Incremental TLAS Fast Path**: hashes mesh geometry only on `DirtyPoints | DirtyTopology | DirtyPrimvar`, deduplicates identical BLASes, and updates `instancesBuf_` + `tlasInstancesBuf_` + TLAS in-place (`updateTransformsMaterialsLightsFast`) on animated/physics frames — **0 BLAS rebuilds** during motion!
  - **3-Pass Edge-Preserving A-Trous Spatial Denoiser (`shaders/radeon-pathtracer-denoise.comp`)**: 5×5 B3-spline wavelet filter guided by primary-hit world normal, linear depth, albedo, and luminance in a single GPU command buffer (`~1.2 ms` overhead at `1280×720`), smoothly fading out by 32 SPP (`denoise` render setting / `ISAAC_RADEON_PT_DENOISE`).
  - **Live RX 7800 XT Verification inside Isaac Sim 6.0.1 (`scripts/verify-radeon-pathtracer-v2.py`)**:
    - Textured + Normal-Mapped + Radiance `.hdr` DomeLight Robotics Lab (`1280×720`, `128 SPP`, `6 bounces`, 7 live textures): **`1.121 s`** (`59.2 ms` / 8-SPP pass, `436 MRays/s`) → [`docs/assets/radeon-pathtracer-v2-textured-hdri-rx7800xt.png`](docs/assets/radeon-pathtracer-v2-textured-hdri-rx7800xt.png).
    - 30-frame animated 6-DOF robot arm + orbiting props (`1280×720`, `2 SPP`, `6 bounces`, A-Trous denoiser ON): **`15.76–16.45 ms` GPU (`61–63 FPS`)**, **`blasBuilds=14` constant (0 rebuilds)**, **`tlasOnlyUpdates=30/30` (100% fast path)** → [`docs/assets/radeon-pathtracer-v2-denoised-2spp.png`](docs/assets/radeon-pathtracer-v2-denoised-2spp.png).
- **Prebuilt Bundle, Environment Doctor & Docker Integration**:
  - `scripts/package-prebuilt-bundle.sh` now bundles `build/hd-radeon-pathtracer/plugin/{libhdRadeonPathTracer.so,plugInfo.json,radeon-pathtracer.comp.spv,radeon-pathtracer-denoise.comp.spv}` cleanly when built (and records `hd_radeon_pathtracer` status in `PREBUILT_MANIFEST.txt`).
  - `scripts/setup-radeon-env.sh` adds `--with-pathtracer` to `--bootstrap` and reports `Radeon PathTracer` / `hd_radeon_pathtracer_built` in `--doctor` & `--json`.
  - `docker/Dockerfile.isaac-radeon-overlay` precompiles both `radeon-pathtracer.comp.spv` and `radeon-pathtracer-denoise.comp.spv` during container build.
- **Upstream `vosen/ZLUDA` `master` Contributions**:
  - Submitted upstream PR #1 ([`vosen/ZLUDA#707`](https://github.com/vosen/ZLUDA/pull/707)) and staged the full 5-patch `master`-rebased (`v7-preview.21`), RX 7800 XT GPU-tested queue under [`compat/zluda-upstream-master-prs/`](compat/zluda-upstream-master-prs/).
- **Docs, SVGs & Tests**:
  - Updated `README.md`, `docs/CURRENT_STATUS.md`, `docs/assets/api-coverage-map.svg`, and `docs/assets/benchmarks-rx7800xt.svg` to `v0.6.0`.
  - Expanded `tests/test_radeon_pathtracer.py` to compile & validate both v2 path-tracer and A-Trous denoiser SPIR-V shaders, incremental TLAS/HioImage integration, bundle/doctor wiring, showcase PNGs, and the 5-patch `zluda-upstream-master-prs` queue.

## [0.5.0] - 2026-12-08

Major Milestone: **Native AMD Radeon Hardware Path Tracer inside Isaac Sim 6.0.1** (`HdRadeonRendererPlugin` via Vulkan `VK_KHR_ray_query`) + Architecture/API Coverage SVG + Live RX 7800 XT Benchmark Charts + Upstream ZLUDA 6-Patch Showcase.

### Added
- **AMD Radeon Hardware Path Tracer OpenUSD Hydra Render Delegate (`plugins/hdRadeonPathTracer/`, `shaders/radeon-pathtracer.comp`, `scripts/ensure-hd-radeon-pathtracer.sh`)**:
  - Clean-room Apache-2.0 OpenUSD `HdRendererPlugin` (`HdRadeonRendererPlugin`, display name `"Radeon Path Tracer"`) linking directly against Isaac Sim 6.0.1's `libusd_hd.so` (`pxrInternal_v0_25_11__pxrReserved__`) and running natively inside `omni.hydra.pxr`.
  - Hardware-accelerated Vulkan `VK_KHR_ray_query` (`GL_EXT_ray_query`) progressive Monte Carlo path tracer supporting **all AMD RDNA2 / RDNA3 / RDNA3.5 / RDNA4 GPUs** (zero single-GPU device-ID hardcoding):
    - Multi-bounce Global Illumination (up to 10 bounces, Russian Roulette) with **Heitz GGX VNDF** importance sampling (zero specular fireflies).
    - **Dielectric Fresnel Glass Refraction** (Snell's law + Total Internal Reflection + Beer-Lambert volume absorption tint + translucent luminous glass shadows).
    - **Next Event Estimation (NEE)** soft shadows for `UsdLux` `DistantLight`, `SphereLight`, `RectLight`, and `DiskLight` + `DomeLight` procedural Sky IBL + sun disc.
    - Crease-angle (41°) automatic normal splitting so curved surfaces stay silky smooth while USD Cubes, walls, and CAD brackets keep razor-sharp planar reflections.
    - Full `UsdPreviewSurface` / `OmniPBR` / `OmniGlass` material parsing, USD `PointInstancer` (`HdInstancer`), progressive float32 accumulation, ACES Filmic tone mapping, and `UNorm8Vec4` / `Float16Vec4` / `Float32Vec4` + `Float32` depth AOVs.
  - **Seamless CLI & Environment Integration**: `scripts/radeon-compat-env.sh` auto-registers `PXR_PLUGINPATH_NAME` whenever built; `./isaac-sim.sh --radeon-pathtracer` (or `ISAAC_RADEON_PATHTRACER=1`) launches Isaac Sim 6.0.1 directly into hardware path tracing mode.
  - **Live RX 7800 XT Verification inside Isaac Sim 6.0.1 (`scripts/showcase-radeon-pathtracer.py`)**:
    - Robotics Lab 6-DOF Manipulator scene (`1280×720`, `128 SPP`, `6 bounces`): **`19.26 ms` / 8-SPP frame** (`51.9 FPS` @ 8 SPP, full 128 SPP converged in **`0.347 s`**).
    - Studio Optics scene (`1280×720`, `128 SPP`, `6 bounces`): **`30.77 ms` / 8-SPP frame** (`32.5 FPS` @ 8 SPP, full 128 SPP converged in **`0.554 s`**).
    - Standalone Vulkan `VK_KHR_ray_query` peak throughput: **`1.56 GRays/s`** (`10.74 ms` / 8-SPP pass at `960×540`).
- **Presentation, Credibility & Upstream Contribution Assets**:
  - Live Isaac Sim 6.0.1 path-traced showcase renders: [`docs/assets/radeon-pathtracer-studio-rx7800xt.png`](docs/assets/radeon-pathtracer-studio-rx7800xt.png) and [`docs/assets/radeon-pathtracer-robot-rx7800xt.png`](docs/assets/radeon-pathtracer-robot-rx7800xt.png).
  - Crisp vector Architecture & API Coverage Map (`docs/assets/api-coverage-map.svg`) and Measured RX 7800 XT Benchmarks chart (`docs/assets/benchmarks-rx7800xt.svg`) embedded in `README.md` (later replaced by Mermaid + Markdown tables in `v0.7.2`).
  - Highlighted the 6 atomic upstream-ready ZLUDA PR patches (`compat/zluda-upstream-patches/0001..0006`) directly in `README.md` with one-line `git am` upstream instructions.
- **Verification**: Added `tests/test_radeon_pathtracer.py` covering GLSL SPIR-V compilation, `plugInfo.json` schema, multi-GPU vendor selection hygiene, launcher wiring, SVG XML well-formedness, showcase PNGs, and upstream ZLUDA patch series completeness.

## [0.4.2] - 2026-12-08

Live GPU Vulkan Ray-Query ROS 2 Camera & LiDAR OmniGraph routing inside `isaac.radeon.stage.autoroute` (verified 100% unmodified against `an-robotics/turtlebot3-lime-isaac-sim` Tutorials `00`–`09`) and universal Docker-only AMD Radeon Isaac Sim overlay.

### Added
- **Live Zero-Config OmniGraph ROS 2 Camera & LiDAR Auto-Routing (`extensions/isaac.radeon.stage.autoroute/isaac_radeon_stage_autoroute/ros2_og_router.py`)**:
  - Hooks `TimelineEventType.PLAY` to automatically discover standard NVIDIA OmniGraph camera & LiDAR pipelines (`IsaacCreateRenderProduct` → `ROS2CameraHelper` [`rgb`, `depth`, `depth_pcl`], `ROS2CameraInfoHelper`, `ROS2RtxLidarHelper` [`laser_scan`]) authored either in opened USD stages or dynamically via `og.Controller.edit()`.
  - Deactivates only NVIDIA RTX-only nodes in the Session Layer and publishes exact ROS 2 messages (`sensor_msgs/Image` `rgb8` + `32FC1` depth, `CameraInfo`, `LaserScan`, `PointCloud2`) over an isolated `rclpy.Context` using the hardware **Vulkan Ray-Query P17** GPU backend (`VulkanSceneBackendP17`).
  - Added `isaacsim.sensors.experimental.rtx.Lidar` (`Lidar.create(...)`) drop-in adapter in [`compat/python/isaac_radeon_sensors.py`](compat/python/isaac_radeon_sensors.py).
  - **Live RX 7800 XT verification against unmodified `an-robotics/turtlebot3-lime-isaac-sim`**:
    - `00_check_setup.py --headless --test`: `/clock` PASS
    - `01_hello_world.py --headless --test`: physics + 10-DoF robot PASS
    - `04_hello_robot.py --headless --test`: Articulation drive/arm/gripper (`0.002 rad` error) PASS
    - `07_odom_tf.py --headless --test`: `/odom` (`|dxy| = 0.003 m`, `dyaw = -0.48°`), `/tf`, `/joint_states` PASS
    - `08_camera.py --headless --test`: RealSense D435 `640×480 rgb8 @ 20.0 Hz`, `32FC1` depth (`3.94 m`), exact `fx = 462.3` PASS
    - `09_lidar_imu.py --headless --test`: LDS-01 `/scan` (`360` beams @ `5.0 Hz`, exact wall distances `2.50 m` / `2.50 m` / `2.03 m`, `0.00 m` error) + `/imu` (`9.81 m/s²`, `0.49 rad/s`) PASS
- **Universal Docker-Only AMD Radeon Isaac Sim Overlay (`docker/Dockerfile.isaac-radeon-overlay`, `docker/compose.yml`, `.github/workflows/docker-overlay.yml`)**:
  - Multi-stage overlay `Dockerfile` supporting both `BASE_IMAGE=nvcr.io/nvidia/isaac-sim:<tag>` and self-contained `ubuntu:24.04` containers with Mesa RADV Vulkan + Mesa EGL (headless-safe), container-native AMD ROCm HIP runtime, container-native patched ZLUDA v7-preview.3, pre-built Vulkan Ray-Query P17 backend (`libisaac_radeon_vulkan_ray.so` + SPIR-V), Storm shadow shim, ZLUDA UUID shim, and `--device=/dev/dri --device=/dev/kfd` passthrough.
  - Added `.dockerignore` and GHCR publishing workflow (`.github/workflows/docker-overlay.yml`).
- **First-Time User Onboarding & Prebuilt Binary Distribution**:
  - **Automatic `pip install isaacsim` Detection (`scripts/radeon-compat-env.sh`, `python.sh`)**: Auto-detects `isaacsim` installed inside active virtualenvs (`.venv`, `$VIRTUAL_ENV`, `conda`, system Python) in addition to standalone `$HOME/isaacsim` / `/data/isaacsim` / `/opt/isaacsim`.
  - **Actionable 3-Second Preflight Diagnostics (`scripts/radeon-compat-env.sh`)**: Surfaces clear, single-line fix commands for `/dev/kfd` permissions (`usermod -aG render,video`), missing ROCm runtime, or missing Isaac Sim instead of silent failures.
  - **Complete `--bootstrap` Including P17 Vulkan Ray-Query (`scripts/setup-radeon-env.sh`, `scripts/ensure-p17-ray-backend.sh`)**: One command now builds all native shims AND `build/p17/libisaac_radeon_vulkan_ray.so` + SPIR-V shaders.
  - **10-Second Prebuilt Release Bundle Support (`scripts/package-prebuilt-bundle.sh`, `scripts/install-prebuilt-bundle.sh`, `scripts/bootstrap-zluda.sh`)**: Automatically downloads & SHA-256 verifies matching release tarballs (`arch-rocm7`, `ubuntu24.04-rocm6.4`) from GitHub Releases before falling back to source build.
  - **Beginner-First `README.md`**: Reorganized with a 3-step Quick Start (standalone, `pip`, and 1-command Docker), explicit "What Works / What Doesn't" summary, and supported GPU/OS table.

## [0.4.1] - 2026-12-08

Zero-config official NVIDIA Isaac Sim content loading inside the standard `./isaac-sim.sh` GUI and `./python.sh` — removed extra wrapper CLIs and flags in favor of automatic in-Kit routing.

### Added & Simplified
- **Zero-Config Automatic Stage Auto-Router Extension (`extensions/isaac.radeon.stage.autoroute`)**:
  - Automatically enabled in [`compat/apps/isaac.radeon.compat.base.kit`](compat/apps/isaac.radeon.compat.base.kit) (opt-out via `ISAAC_RADEON_DISABLE_AUTOROUTE=1`).
  - Whenever any official NVIDIA Isaac Sim USD scene is opened via **Content Browser**, **Assets Browser**, **SimReady Explorer**, **File → Open**, or Python `open_stage()`, silently deactivates NVIDIA RTX-only OmniGraph sensor nodes in the stage **Session Layer** (never modifying read-only official S3/local assets), preserves all native ROS 2 & PhysX nodes, routes discovered RTX ROS 2 sensor topics to `isaac.radeon.ros2.cpu`, and enables `UsdLux.ShadowAPI` only on `DistantLight`s (preserving 60 FPS in multi-lamp warehouses).
  - Verified live on RX 7800 XT directly against NVIDIA S3 official `carter_warehouse_navigation.usd` (`5,267` prims, `36` native ROS 2 nodes preserved, `38` RTX nodes routed in session layer, `DistantLight` shadow enabled, `ros2_bridge_enabled: true`).
- **Full Official Isaac Sim Content Browsers Enabled Out-of-the-Box**:
  - Added `omni.kit.browser.asset`, `omni.kit.browser.material`, `omni.simready.explorer`, `omni.kit.asset_converter`, `omni.kit.tool.asset_importer`, `omni.graph.window.action`, and `omni.graph.window.generic` directly into [`compat/apps/isaacsim.exp.full.kit`](compat/apps/isaacsim.exp.full.kit) (all 10/10 verified live on RX 7800 XT).
- **Default-ON Vulkan Ray-Query `Camera`/`LidarRtx` Hook**:
  - Enabled `ISAAC_RADEON_SENSOR_COMPAT=1` by default in [`scripts/radeon-compat-env.sh`](scripts/radeon-compat-env.sh) (opt-out with `=0`) so unmodified official Isaac Sim Python scripts and examples run via `./python.sh` with zero extra flags.
- **Removed Unnecessary Wrapper CLIs & Extra Flags**:
  - Removed custom wrapper scripts (`isaac-radeon-cli.sh`, `radeon-usd-compat.py`, `isaac-sim-seamless-open.py`, `run-ros2-sidecar.sh`) and extra `--open`/`--urdf`/`--sensor-compat` flags so users simply run standard `./isaac-sim.sh` and `./python.sh`.

## [0.4.0] - 2026-12-08

Seamless external NVIDIA Isaac Sim asset auto-routing, one-command URDF/USD launch flags, ROS 2 sidecar containerization, and unified user-space CLI / desktop / fish integration.

### Added
- **External USD RTX Inspector & Auto-Router (`compat/python/usd_rtx_router.py`, `scripts/radeon-usd-compat.py`)**:
  - Automatically inspects any standard published NVIDIA Isaac Sim USD scene (e.g., TurtleBot3, Nova Carter, warehouse demos) and classifies OmniGraph nodes into **native Radeon-compatible ROS 2 nodes** (`ROS2PublishClock`, `ROS2SubscribeTwist`, `ROS2PublishJointState`, `ROS2PublishOdometry`, `ROS2PublishTransformTree`, etc.) vs **NVIDIA RTX-only sensor nodes** (`ROS2RtxLidarHelper`, `ROS2CameraHelper`, `IsaacCreateRenderProduct`, `IsaacCreateRTXLidarScanBuffer`, etc.).
  - Extracts exact ROS 2 topic names, frame IDs, articulation base prims, and LiDAR prims to emit a ready-to-use `isaac.radeon.ros2.cpu` YAML config (`emit-config`).
  - Supports both **non-destructive sublayered `.usda` overlay generation** (`./scripts/radeon-usd-compat.py route scene.usd -o scene.radeon.usda --emit-config bridge.yaml`) and **live in-place stage routing** while enabling `UsdLux.ShadowAPI` dynamic shadows.
- **Seamless `./isaac-sim.sh` & `./python.sh` Convenience Flags**:
  - `./isaac-sim.sh --open <scene.usd>`: opens any standard NVIDIA USD stage inside Kit, automatically routes RTX sensor nodes to `isaac.radeon.ros2.cpu` (hardware Vulkan Ray-Query + Hydra Storm) with discovered topic names, enables dynamic shadows, and preserves all native C++ ROS 2 OmniGraph nodes intact.
  - `./isaac-sim.sh --urdf <robot.urdf> [--ros2-bridge]`: creates a shadowed studio stage with ground plane + physics scene and imports the URDF directly via official `isaacsim.asset.importer.urdf`.
  - `./isaac-sim.sh --sensor-compat` / `./python.sh --sensor-compat`: one-flag opt-in activation of the `ISAAC_RADEON_SENSOR_COMPAT=1` Vulkan Ray-Query `Camera` / `LidarRtx` Python import hook.
- **One-Command ROS 2 Sidecar (`scripts/run-ros2-sidecar.sh`)**:
  - Launches Ubuntu/ROS 2 (`humble`, `jazzy`, `kilted`, `rolling`) Docker containers with `--network host`, `--ipc host`, X11 + `/dev/dri` GPU forwarding, auto-generated FastDDS UDPv4 profile, and optional `--ws <dir> --build` workspace mounting so Arch/CachyOS/Fedora users can run external Nav2 / MoveIt 2 / RViz2 stacks directly against host `./isaac-sim.sh`.
- **Unified `isaac-radeon` CLI, Desktop Launcher & Fish Shell Completions**:
  - Added `scripts/isaac-radeon-cli.sh` (`sim`, `newton`, `open`, `urdf`, `python`, `inspect-usd`, `route-usd`, `ros2-sidecar`, `lab`, `doctor`, `version`; later removed in `v0.4.2` in favor of standard `./isaac-sim.sh` and `./python.sh`).
  - Expanded [`scripts/install-official-compat.sh`](scripts/install-official-compat.sh) with `--install-desktop`, `--install-fish`, and `--install-all-user` (installing `isaac-radeon`, `isaac-sim`, `isaac-python` in `~/.local/bin`, an XDG `.desktop` launcher with Newton quick-action, and Fish completions, all cleanly removable via `--uninstall`).
- **Offline CI Test Suite (`tests/test_seamless_compat.py`)**:
  - Added unit tests covering USD RTX classification/routing, YAML config generation, `./isaac-sim.sh --open/--urdf/--sensor-compat` forwarding, `run-ros2-sidecar.sh --dry-run`, `isaac-radeon` CLI, and full `--install-all-user` / `--uninstall` roundtrip.

## [0.3.1] - 2026-12-08

Performance tuning & RDNA4 workstation/consumer PCI ID accuracy patch release.

### Added & Improved
- **AMD Radeon AI PRO R9700 (32 GB) & RDNA4 Exact PCI ID Classification**:
  - Separated Navi 48 (`gfx1201`: **`1002:7551`** Radeon AI PRO R9700 32 GB, **`1002:7550`** RX 9070 / 9070 XT / 9070 GRE) from Navi 44 (**`gfx1200`**, **`1002:7590`** RX 9060 / 9060 XT) across [`scripts/common-env.sh`](scripts/common-env.sh), [`scripts/setup-radeon-env.sh`](scripts/setup-radeon-env.sh), [`docs/HARDWARE_COMPATIBILITY_MATRIX.md`](docs/HARDWARE_COMPATIBILITY_MATRIX.md), and [`tests/test_rdna_arch_matrix.py`](tests/test_rdna_arch_matrix.py).
- **27×–63× Faster GPU Camera & 3D LiDAR Drop-In Adapters (Zero-Loop NumPy/ctypes Bridge)**:
  - Added vectorized `cast_batch_numpy()` and `lidar_scan_gpu_numpy()` on `VulkanSceneBackendP17` ([`experiments/sensory_lite/vulkan_scene_cache_p17.py`](experiments/sensory_lite/vulkan_scene_cache_p17.py)) and wired [`compat/python/isaac_radeon_sensors.py`](compat/python/isaac_radeon_sensors.py) directly to contiguous float32 buffers with zero per-ray Python loops.
  - Live RX 7800 XT measurements: Camera depth (64×48, 3,072 rays) **`26.97 ms → 0.428 ms` (63.0× speedup)**; 16-channel 3D LiDAR (5,760 rays) **`9.15 ms → 0.337 ms` (27.1× speedup)** with zero CUDA errors.
- **ZLUDA HIP Stream-Ordered Memory Pools (`hipMallocAsync` / `hipFreeAsync`) & `cuGraphNodeGetType`**:
  - Wired `CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED`, `cuDevice{GetDefault,Get,Set}MemPool`, `cuMemAlloc{,FromPool}Async{,_ptsz}`, `cuMemFreeAsync{,_ptsz}`, `cuMemPool{GetAttribute,SetAttribute,TrimTo}`, and `cuGraphNodeGetType` to ROCm HIP (`compat/zluda-v7-preview.3-physx-sm-selection.patch` and 6-patch upstream series in [`compat/zluda-upstream-patches/`](compat/zluda-upstream-patches/README.md)).
  - Verified Warp `mempool enabled` + 50× CUDA Graph replay with in-capture `wp.empty()` allocations (`in_graph_alloc_50x_ok=true`) and **11.1× Isaac Lab `v3.0.0` throughput scaling** (`Isaac-Cartpole-Direct` @ 4,096 envs: **228,370 steps/sec**, 20 PPO iters / 1.31M steps in `9.34 s`).

## [0.3.0] - 2026-12-08

Major engineering milestone hardening multi-generation AMD Radeon support (**RDNA2 / RDNA3 / RDNA3.5 / RDNA4**), refining **Hydra Storm `SpotLight` / `RectLight` / `DiskLight` shadow projection**, and decomposing our ZLUDA fixes into **5 clean, upstream-PR-ready patches**.

### Added & Improved
- **Cross-Generation AMD Radeon Auto-Selection & ROCm Architecture Matrix**:
  - Upgraded [`scripts/common-env.sh`](scripts/common-env.sh), [`scripts/radeon-compat-env.sh`](scripts/radeon-compat-env.sh), and [`scripts/setup-radeon-env.sh`](scripts/setup-radeon-env.sh) with tiered PCI detection (`isaac_radeon_classify_pci_device` / `isaac_radeon_detect_best_amd_gpu` / `isaac_radeon_apply_rocm_arch_overrides`) covering **RDNA4 (`gfx1201`)**, **RDNA3 (`gfx1100`/`1101`/`1102`)**, **RDNA2 (`gfx1030`/`1031`/`1032`)**, and **RDNA3.5 / RDNA3 APUs (`gfx1151` Strix Halo, `gfx1150` Strix Point, `gfx1103`)**.
  - Automatically prioritizes discrete Radeon dGPUs over Ryzen iGPUs regardless of PCI bus enumeration order and applies required `HSA_OVERRIDE_GFX_VERSION` defaults (`10.3.0` for `gfx1031`/`gfx1032`, `11.0.0` for `gfx1103`) without ever overriding explicit user environment variables.
  - Added [`tests/test_rdna_arch_matrix.py`](tests/test_rdna_arch_matrix.py) (12 parameterized unit tests covering all 4 RDNA generations, multi-GPU ordering, and user override preservation).
- **Hydra Storm `SpotLight` / `RectLight` / `DiskLight` Shadow-Frustum & Bias Refinement**:
  - Upgraded [`compat/pxr-storm-shadow-shim.cpp`](compat/pxr-storm-shadow-shim.cpp) so directional area emitters (`RectLight`/`DiskLight`, `spotCutoff == 90°`) honor emitter orientation while fitting scene bounds, focused `SpotLight` (`UsdLux.ShapingAPI`) computes near/far planes along projected cone depth, and positional shadow bias scales with shadow-map resolution and cone tightness.
  - Verified live on RX 7800 XT (`./scripts/run-radeon-visual-fidelity.sh`: `all_pass: true`, `0` brightened px, `177.9 px` dynamic sun sweep) and added `RectLight`/`DiskLight` matrix unit coverage in [`tests/test_pxr_storm_shadow_shim.py`](tests/test_pxr_storm_shadow_shim.py).
- **Upstream-PR-Ready ZLUDA Patch Series (`compat/zluda-upstream-patches/`)**:
  - Decomposed [`compat/zluda-v7-preview.3-physx-sm-selection.patch`](compat/zluda-v7-preview.3-physx-sm-selection.patch) into **5 atomic `git format-patch` commits** (`0001`–`0005`) targeting upstream ZLUDA `af8a3b185660460a6ea1f4c7925bdafd30dcefcd`, with [`compat/zluda-upstream-patches/README.md`](compat/zluda-upstream-patches/README.md) and [`scripts/verify-zluda-upstream-patch-series.sh`](scripts/verify-zluda-upstream-patch-series.sh).
  - Verified patches `0001`–`0004` apply independently via `git apply --check` and `0001`–`0005` applied sequentially match the monolithic patch byte-for-byte.

## [0.2.0] - 2026-12-08

Major verified capability milestone covering **unmodified NVIDIA Isaac Lab v3.0.0 RL training**, **GPU Vulkan Ray-Query drop-in Camera/LiDAR adapters**, **live PhysX convex-hull + PBD fluid particle numerical verification**, **2-process ROS 2 Rolling `rclcpp` zero-copy `PointCloud2` E2E benchmarking**, and **modernized CI + OSS community infrastructure**.

### Added
- **Official NVIDIA Isaac Lab `v3.0.0` End-to-End Support on AMD Radeon**:
  - Added [`scripts/run-isaaclab-radeon.sh`](scripts/run-isaaclab-radeon.sh) (`--bootstrap`, `--verify`, `train`, `list_envs`, `zero_agent`) and [`docs/ISAACLAB_ON_RADEON.md`](docs/ISAACLAB_ON_RADEON.md).
  - Verified zero-copy shared VRAM interop (`wp.from_torch()`) between native **PyTorch `2.11.0+rocm7.1`** and **Warp `1.17.0` [ZLUDA]** on RX 7800 XT.
  - Verified unmodified `rsl_rl` PPO training live on RX 7800 XT: **`Isaac-Cartpole-Direct`** (`20,628 steps/s`, 30 iters in `7.36 s`, mean reward `+1.83`) and **`Isaac-Ant-Direct`** (`17,579 steps/s`, 15 iters in `11.77 s`, episode length `138.5 → 307.5`).
- **GPU-Accelerated Drop-In `Camera` & `LidarRtx` Adapters + Opt-In Auto-Import Hook**:
  - Upgraded [`compat/python/isaac_radeon_sensors.py`](compat/python/isaac_radeon_sensors.py) to execute `RadeonCamera` depth and `RadeonLidar` 3D scans directly on the persistent **P17 hardware Vulkan Ray-Query** backend (`vulkan-ray-query-p17` / `vulkan-ray-query-p17-gpu-lidar`) with live Hydra Storm RGBA capture support (`capture_storm_rgba_async`) and strictly honest backend reporting.
  - Added [`compat/python/sitecustomize.py`](compat/python/sitecustomize.py) opt-in `sys.meta_path` hook (`ISAAC_RADEON_SENSOR_COMPAT=1`) that intercepts only NVIDIA-RTX-dependent sensor modules without shadowing real `isaacsim.sensors.experimental.physics`.
  - Verified live on RX 7800 XT via [`scripts/probe-gpu-sensor-adapters.py`](scripts/probe-gpu-sensor-adapters.py) (`2.500 m` camera depth, `3.500 m` LiDAR pillar mean X, `2,799` points in `9.15 ms`).
- **Live GPU-PhysX Convex Hull & `PxPBDParticleSystem` Runtime Numerical Verification**:
  - Added [`scripts/probe-zluda-physx-convex-and-particles.py`](scripts/probe-zluda-physx-convex-and-particles.py) verifying real runtime execution of the devirtualized PhysX GPU kernels on RX 7800 XT: custom convex-hull octahedra settle at `z = 0.2021 m` (matching analytical inradius `0.20207 m` to `0.03 mm`), and 216 GPU PBD fluid particles drop and spread cleanly at `mean_z = 0.0300 m` (`0` NaN, `0` missing kernels).
- **Live 2-Process ROS 2 Rolling `rclcpp` Zero-Copy `PointCloud2` E2E Benchmark**:
  - Added [`ros2/tools/ros2_rolling_zerocopy_bench.cpp`](ros2/tools/ros2_rolling_zerocopy_bench.cpp) and [`scripts/benchmark-ros2-rolling-zerocopy-e2e.sh`](scripts/benchmark-ros2-rolling-zerocopy-e2e.sh), plus `ament_export_targets` in `ros2/packages/vulkan_buffer_backend/CMakeLists.txt`.
  - Measured live on RX 7800 XT inside `ros:rolling-ros-base` across 2 OS PIDs / 2 `VkDevice`s for 65,536 XYZI points (`1.00 MiB`/frame): **`0.053 ms` median vs `0.113 ms` CPU DDS (`2.12×` faster)**, **`147 B` vs `1,048,576 B` DDS wire (`7,133×` reduction, `0 B` payload copied)**, bit-exact FNV-1a checksum PASS.
- **CI Modernization & OSS Community Infrastructure**:
  - Modernized [`.github/workflows/ci.yml`](.github/workflows/ci.yml) (full `pytest` + self-contained `static-audit.sh` + ROS 2 Rolling Docker `colcon build` + `pluginlib` job, pinned `actions/setup-python@v7.1.0`).
  - Added [`CONTRIBUTING.md`](CONTRIBUTING.md), GitHub Issue templates (`.github/ISSUE_TEMPLATE/`), [`docs/HARDWARE_COMPATIBILITY_MATRIX.md`](docs/HARDWARE_COMPATIBILITY_MATRIX.md), and reproducible [`docker/Dockerfile.radeon-dev`](docker/Dockerfile.radeon-dev) + [`docker/compose.yml`](docker/compose.yml).

## [0.1.0] - 2026-12-08

Initial public Apache-2.0 release of **`isaac-radeon-bridge`** — clean-room compatibility bridge for running NVIDIA Isaac Sim 6.0.1 / Kit 110 workflows on AMD Radeon Linux (Mesa RADV Vulkan + ROCm/HIP + bounded ZLUDA), verified live on **AMD Radeon RX 7800 XT**.

### Added
- **100% Official Isaac Sim CLI & Standalone Script Parity**:
  - Official-parity root scripts: `./isaac-sim.sh`, `./isaac-sim.newton.sh`, `./isaac-sim.fabric.sh`, `./isaac-sim.streaming.sh`, `./isaac-sim.compatibility_check.sh`, `./jupyter_notebook.sh`, `./warmup.sh`, `./clear_caches.sh`, `./python.sh`, `source ./setup_python_env.sh`, `source ./setup_ros_env.sh`.
  - Non-colliding drop-in Radeon experience files (`compat/apps/*.kit`) and reversible installer (`scripts/install-official-compat.sh`).
  - Official-signature Camera & LiDAR drop-in Python adapters (`compat/python/isaac_radeon_sensors.py`).
  - Verified **11/11** unmodified official NVIDIA Isaac Sim 6.0.1 workflows live on RX 7800 XT (`scripts/probe-official-compat-suite.sh`), including official C++ `isaacsim.ros2.bridge` + OmniGraph + `rclpy`.
- **100% Stock GPU-PhysX (485/485 Kernels) & Hardware CUDA Graph Newton RL via Patched ZLUDA**:
  - `compat/zluda-v7-preview.3-physx-sm-selection.patch`: 5-bit `shfl.sync` lane mask, `red.global.add.f32` rewrite, PTX `.callprototype` indirect-call devirtualizer (`devirtualize_callprototypes`), `cuMemcpy` (`hipMemcpyDefault`), `cuMemHostRegister{,_v2}` / `cuMemHostUnregister`, and 14 `cuGraph*` → `hipGraph*` hardware CUDA Graph APIs.
  - **61/61** PhysX GPU modules load, **485/485 (100.0%)** kernels resolve (`MISSING_KERNEL_ERRORS=0`), `0` `CUDA error 801` in `Buffer.h:614`.
  - Newton 1.2.1 5-domain GPU physics (`XPBD`, `Featherstone`, `VBD` cloth, `ImplicitMPM` fluid) + 256-env hardware CUDA Graph RL at **1,781,406.8 env-steps/sec** (`1.46×` speedup over eager).
- **Native OpenUSD 25.11 Hydra Storm Dynamic Shadow-Map Bridge**:
  - `compat/pxr-storm-shadow-shim.cpp`: 2048×2048 soft-PCF shadows, live scene BBox auto-fit with texel snapping, simultaneous `DistantLight` + positional (`SphereLight`/`RectLight`/`DiskLight`) multi-light shadows, stage-only lighting, and `ISAAC_RADEON_STORM_SHADOW_QUALITY=low|medium|high|ultra`.
- **ROS 2, Isaac ROS HITL, Zero-Copy Transport & RL/VLA Ecosystem (Phase 1–4)**:
  - Demand-driven ROS 2 bridge (`extensions/isaac.radeon.ros2.cpu`): `/clock`, `/tf`, `/tf_static`, `/odom`, `/cmd_vel`, `/imu/data`, Vulkan Ray-Query `/scan` & `/points`, rectified stereo `/left/*` & `/right/*`, and `/joint_trajectory`.
  - Sim-to-Jetson HITL DDS profiles (`ros2/dds/`), `radeon_perception_node.py`, turnkey Nav2 & MoveIt 2 launch presets (`ros2/launch/`), and `follow_joint_trajectory_bridge.py`.
  - 3-package `vulkan-radeon` `rosidl::BufferBackend` (`ros2/packages/`) verified via live **ROS 2 Rolling Docker `colcon build` (3/3) + `pluginlib` roundtrip** AND live **two-process RX 7800 XT `dma-buf` + timeline semaphore IPC** (`4,096/4,096` bit-exact points, `0 B` payload copied).
  - Gymnasium-compatible `rl/radeon_vec_env.py`, LeRobot + zero-dependency native **MCAP v0** episode recorder (`ros2/tools/radeon_dataset_recorder.py`), and Foxglove Studio layout.
- **Cross-Distro RDNA2/RDNA3/RDNA3.5/RDNA4 Setup & Documentation**:
  - `scripts/setup-radeon-env.sh` (`--doctor`, `--install-deps`, `--bootstrap`) and `docs/INSTALL_AND_TROUBLESHOOTING.md`.
