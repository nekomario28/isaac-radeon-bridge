# Current status — Radeon daily-use lane / P22 first frontier / P11 next frontier

Forward-reconciled on 2026-12-08 (repository hygiene, branch/PR/docs inventory; hardware receipts remain from their exact 2026-09-16 / 2026-09-17 RX 7800 XT runs). This file is the global routing index; owner-local CURRENT files and immutable research receipts carry the detail.

## Repository & branch inventory (2026-12-08)

- Active default branch: `main` (Radeon daily-use lane, native OpenUSD 25.11 Hydra Storm dynamic shadow-map bridge, PCI-scoped ZLUDA/RADV UUID shim, Newton 1.2.1 GPU physics/cloth/fluid/RL proofs, interactive multi-physics showcase, P6–P22 local primitives, and Apache-2.0 public release).
- Local runtime status: Isaac Sim `6.2.0-rc.14+release.52805.02189a84.gl` (official 6.2.0 GA standalone) and Isaac Lab `v3.0.0` + `v3.1.0` verified live on RX 7800 XT.

### Fresh RX 7800 XT receipts on `main` (2026-12-29 — `v0.10.0`: Native Vulkan Compute Tile-Based 3DGS + USD Path-Traced Hybrid Compositing — 150–332 FPS @ 50k–200k Splats)

- **Native Vulkan 4-Pass Tile-Based EWA 3D Gaussian Splatting + Exact Bidirectional USD Z-Occlusion (`shaders/include/gaussian_splat.glsl`, `shaders/radeon-pathtracer-gs-{project,prefix,bin,raster}.comp`, `plugins/hdRadeonPathTracer/pt_gaussian_splat.cpp`, `compat/python/radeon_3dgs.py`, `scripts/probe-pathtracer-3dgs.py`, `./scripts/dev.sh 3dgs`)**:
  - **Zero-Regression Additive Architecture**: zero edits to `radeon-pathtracer.comp` or the 19 existing shaders; strictly lazy VRAM allocation (**0 bytes** VRAM and **0 dispatches** when `gaussianCount == 0`, freed cleanly on `rpt_upload_gaussians(handle, 0, ...)`). Additive C ABI `rpt_upload_gaussians` / `rpt_get_gaussian_count` (`RptGaussianDesc` 64 B) with Inria/gsplat binary `.ply` SH0+SH1 loader/writer (`compat/python/radeon_3dgs.py`).
  - **Exact Optics & Performance**: exact 2×3 world-to-pixel Jacobian from `uCam.viewProj` (`flipY` / perspective / ortho / Y-up / Z-up exact match), opacity-aware tight axis-aligned ellipse bounds, 2-level Blelloch prefix sum (up to 65,536 `16×16` tiles), tile-wide USD depth occlusion culling before LDS `2048`-entry parallel Bitonic Sort + 32-bin overflow nearest-K retention (`22,680 B` LDS), and closed-form analytical `invAcesToneMap()` linear-HDR compositing directly against 1× native `rrGbufNDBuf_` (under `wmma-rr`) or `gbufNormalDepthBuf_` (under `neural-wmma`/SVGF/TAAU).
  - **Live RX 7800 XT Measured Results (`./scripts/dev.sh 3dgs --profile`, `PATHTRACER_3DGS_HYBRID=PASS`)**:
    - **`50,000` splats @ `1280×720` (`wmma-rr`)**: **`332.1 FPS`** (`3.01 ms` total, 3DGS = **`0.695 ms`**: `proj=0.042, pref=0.007, bin=0.055, rast=0.591 ms`).
    - **`200,000` splats @ `1280×720` (`wmma-rr`)**: **`272.4 FPS`** (`3.67 ms` total, 3DGS = **`1.181 ms`**: `proj=0.090, pref=0.009, bin=0.096, rast=0.986 ms`).
    - **`50,000` splats @ `1920×1080` (`wmma-rr`)**: **`161.6 FPS`** (`6.19 ms` total, 3DGS = **`1.128 ms`**: `proj=0.119, pref=0.007, bin=0.104, rast=0.898 ms`).
    - **`200,000` splats @ `1920×1080` (`wmma-rr`)**: **`149.6 FPS`** (`6.69 ms` total, 3DGS = **`1.682 ms`**: `proj=0.164, pref=0.010, bin=0.164, rast=1.343 ms`).
    - **`50k / 200k` @ `1280×720` (`neural-wmma`)**: **`138.4 FPS`** (`7.23 ms`) / **`126.6 FPS`** (`7.90 ms`).
    - **Strict Optical Occlusion Proofs**: background 3DGS visible `L1 = 128.51` sRGB; physical USD robot occludes background 3DGS with **`RMSE = 0.0000` sRGB** (both 720p `neural-wmma` and 1080p `wmma-rr`); foreground translucent 3DGS ribbon blends smoothly in front of USD robot (`L1 = 49.16`, `blend_frac = 0.712`); `clearGaussians()` restores USD-only output (`RMSE = 0.0080` sRGB).
  - **Multi-View `rpt_render_batch` + Real-to-Sim Photogrammetry Integration into Kitless Isaac Lab (`RadeonPathTracerRendererCfg.gaussian_ply_path`, `compat/python/radeon_3dgs.py`, `scripts/demo-isaaclab-3dgs-real2sim.py`, `./scripts/dev.sh 3dgs-sim`)**:
    - Extended `gs-project.comp` (`ViewCameraData` binding 5 + `viewIdx`) and `gs-raster.comp` (`48 B` viewport/atlas push constants) to composite 3DGS natively across batched multi-view cameras (`rpt_render_batch`, Top + Eye-in-Hand Wrist cameras), raised entry cap to `16M` for raw real scans, added `.splat` + `.ply` auto-dispatch, exact SH1 rotational invariance in `transform_gaussians()`, COLMAP `cameras.json` Z-up alignment, and zero-overhead `gaussian_*` knobs on `RadeonPathTracerRendererCfg`.
    - **Live RX 7800 XT Real Full-Room Scan (`bonsai_room_7k.ply`, `240,000` splats + Kitless Isaac Lab v3.1 + Newton MJWarp Franka Panda + `wmma-rr` @ `1280×720`, `ISAACLAB_3DGS_REAL2SIM_VERIFY=PASS`)**: **`371.5 FPS`** (`2.692 ms` median, 3DGS = **`1.012 ms`**), physical cube lift **`+19.14 cm`** on invisible Newton table collider flush with the real scanned knitted tablecloth, batched 4-SPP Top + Wrist multi-view (`mv_diff_l1 = 69.78`), 720p30 Dual-View H.264 encoded via `h264_vaapi`.
  - **Rigid-Body Dynamic 3DGS Objects & Hardware `VK_KHR_ray_query` Shadow Catcher + Contact AO (`pt_gaussian_splat.cpp`, `gs-{project,bin,raster}.comp`, `RadeonPathTracerRendererCfg.gaussian_objects`, `gaussian_shadow_strength`/`ao_strength`)**:
    - Reused unused `GaussianData.colorPad.w` (`RptGaussianDesc.pad`) as `group_id` (**0 extra VRAM/splat**, ABI v5 preserved) with zero-malloc host-mapped `32 B` per-group transforms (`rpt_update_gaussian_group_transforms`) and exact per-object SH1 view-direction rotation (`transpose(Rg) * viewDir`), plus bit-31 `isDynamic` flag in `tileMaxPacked` so dynamic 3DGS objects never self-shadow against invisible proxy colliders.
    - Added deterministic 4-tap soft sun shadow + 6-tap hemisphere Contact AO inside `gs-raster.comp` via `VK_KHR_ray_query` against existing USD `uTlas` (`rpt_set_gaussian_shadow_catcher`, **0.00 ms** when disabled; only **`+0.13 ms`** @ 200k splats 720p: **`294.4 → 282.8 FPS`**, `shadow_delta = -13.62 sRGB`, `sky_delta = 0.00`; `DYNAMIC_GS_GROUP_MOVE roi_l1 = 39.85`).
    - Live Real-to-Sim demo (`250,000` splats = `240k` full room + `10k` dynamic cherry-blossom mini-bonsai bound to Newton rigid body, shadow=`0.60`, AO=`0.45`): **`347.5 FPS`** (`2.878 ms` median), Franka Panda grasps & lifts the scanned 3DGS mini-bonsai **`+19.14 cm`** (`mv_diff_l1 = 79.66`) while casting crisp grounded shadows onto the real-world purple knitted tablecloth (`DEV_AUDIT=PASS`).

### Fresh RX 7800 XT receipts on `main` (2026-12-29 — Phase 1: Vulkan WMMA Ray Reconstruction `wmma-rr` / `alu-rr` — 92–162 FPS @ Native 1080p)

- **Clean-Room 1× Native Primary G-Buffer + 0.5× Ray-Traced Illumination → 1-Pass Vulkan WMMA Ray Reconstruction (`shaders/radeon-pathtracer-{gbuf-primary,wmma-rr,alu-rr}.comp`, `plugins/hdRadeonPathTracer/rr_denoise_weights.hpp`, `scripts/train-radeon-wmma-rr.py`, `scripts/devtools/wmma_export.py`)**:
  - **Architecture**: Traces a single coherent 1× native primary ray per output pixel (`rr_gbuf_primary`, **`0.24 ms` @ 1080p**) for razor-sharp native Albedo, Normal, Depth, Roughness, Glass/Metallic, Emissive/Sky, and Motion Vectors; traces diffuse/specular GI at 0.5× with exact 4-cycle 2×2 Bayer quad subpixel offsets + 4-pass `3×3` half-res Split-NRD pre-filter (`1.27 ms` @ 1080p); fuses 4 cross-resolution scales (`2×2` joint-bilateral + 8-tap rings `r=1,2,4`) guided by the 1× G-Buffer through an `8×8` (64-lane) FP16 `VK_KHR_cooperative_matrix` `16→32→32[res]→16` MLP (`wmma_rr`, `3.12 ms`) + packed FP16 1× demodulated temporal super-resolution + optional `0.15 ms` 1× FXAA 3.11 edge AA (`ISAAC_RADEON_PT_DENOISER={rr,wmma-rr,alu-rr}`, lazy VRAM allocation = 0 MB overhead when unused).
  - **ROCm FP16 Training (`scripts/train-radeon-wmma-rr.py`)**: Trained all `2,128` FP16 parameters (including both diffuse `mlGateD` ch14 and specular `mlGateS` ch15 temporal gates) in `39 s` on RX 7800 XT ROCm across `5,171,665` real 1× G-Buffer + 0.5× path-traced pixels (5 scenes: diffuse log-L1 `0.02796 → 0.02197` [`1.27×`], specular `0.00884 → 0.00786` [`1.12×`], exported via `wmma_export.py`).
  - **Live RX 7800 XT Measured Results (Native 1920×1080 & 1280×720, 1 SPP × 12 frames)**:
    - **`warehouse_like` (1920×1080)**: **`92.1 FPS` (`10.86 ms` wall / `10.71 ms` GPU = `3.24×` faster than native 1080p `wmma` @ `28.4 FPS`, `1.54×` faster than `0.67×` `taau` @ `60.0 FPS`)**, **`PSNR = 31.65 dB`** (`+0.47 dB` *higher* than `taau` `31.18 dB`, within `0.42 dB` of native 1080p `wmma` `32.07 dB`, `Blotch8 = 4.203` better than native `wmma` `4.271`, `Flicker = 1.385`), **`wmma-rr ↔ alu-rr` RMSE = `0.05 / 255`** (`alu-rr` RDNA2 fallback **`95.0 FPS`**, `10.52 ms`).
    - **`robotics_table` (1920×1080)**: **`161.6 FPS` (`6.19 ms`)** (`alu-rr` **`170.9 FPS`**, `5.85 ms`, `2.94×` faster than native `wmma`), **`PSNR = 36.06 dB`**, `Bias = +0.15`.
    - **`cornell` (1280×720)**: **`PSNR = 31.61 dB`** (`+0.43 dB` above `taau` `31.18 dB`, `Blotch8 = 5.354` beats both `wmma` `5.835` & `taau` `5.403`), **`155–164 FPS`** warmed.
  - **Live Isaac Sim Kit Official Warehouse Verification & Bug Fixes (`probe-warehouse-mdl-pathtracer.py --skip-newton-step`, `ISAAC_RADEON_PT_DENOISER=wmma-rr`, auto `0.5×` trace)**:
    - **`full_warehouse.usd` (`1047×580`, 2 SPP)**: **`81.61 FPS` (`12.25 ms`, `+41.9%` vs `57.49 FPS` stock `realtime` SVGF)**; **`1920×1080` native output**: **`36.44 FPS` (`27.44 ms`)** @ 1 SPP / **`27.33 FPS` (`36.59 ms`)** @ 2 SPP.
    - **`small_warehouse_digital_twin.usd` (`1047×580`, 2 SPP)**: **`71.95 FPS` (`13.90 ms`, `+45.8%` vs `49.36 FPS` stock `realtime` SVGF)**; **`1920×1080` native output**: **`34.50 FPS` (`28.98 ms`)** @ 1 SPP / **`24.16 FPS` (`41.38 ms`)** @ 2 SPP.
    - Fixed inverted `inst.flags & 8u` per-triangle material lookup, removed primary-ray `evalAreaLightPrimary()` ceiling whiteout, added `Uv1Buf`/`UdimTableBuf` bindings (17 → 19) and tangent-flip vs UV-flip parity, preserved `wmma-rr`'s default `0.5×` trace scale under `QUALITY=realtime` when `renderScale` is not explicitly overridden (`hdRadeonPathTracer.cpp`), and extracted canonical shared headers `shaders/include/pt_{common,bsdf,material}.glsl` (trimming `radeon-pathtracer.comp` `3,695 → 2,989` lines and `radeon-pathtracer-gbuf-primary.comp` `422 → 246` lines).
    - Verified green: `PATHTRACER_V8_RTXRT2=PASS` (`WMMA↔ALU RMSE 0.0609/255`), `PATHTRACER_QUALITY_GATE=PASS` (`wmma_hybrid 32.49 dB`, `WMMA↔ALU RMSE 0.0543/255`).

### Fresh RX 7800 XT receipts on `main` (2026-12-29 — SmolVLA 5.8× Training Speedup, Global AOTriton Default, VA-API HW Encoding & `vla_demo` Modularization)

- **Lossless SmolVLA Frozen-VLM Vision Cache + `no_grad` VL-Prefix KV + AOTriton SDPA (`compat/python/vla_demo/smolvla_trainer.py`, `scripts/run-isaaclab-radeon.sh`)**:
  - Exploited SmolVLA's exact causal boundary (`freeze_vision_encoder=True`, `train_expert_only=True`, `att_mask == 0` on image+language tokens): precomputes frozen SigLIP `embed_image()` BF16 embeddings once per dataset (persisted to `dataset_dir/.smolvla_vcache_<sha256>.pt`, opt-out `--no-vision-cache`), runs the 176-token frozen VL prefix through all 16 VLM layers under `torch.no_grad()` using `F.scaled_dot_product_attention` (AOTriton), and keeps full autograd strictly on the 21 trainable tokens (`state_proj` + `action_expert`).
  - Promoted `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` into `run-isaaclab-radeon.sh` `ensure_ready()` so every Isaac Lab / ROCm PyTorch invocation gets Flash/Memory-Efficient SDPA by default (opt-out `=0`).
  - **Live RX 7800 XT Measured Results (`lerobot/smolvla_base` 450M, Top+Wrist `128×128`, `bs=16`)**:
    - **Training step latency**: `559.7 ms/step` → **`96.0 ms/step` (`5.83×` faster)**; exact first-step loss parity (`2.8951` vs `2.8981`, `< 0.1%` BF16 diff), disk cache hit reload in **`0.10 s`**, `600` steps completed in **`57.61 s`** (`loss 2.895 → 0.0206`).
    - **Peak VRAM**: `4.33 GB` → **`2.30 GB` (`-46.9%`)**, enabling 450M SmolVLA fine-tuning even on 8 GB Radeon GPUs / APUs.
    - **Stock Checkpoint Closed-Loop Verification**: checkpoint loaded unmodified via `SmolVLAPolicy.from_pretrained()` and passed held-out closed-loop Franka lift eval (`ISAACLAB_LEROBOT_VLA_VERIFY=PASS`, `6/8 = 75%` even with a 24-episode / 57-second run).
- **AMD Radeon VA-API VCN Hardware H.264 Video Encoding (`compat/python/vla_demo/video_io.py`, `compat/python/radeon_config.py`)**:
  - Auto-selects the highest-VRAM AMD `/dev/dri/renderD*` node (`renderD128` on RX 7800 XT), probes `h264_vaapi` at `128×128` (VCN4 minimum constraint), and encodes 720p30 `yuv420p` `+faststart` rollouts in hardware (`118+ fps` at 0% CPU encode load) with automatic fallback to `libx264` (`ISAAC_RADEON_VIDEO_ENCODER={auto,vaapi,libx264}`).
- **Monolith Modularization (`scripts/demo-isaaclab-lerobot-vla.py` 2,278 → 278 lines)**:
  - Split cleanly into `compat/python/vla_demo/{dataset_io,act_policy,smolvla_trainer,env_eval,video_io,hf_export}.py` with 100% backwards-compatible CLI and symbol re-exports (`tests/test_isaaclab_lerobot_vla.py` expanded with GQA SDPA parity, cache key, VA-API command builder, and global AOTriton tests).

### Fresh RX 7800 XT receipts on `main` (2026-12-29 — Rendering Speedup: Canonical `3×3` SVGF À-Trous, `8×8` Lockstep WMMA Tile & `ISAAC_RADEON_PT_RL_FAST=1`)

- **GPU-Profiler-Guided Bottleneck Elimination (`shaders/radeon-pathtracer-{denoise,neural-wmma,neural-alu}.comp`, `plugins/hdRadeonPathTracer/{pt_device_init,pt_render_pass,hdRadeonPathTracer}.cpp`, `radeon_pathtracer_vk.hpp`, `compat/python/radeon_config.py`, `compat/isaaclab_radeon_renderer.py`, `scripts/probe-pathtracer-v8-rtxrt2.py`)**:
  - **Canonical `3×3` SVGF À-Trous (`radeon-pathtracer-denoise.comp`)**: replaced the `5×5` (`25`-tap) inner loop with canonical SVGF `3×3` (`kKernel3 = [0.5, 0.25]`) + hoisted `(0,0)` center tap (`8` neighbor taps = `3.1×` less SSBO traffic; 5 passes `step=1,2,4,8,16` preserve the `±31 px` footprint), 5-tap cross variance pre-filter, and 6-mul `pow64Fast()`. Hardware GPU timestamp `svgf_atrous` @ 1080p dropped **`15.97 ms → 6.44 ms` (`2.48×` faster)** while raising 720p Quality Gate PSNR from `31.55 dB` to **`32.49 dB` (`+0.94 dB`)**.
  - **`8×8` Lockstep Cooperative-Matrix WMMA Tile (`radeon-pathtracer-neural-wmma.comp`, `pt_render_pass.cpp`)**: upgraded from `local_size_x = 32` (`4×4` tile with 50% Wave32 divergence) to `local_size_x = 64` (`8×8` = 64 pixels, 100% lane occupancy, shared weight load across 64 pixels in `11,264 B` LDS, subgroup-size-agnostic `for (uint tile = gl_SubgroupID; tile < 4u; tile += gl_NumSubgroups)` loop for both Wave32 and Wave64), plus hoisted center tap & `pow28Fast()` mirrored in `neural-alu.comp`. Hardware GPU timestamp `neural_wmma` @ 1080p dropped **`8.24 ms → 5.44 ms` (`1.51×` faster)** with **WMMA↔ALU RMSE = `0.0622 / 255`**.
  - **`atrous-fast` (3-pass `3×3`, `step=1,2,4`) & 1-Knob `ISAAC_RADEON_PT_RL_FAST=1` (`RadeonPathTracerRendererCfg.rl_fast`)**: defaults to `atrous-fast` + SHaRC 2-bounce GI and skips secondary ReSTIR-GI spatial / ReSTIR-Spec / default bloom (while still honoring explicit `ISAAC_RADEON_PT_*` overrides). Fixed `--profile` in `probe-pathtracer-v8-rtxrt2.py` to capture timestamps on the last warmed boost-clock loop frame.
  - **Live RX 7800 XT Measured Results**:
    - **1080p (`dev.sh gpu --profile`)**: **`PATHTRACER_V8_RTXRT2=PASS`** — Wavefront+Atrous `37.68 → 28.10 ms` (**`35.6 FPS`**, `+34%`), Wavefront+WMMA `45.54 → 33.73 ms` (**`29.7 FPS`**, `+35%`), TAAU 0.67×+WMMA `27.54 → 22.23 ms` (**`45.0 FPS`**, `+24%`), RL-Fast **`27.60 ms` (`36.2 FPS`, `1.57×` vs 4b Atrous; `svgf_atrous = 4.06 ms`)**.
    - **720p Quality Gate (`dev.sh quality`)**: **`PATHTRACER_QUALITY_GATE=PASS`** — `wmma_hybrid = 21.98 ms` (faster than `alu_hybrid 22.64 ms`), `PSNR = 32.49 dB`, `wall = 0.22`, `floor = 0.56 (-0.5)`, `glass = 0.84 (2.0)`, `taau_067_wmma = 10.98 ms (91.1 FPS)`.
    - **Shader Lab (`960×540`, `--moving`)**: `warehouse_like` WMMA `PSNR 30.23 dB / Bias -0.05 / Flicker 1.889 / 96.4 FPS` (`atrous 119.2 FPS`); `robotics_table` WMMA **`199.2 FPS`** (`5.02 ms`, `PSNR 38.23 dB`, `Flicker 1.494`).
    - **Kitless Isaac Lab (`--verify-pathtracer`)**: **`ISAACLAB_RADEON_PATHTRACER_VERIFY=PASS`** (`10/10`) — 4-env `160×160` Cartpole throughput rose from `32.2` to **`44.6 env_steps/s` (`+38.5%`)** with `ISAAC_RADEON_PT_RL_FAST=1`, `384×384` 8-SPP multi-AOV render dropped `5.194 → 3.918 ms` (`-24.6%`), identical `rgb_mean` (`177.50` vs `177.47`) and `depth_median_m` (`7.129 m`).

### Fresh RX 7800 XT receipts on `main` (2026-12-29 — Official LeRobot `v3.0` Parquet+MP4, Eye-in-Hand Wrist Camera & Official `SmolVLA` 450M ROCm Fine-Tuning + Closed-Loop Eval)

- **1-Command Official LeRobot SmolVLA 450M Pipeline (`./scripts/run-isaaclab-radeon.sh --bootstrap-lerobot` + `demo-vla all --policy smolvla --wrist-cam`)**: **`ISAACLAB_LEROBOT_VLA_VERIFY=PASS`** (zero NVIDIA GPU, zero Kit, zero privileged object pose):
  - **ROCm-safe optional bootstrap (`--bootstrap-lerobot`)**: pins the exact installed `torch==2.11.0+rocm7.1` wheel via constraints while installing `lerobot[smolvla,dataset]==0.7.1` + `pyarrow==27.0.0` (matching `torchvision==0.26.0+rocm7.1`), keeping base `--bootstrap` light and ROCm PyTorch untouched.
  - **Eye-in-Hand Wrist Camera (`--wrist-cam`) + Official LeRobot `v3.0` Dataset (`--format lerobot`)**: rigidly attached `panda_hand` wrist camera reusing the existing `RadeonPathTracerRenderer` batched Vulkan atlas (`rpt_render_batch`, zero extra VRAM), collecting **`128/128` (`100.0%`)** lifts (`10,240` frames, `59.72 s`) via official `LeRobotDataset.create` / `add_frame` / `save_episode` / `finalize` (Parquet + SVT-AV1 MP4 for `observation.images.top` & `observation.images.wrist`).
  - **ROCm Fine-Tuning (`lerobot/smolvla_base`, `450,046,176` total / `99,880,992` trainable action-expert params)**: `2,000` steps (`bs=16`, `lr=2e-4`, `chunk_size=20`, `bfloat16` AMP + `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`): **`loss 2.0749 → 0.0183`** in `1,119.48 s` (`559.7 ms/step`), **`peak_vram = 4.33 GB`** on RX 7800 XT.
  - **Held-Out Closed-Loop Vision+Language Evaluation**: **`16/16 = 100.0%` lift success** (`8/8` + `8/8`, `mean_lift_delta = +15.22 cm`, `19.31 ms` / 8-env step = `2.41 ms/env`), visually verified with dual Top+Wrist PiP in 720p30 MP4 and `docs/assets/isaaclab-smolvla-closed-loop-rx7800xt.png`, published at [`nekomario28/isaac-radeon-franka-smolvla-demo`](https://huggingface.co/nekomario28/isaac-radeon-franka-smolvla-demo).

### Fresh RX 7800 XT receipts on `main` (2026-12-29 — Developer Efficiency Toolkit, Isaac Lab `v3.2` Kitless Readiness & WMMA Neural Denoiser v2)

- **Internal Developer Efficiency Toolkit (`scripts/devtools/` via `./scripts/dev.sh`)**:
  - `dev.sh shaders`: parallel incremental `glslangValidator` + `spirv-val` across all 16 compute shaders (`403 ms` full rebuild, `~73 ms` incremental 2-shader rebuild).
  - `dev.sh xray`: zero-dependency GLSL↔C++ `PushConstants` byte parity & LDS budget verifier (`16/16` shaders, `CODE_XRAY_SHADERS=PASS`), `HD_RADEON_*`/`ISAAC_RADEON_*` inventory, Python/C++/GLSL symbol range index, and Isaac Lab `v3.0→v3.2` API audit.
  - `dev.sh shader-lab`: persistent 256-SPP MC Ground-Truth cache across 3 scenes (`cornell`, `warehouse_like`, `robotics_table`), orbital moving-camera temporal flicker metrics, and 4-panel visual A/B diff + zoom PNG sheets.
  - `dev.sh upstream` & `dev.sh exp`: Isaac Lab / `ovstage` / `ovphysx` / ZLUDA snapshot+diff + live 15-item upstream PR/issue tracker, plus gitignored `.dev-runs/ledger.jsonl` experiment comparator.
- **Track B — Isaac Lab `v3.2` Kitless Readiness & Batched Vision-RL Optimization (`compat/isaaclab_radeon_renderer.py`, `scripts/probe-isaaclab-radeon-pathtracer-renderer.py`)**:
  - Cached batched camera projection matrices when camera poses/intrinsics are static across steps (`last_render_ms = 0.456 ms` on 4-env `160×160` Cartpole), extended dynamic USD material sync to cover `ior`/`opacity`/`coat_weight`/`coat_roughness`, and migrated `write_joint_state_to_sim` to `write_joint_state_to_sim_index` with v3.0 fallback (`ISAACLAB_RADEON_PATHTRACER_VERIFY=PASS`, `10/10`, zero deprecation warnings).
- **Track C — WMMA Neural Denoiser v2 (`16→32→32 [residual]→16`, `2,128` FP16 params + Motion-Reprojected Temporal Stabilization)**:
  - Upgraded `radeon-pathtracer-neural-{wmma,alu}.comp` + `PathTracerEngine` (`14` SSBO bindings, dedicated `neuralHistBuf_[2]` + `neuralParity_`) with 8× `16×16×16` FP16 `coopMatMulAdd` tiles (`6,592 B` LDS) and neighborhood-clamped motion-reprojected temporal stabilization (learned gate ch 14, max `0.65`).
  - Trained in ROCm PyTorch on **5,171,665** real RX 7800 XT path-traced pixels across 5 scenes (`cornell_spheres`, `industrial_blocks`, `small_aperture_gi`, `warehouse_aisle`, `robotics_table`) with energy-conserving diffuse/specular split and zero-bias regularization:
    - `warehouse_like` (`960×540`): `Lap 1:1 = 1.329` (**`-24.8%`** vs À-Trous `1.767`, **`-6.3%`** vs WMMA v1 `1.419`), `Blotch8 = 7.547` (beats v1 `7.575` & À-Trous `7.602`), `Flicker = 1.842` (**`-17.3%`** vs À-Trous `2.229`), `Bias = +0.30`, `TAAU + WMMA v2 = 5.97 ms` (**`167.5 FPS`**).
    - `robotics_table` (`960×540`): `PSNR = 36.96 dB`, `Lap 1:1 = 1.083` (`-13.8%` vs À-Trous), `Flicker = 1.506` (`-12.2%`), `TAAU = 4.77 ms` (**`209.6 FPS`**).
    - 256-SPP MC Quality Gate (`dev.sh quality`) & `dev.sh gpu`: **`PATHTRACER_QUALITY_GATE=PASS`** (`PSNR = 31.55 dB`, `wall = 0.22`, `floor = 0.53 [-0.6]` vs À-Trous `0.72 [-1.8]`, `glass = 0.70`, **WMMA↔ALU RMSE = `0.0601 / 255`**) & **`PATHTRACER_V8_RTXRT2=PASS`** (`21.41×` noise drop). Published to [`nekomario28/isaac-radeon-wmma-denoiser`](https://huggingface.co/nekomario28/isaac-radeon-wmma-denoiser).

### Fresh RX 7800 XT receipts on `main` (2026-12-28 — Kitless Isaac Lab v3.1.0 + LeRobot Visuomotor ACT Closed-Loop Manipulation Demo)

- **1-Command End-to-End Visuomotor Policy (`./scripts/run-isaaclab-radeon.sh demo-vla all`)**: **`ISAACLAB_LEROBOT_VLA_VERIFY=PASS`** (zero NVIDIA GPU, zero Kit, zero privileged object pose given to the learned policy):
  - **Stage 1 (`collect`)**: 8-env kitless Isaac Lab v3.1.0 Franka Panda tabletop pick-and-lift (Newton MJWarp GPU physics with CUDA Graphs ON + `RadeonPathTracerRendererCfg` `neural-wmma`/`taau`/`radiance_cache="on"` Vulkan Path Tracer `128×128` zero-copy RGB) collected **`128/128` (`100.0%`)** smooth cosine-interpolated lift demonstrations (`10,240` frames, `mean_final_z = 0.592 m`), exported in a LeRobot v2.1-compatible layout (`meta/{info.json,stats.json,tasks.jsonl,episodes.jsonl}`, `data/episode_*.npz`).
  - **Stage 2 (`train`)**: Pure ROCm PyTorch (`torch 2.11.0+rocm7.1`, `bfloat16` AMP on `AMD Radeon RX 7800 XT`) trained a `749,465`-parameter `SpatialSoftmax2d` + 8×8 2D spatial-token ACT Transformer (`chunk_size=16`, 35% state-token dropout to prevent causal confusion) for `160` epochs (`loss 1.1795 → 0.0181` in `280.84 s`).
  - **Stage 3 (`eval`)**: Held-out randomized cube poses evaluated strictly closed-loop with ACT Temporal Ensembling from live Vulkan Path Tracer RGB + 9-DoF joint angles (**no cube pose input**): **`16/16 = 100.0%` lift success** (`8/8` + `8/8`, `mean_lift_delta = +16.53 cm`, `2.80 ms` per 8-env batch / `0.35 ms/env`), visually verified frame-by-frame in 720p30 1.0x real-time MP4 and `docs/assets/isaaclab-lerobot-vla-closed-loop-rx7800xt.png`, published on Hugging Face at [`nekomario28/isaac-radeon-franka-act-demo`](https://huggingface.co/nekomario28/isaac-radeon-franka-act-demo).

### Fresh RX 7800 XT receipts on `main` (2026-12-26 — Isaac Sim 7.0 Modular Stack Forward-Readiness: `ovstage 0.4.0` + `ovphysx 0.8.1` DirectGPU + Vulkan Path Tracer Bridge)

- **Live RX 7800 XT Isaac Sim 7.0 Modular Stack Probe (`scripts/probe-isaac7-ovstage-ovphysx.py`)**: **`ISAAC7_OVSTAGE_OVPHYSX_VERIFY=PASS`** (zero Kit, zero `ovrtx`, zero OptiX 9):
  - **Tier 1 Strict Kernel Audit (`ovphysx 0.8.1.45833638316` `libPhysXGpu_64.so`)**: **`61/61` modules loaded**, **`488/488` GPU kernels resolved** (`modules_ok=true`, `functions_ok=true`, `first_failure=null` — +3 new kernels beyond Isaac Sim 6.2.0's 485, all resolved cleanly on patched ZLUDA + CUDA 13.4 shim).
  - **Tier 2 Multi-Env DirectGPU Physics & Warp 1.20.1 RL Loop (`ovstage 0.4.0.1794520352` + `ovphysx 0.8.1` `active_cuda_gpus="0"`)**: **16 cloned Ant environments × 20 control steps** (`0.649 s`) with partial environment resets, GPU Warp observation/policy kernels, and exact numerical parity (**`max_obs_err = 0.0`**, **`max_action_err = 1.3e-5`**, drive targets within `1e-3`). Also verified official `hello_world.py`, `tensor_bindings.py`, `contact_binding.py`, and `clone.py` (`4/4` PASS) plus 16-env GPU free-fall (`y = -3.9101 m` after 60 steps).
  - **Tier 3 Clean-Room Vulkan Path Tracer Bridge (`libradeon_pathtracer_engine.so` v8.1)**: rendered live simulated `ovphysx 0.8.1` / `ovstage 0.4.0` poses natively via `VK_KHR_ray_query` + `VK_KHR_cooperative_matrix` FP16 WMMA at **`1280×720` / `11.55–11.99 ms` (`83.4–86.6 FPS`)**, `16,578` triangles, visually verified clean.
  - **Tier 4 Unmodified Official `ovphysx 0.8.1` Hardware CUDA Graph Capture (`rl_step_capture.py`) — NOW PASS (`2026-12-28`)**: Root-caused the earlier crash to upstream ROCm CLR bug [`ROCm/rocm-systems#17133`](https://github.com/ROCm/rocm-systems/issues/17133) (fixed in open PR [`#18491`](https://github.com/ROCm/rocm-systems/pull/18491): `hipStreamWaitEvent_common` casts `lastCapturedNodes.data()` from `hip::GraphNode**` to `hip::GraphNode*`, corrupting memory / segfaulting once a stream has captured work), plus ZLUDA `event.rs` rejecting `flags != 0`. Implemented the spec-exact explicit HIP Graph `EventRecord`/`EventWait` node emission (`hipStreamGetCaptureInfo_v2` + `hipGraphAddEvent{Record,Wait}Node` + `hipStreamUpdateCaptureDependencies(..., hipStreamSetCaptureDependencies)`) in `compat/zluda-radv-uuid-shim.c` (opt-out `ISAAC_RADEON_DISABLE_EXT_EVENT_GRAPH_FIX=1`) and submitted upstream PR [`vosen/ZLUDA#731`](https://github.com/vosen/ZLUDA/pull/731) (Patch `0011`). Official unmodified `rl_step_capture.py` now passes live on RX 7800 XT (`"20 control steps replayed from one CUDA graph over 16 environments"`, `wall_s=2.783`, `ISAAC7_OVSTAGE_OVPHYSX_VERIFY=PASS`).

### Fresh RX 7800 XT receipts on `main` (2026-12-25 — Isaac Sim 6.2.0 GA 17/17 Full Suite + Official Isaac Lab `v3.1.0` Kitless Support & v8.1 Renderer Knobs)

- **Official Isaac Sim 6.2.0 GA Full RX 7800 XT Verification (`6.2.0-rc.14+release.52805.02189a84.gl`, `Kit 110.4`, `PhysX 110.4.4`, `Warp 1.17.0`)**:
  - **Full 17-Gate Integrated Regression Suite (`./scripts/run-radeon-regression-suite.sh --full`)**: **17/17 PASS** (`passed=17 failed=0 skipped=0 total_s=442`, `RADEON_REGRESSION_SUITE=PASS`), including **11/11** unmodified official standalone examples in `official-compat` (`hello_world`, `add_cubes`, `simulation_callbacks`, `visual_materials`, `imu_sensor`, `contact_sensor`, `ros2_clock`, `isaac_sim_full_editor`, `isaac_sim_newton_editor`, `python_newton_mode`, `source_setup_python_env`), **6/6** `physx-mesh-collisions`, **6/6** `physx-gpu-cpu-parity` (`0.0 rad` determinism), `pathtracer-v72`, `storm-visual-fidelity`, `pathtracer-restir-gi`, `pathtracer-multicam-rl`, `p22-two-process-ipc`, and `nav2-closed-loop`.
  - **Tier 1 PhysX 110.4.4 Strict Kernel Check (`scripts/probe-zluda-physx-modules.py --strict-functions`)**: **`61/61` modules loaded**, **`485/485` kernels resolved** (`modules_ok=true`, `functions_ok=true`).
  - **Tier 3 Omniverse Warehouse MDL PathTracer + Newton GPU Coexistence (`./python.sh -B scripts/probe-warehouse-mdl-pathtracer.py`)**: **`WAREHOUSE_MDL_PATHTRACER_VERIFY=PASS`** — `full_warehouse.usd` **`54.80 FPS`** (`18.25 ms`), `small_warehouse_digital_twin.usd` **`48.70 FPS`** (`20.54 ms`), live Newton GPU cube drop `z=[1.9977, 1.625, 0.6144, 0.2999]`, `FABRIC_RESET_Z=2.0`, `USD_RESET_Z=2.0`, visually verified clean.
  - Updated `scripts/probe-native-sensor-binding.py` & `scripts/static-audit.sh` to Isaac Sim 6.2.0's `isaacsim.sensors.experimental.physics` version `"4.0.0"` (`carbonite_load_ok=true`, `binding_load_ok=true`, 5/5 symbols).
- **Official Unmodified Isaac Lab `v3.1.0` Kitless Support (`warp-lang==1.20.1` / CUDA 13.4, `newton==1.9.0`, `mujoco-warp==4.1.0`, `rsl-rl-lib-extras==6.0.0.2`) & v8.1 `RadeonPathTracerRendererCfg` Knobs (`compat/zluda-radv-uuid-shim.c`, `compat/isaaclab-radeon-site/sitecustomize.py`, `compat/isaaclab_radeon_renderer.py`, `compat/python/isaac_radeon_lab_frames.py`, `scripts/run-isaaclab-radeon.sh`)**:
  - Solved three CUDA 13.4 / Warp 1.20+ / hybrid PyTorch-ROCm interoperability gaps honestly with zero API spoofing:
    1. **CUDA 13.4 `libcudart_static` export table (`compat/zluda-radv-uuid-shim.c`)**: delegates to ZLUDA's real `cuGetExportTable` first; only if GUID `21318c60-9714-3248-8ca6-41ff7324c8f2` fails (and `ISAAC_RADEON_DISABLE_CUDA134_EXPORT_TABLE_FALLBACK != 1`), returns a 0-slot header `{ sizeof(void*) }`.
    2. **Warp 1.20+ `nvPTXCompiler` bypass (`compat/isaaclab-radeon-site/sitecustomize.py`)**: sets `warp.config.cuda_output = "ptx"` and routes `.ptx` loading directly to `libcuda.cuModuleLoadData` when `toolkit_version > driver_version` (`13.4 > 13.0`, opt-out `ISAAC_RADEON_WARP_PTX_DIRECT=0`).
    3. **HIP sticky-error leak guard & `LD_PRELOAD` / `RTLD_NEXT` ordering (`compat/zluda-radv-uuid-shim.c`, `scripts/run-isaaclab-radeon.sh`)**: ZLUDA's `cuFuncGetAttribute` calls `hipFuncGetAttribute` with CUDA 11.8+/13.4 cluster attributes (`>= 10`), latching `hipErrorInvalidValue` into thread-local HIP `g_lastError` and tripping the next PyTorch ROCm op (`C10_HIP_KERNEL_LAUNCH_CHECK`). The shim now resolves real HIP via `RTLD_NEXT`, returns the exact `hipErrorInvalidValue` to ZLUDA, and clears the newly-latched sticky error strictly when `attr >= 10 && rc == 1 && prev_err == 0` (opt-out `ISAAC_RADEON_DISABLE_HIP_ATTR_ERROR_GUARD=1`).
  - Updated `RadeonPathTracerRenderer` (`__init__(self, cfg, *, sim=None)`, `is_graphable = False`, `is_reset_graphable = False`, `denoiser_mode`/`upscaler`/`wavefront`/`radiance_cache` v8.1 overrides), `isaac_radeon_lab_frames.py` (`isaaclab_physx` + `isaaclab_isaacsim`), `sitecustomize.py` (`v3.1.0` `newton_optix` redirect), and `run-isaaclab-radeon.sh` (auto v3.1/v3.0 pin selection + dynamic `source/isaaclab*` editable discovery, default `ISAACLAB_TAG=v3.1.0`).
  - **Live RX 7800 XT Isaac Lab `v3.1.0` Receipts (5/5 PASS)**: `--verify` (`Isaac-Cartpole-Direct` 256-env PPO + CUDA Graph `0.0255 s`, **`5,363–5,647 steps/s`**, `31.21 s`), `--verify-vision` PASS, `--verify-pathtracer` **10/10 PASS** (`1.323 ms` 4-env `160×160` batched, `4.577 ms` `384×384` 8-SPP multi-AOV), `probe-pathtracer-v73-and-kitless-v2.py` **PASS** (`62.4 FPS` 1080p upscaled, `33.61%` BLAS compaction, `0.879 ms` refit), `probe-pathtracer-v73-adversarial.py` **PASS** (`0` FD / `0.0 MB` VRAM delta), plus live v8.1 `RadeonPathTracerRendererCfg(denoiser_mode="neural-wmma", upscaler="taau", wavefront="1", radiance_cache="on")` **`V81_CFG_KNOBS_PASS=1`** (`1.337 ms`).

### Fresh RX 7800 XT & Ubuntu 24.04 Docker receipts on `main` (2026-12-25, `v0.8.0` — `HdRadeonPathTracer v8.0` RTX-RT 2.0 Parity + Isaac Sim 6.2.0 Base + ZLUDA Upstream Consolidation)

- **4-Track `HdRadeonPathTracer v8.0` Clean-Room RTX-RT 2.0 Parity (`shaders/radeon-pathtracer*.comp` [16 shaders], `plugins/hdRadeonPathTracer/`, `scripts/train-radeon-neural-denoiser.py`, `scripts/probe-pathtracer-v8-rtxrt2.py`, `tests/test_pathtracer_v8_rtxrt2.py`)**:
  - **Track 1 (World-Space Radiance Hash-Grid Cache + 6-Mode GPU Post-FX)**: 262,144-entry camera-adaptive LOD + 6-face normal-shifted hash-grid radiance cache (`+2.51` sRGB 2-bounce GI gain at `~0.3 ms` overhead), plus 64-bin log-luminance Auto-Exposure, Karis half-res Physical HDR Bloom, and depth-aware Motion Blur.
  - **Track 2 (Motion-Vector TAAU)**: 3×3 closest-depth velocity dilation + 5-tap sharpened Catmull-Rom + YCoCg variance clipping + glass reactive mask + contrast-gated RCAS (`12.41 ms` / **`80.6 FPS`**, **`2.67×`** speedup over native 1080p À-Trous, `|mean diff|=0.29`, `lap=1.86`).
  - **Track 3 (6-Stage Wavefront Path Tracing + 16-Bucket Material/Direction SER Sort)**: `wf-{raygen,intersect,sort,shade,shadow,resolve}.comp` with `vkCmdDispatchIndirect` and dual-channel FP16 bounce-0 shadow rays (`25.90 ms` / **`38.6 FPS`**, **`1.28×`** over Megakernel `33.11 ms`; **`20.23 ms`** / **`49.4 FPS`** paired with WMMA at native 1080p).
  - **Track 4 (Specular ReSTIR + Trained FP16 Vulkan `VK_KHR_cooperative_matrix` WMMA Neural Denoiser)**: Pass 1.6 roughness-adaptive GGX glossy reuse (`0.51 ms`), parallel Wave32 4-scale `17×17` bilateral pyramid + 3-layer 16×16×16 FP16 WMMA MLP trained on **3,265,240** real RX 7800 XT path-traced pixels in ROCm PyTorch (`0.06118 → 0.02028` log-L1 = `3.02×` reduction), delivering **`3.31×`** live HF noise drop (`26.58 ms` vs `33.11 ms` 5-pass À-Trous) and **`0.107 / 255` RMSE** bit-parity with portable RDNA2 ALU (`neural-alu.comp`).
- **Isaac Sim 6.2.0 Base (PR #8 merged) & ZLUDA Upstream Consolidation (`docs/ZLUDA_UPSTREAM_PATCHES.md`)**:
  - Merged PR #8 (`thefaftek-git:isaac-sim-6.2.0-port`): app files, extension registry, Warp version, and `scripts/port/` GPU-free porting suite follow Isaac Sim 6.2.0 (`Kit 110.4`, `PhysX 110.4.4`, `Warp 1.17.0`).
  - Verified live `vosen/ZLUDA` `master` (`e9959ef`): `#707` & `#713` merged; `#711`, `#712`, `#716`, `#720`, `#721`, `#723`, `#724`, `#725` open & `MERGEABLE` (`0` conflicts); local Patch `0013` (Cargo 1.100) confirmed already fixed upstream in `llvm_zluda/build.rs:125-130`.
- **Full Verification Receipts**: `PATHTRACER_V8_RTXRT2=PASS`, `PATHTRACER_V73_KITLESS_V2=PASS` (`90.4 FPS` @ `0.67×→1080p`), `RESTIR_GI_SPATIAL_BENCH` `8/8 PASS` (`-78.2%` HF noise, `+11.45 dB` PSNR, `131.4 FPS`), `probe-radeon-pathtracer-v7-features.py` PASS, Ubuntu 24.04 Docker 16-shader plugin build PASS (zero host RPATH), `STATIC_AUDIT=PASS`, `ZLUDA_PATCH_SERIES_VERIFY=PASS`, `ruff check` PASS.

### Fresh RX 7800 XT & Ubuntu 24.04 Docker receipts on `main` (2026-12-21, `v0.7.15` — Deep Path Tracer De-Graining, Projective `1/z` SVGF, Unbiased ReSTIR-GI & Converged Auto-OIDN Gating)

- **7-Track Path Tracer De-Graining & Convergence Overhaul (`shaders/radeon-pathtracer*.comp`, `plugins/hdRadeonPathTracer/radeon_pathtracer_vk.hpp`, `hdRadeonPathTracer.cpp`)**:
  - Fixed Pass-0 SVGF variance type confusion (neighbor taps now read `moments[sIdx] / max(histLen, 1.0)` instead of `histLen`), switched oblique-floor tangent-plane depth to projective `1/z`, added Pass-0 neighbor firefly clamping (`hiDiffNb`/`hiSpecNb`), fixed the `0.045–0.09` glossy specular noise shelf (`rough < 0.025` mirrors, `< 0.04` clear glass, frosted-glass support), raised metallic specular demodulation floor (`0.08 → 0.28`) + post-demod clamp (`48.0`), switched pixel RNG to zero-collision `hashU32()`, fixed perspective camera-center Euclidean depth (`primaryCamDist`), prevented bounce-1 ReSTIR-DI emissive double-counting, normalized ReSTIR-GI `giKdAoScalar` by `P_elig = 1 - (1 - diffProb)^spp`, tightened ReSTIR-DI/GI spatial blotch radii/M-feedback, gated RCAS by `localContrast` (`0.035..0.10`), added no-op scene-sync early-out & float-tolerance camera matrix comparison (`mat4Close`) + direct `renderPass()` moving-camera auto-reset, gated `auto` CPU OIDN to converged frames with `>= 64 SPP` (eliminating `realtime` 32-SPP 106–161 ms CPU stalls & low-SPP blotches and mid-convergence 64-SPP popping), added `float()`/`int()`/`bool()` MDL default parsing, and wired `production`/`cinematic` presets.
  - **Live RX 7800 XT Before/After Quantitative Grain Metrics (`full_warehouse.usd` & `small_warehouse_digital_twin.usd`)**:
    - `digital_twin` (`1.0× realtime`, 32 SPP): `floor_right_specular` `hp2_rms 3.22 → 1.27` (**`-60.6%`**), `sp>10 96.8 → 0.0` (**`-100%`**), `sp>5 259.5 → 0.0` (**`-100%`**); mean across all 6 patches `sp>10 17.4 → 1.2` (**`-93%`**), `sp>5 59.8 → 11.7` (**`-80%`**), `16–33 px` blotch density `191.6 → 104.0` (**`-46%`**). Pure SVGF `balanced` (80 SPP, no OIDN): **`sp>10 = 0.2`**, `hp2 = 1.28` (outperforming `v0.7.14` 64-SPP OIDN `7.8` / `1.50`). `0.67× realtime`: **`0.0` speckles across all 6 patches**, `hp2 1.11 → 0.98`.
    - `full_warehouse` (`1.0× realtime`, 32 SPP): `floor_center_specular` `hp2 1.29 → 0.65` (**`-50%`**), `16–33 px` blotch density `405.3 → 11.6` (**`-97%`**); `wall_upper_flat` `hp2 0.97 → 0.63` (**`-35%`**), `sp>5 28.9 → 0.0` (**`-100%`**); `floor_right_flat` `sp>5 41.1 → 0.0` (**`-100%`**).
  - **8/8 Live RX 7800 XT Non-Regression Suite PASS**:
    - `probe-warehouse-mdl-pathtracer.py`: **`WAREHOUSE_MDL_PATHTRACER_VERIFY=PASS`** (`full_warehouse` **`52.15 FPS`** / `19.17 ms`, `digital_twin` **`42.05 FPS`** / `23.78 ms`, Newton GPU drop `z=[1.9985, 1.6358, 0.6352, 0.2999]`, `FABRIC_RESET_Z=2.0`, refreshed warehouse & MDL showcase PNGs in `docs/assets/`).
    - `probe-radeon-pathtracer-restir-gi-spatial.py`: **`8/8 PASS`** (`energy_ratio_vs_ref=1.027`, `-68.5%` HF noise vs MC, `+6.63 dB` PSNR, `0.0` light leak, `+0.09 ms`).
    - `probe-radeon-pathtracer-v7-features.py`: **`7/7 PASS`** (5/5 Vulkan→HIP zero-copy AOVs, `restir_gi` `6.67` luma / `20.02` red bleed matching 128-SPP unbiased MC ground truth `6.40` / `17.87`).
    - `probe-radeon-pathtracer-v5-restir.py`: **`PASS`** (`29.55 FPS`, `conv_fps=562.1`, `floor_hf_noise=0.269`).
    - `probe-radeon-pathtracer-mdl-advanced.py`: **`4/4 PASS`** (`aniso_log_ratio_shift=0.2582`, `sss_red_gain=0.4027`, `coat_p99_on=0.4092 vs off=0.2435`, `sheen_lum_on=0.1399 vs off=0.1139`).
    - `probe-radeon-pathtracer-v72-materialx-udim-1080p.py --spp 4`: **`8/8 PASS`**.
    - `probe-radeon-pathtracer-aovs.py`: **`8/8 AOVs PASS`**.
    - `run-isaaclab-radeon.sh --verify-pathtracer`: **`ISAACLAB_RADEON_PATHTRACER_VERIFY=PASS`** (`10/10`).
- **Ubuntu 24.04 Docker Plugin Build & Container ABI Smoke (`./scripts/build-ubuntu-pathtracer-docker.sh`)**: zero host RPATH, `-Wl,-z,defs` clean, and **`UBUNTU24_V0715_ABI_SMOKE=PASS abi_version=5`** inside `ghcr.io/nekomario28/isaac-radeon-bridge:v0.7.13`.

### Fresh RX 7800 XT & Ubuntu 24.04 Docker receipts on `main` (2026-12-21, `v0.7.14` — GPU OpenCV Distortion / C ABI v5, `isaacsim.sensors.experimental.rtx` & Replicator SDG Compat, Live ROS 2 Camera/LiDAR Topic Delivery, Newton Zero-Extent Collider Sanitization, & Path Tracer De-Graining)

- **Official Unmodified Isaac Sim 6.0.1 Sensor, Distortion, Replicator SDG, ROS 2, & Importer Verification (RX 7800 XT)**:
  - `isaacsim.sensors.experimental.rtx/camera_annotator_devices.py --test`: `EXIT=0`, **`3/3 [PASS]`** (pre-allocated Warp `cuda:0` `out=` buffers vs CPU parity for RGB, depth, and pointcloud).
  - `isaacsim.sensors.experimental.rtx/camera_opencv_pinhole.py --test` & `camera_opencv_fisheye.py --test`: `EXIT=0`, GPU OpenCV radial/tangential & equidistant fisheye PNG renders visually verified (`217,777 B` / `543,990 B`).
  - `isaacsim.sensors.experimental.rtx/camera_tiled.py --test`: `EXIT=0`, 2×2 tiled & per-camera batched RGB/depth PNGs verified zero seam bleed.
  - `isaacsim.replicator.examples/sdg_getting_started_01.py --test` (no extra env vars): `EXIT=0`, **`[SDG][Test][PASS]`** with real `rgb_*.png`, `bounding_box_2d_tight_*.npy`, labels & prim-path JSONs.
  - **Live ROS 2 Separate-Process `rclpy` Subscriber Delivery**:
    - `isaacsim.ros2.bridge/camera_periodic.py --test`: `EXIT=0` (real Session-Layer `UsdRender.Product` prim resolved cleanly by `OgnIsaacCreateRenderProduct` & `OgnROS2CameraInfoHelper`); separate `rclpy` subscriber received `/rgb` (`1280×720` `rgb8`, `2,764,800 B`), `/depth` (`32FC1`, `3,686,400 B`), and `/camera_info` (`plumb_bob`, `fx=1462.86`).
    - `isaacsim.ros2.bridge/rtx_lidar.py --test`: `EXIT=0`; separate `rclpy` subscriber received `/point_cloud` (`18` msgs, `5,760` pts `x,y,z,intensity`, `92,160 B`) and `/scan` (`18` msgs, `360` rays, `319` valid hits, `min_r=5.46 m`).
  - **Newton `small_warehouse_digital_twin.usd` GPU Play**: **`NEWTON_DIGITAL_TWIN_PLAY=PASS`** — `isaac.radeon.stage.autoroute` auto-sanitized `6` degenerate zero-extent colliders in the USD Session Layer (source USD unmodified) and stepped 25 Newton GPU physics ticks cleanly.
  - **Official Importers**: `urdf_import.py --test` (`1 succeeded, 0 failed`, `carter.urdf -> carter.usda`) and `mjcf_import.py --test` (`1 succeeded, 0 failed`, `nv_ant.xml -> nv_ant.usda`).
- **Path Tracer Graininess Root-Cause Fixes (`shaders/radeon-pathtracer*.comp`, `plugins/hdRadeonPathTracer/radeon_pathtracer_vk.hpp`, `oidn_denoiser.hpp`)**:
  - Fixed 5 non-intentional grain root causes (macro-blended normal-map G-buffer, glossy dielectric specular floor, SVGF sentinel hitDist & mirror/glass smoothstep guards, noise-guarded RCAS + full scaled-frame FXAA + Catmull-Rom OIDN upscale, and 5-pass A-Trous through 64 SPP), reducing warehouse floor high-frequency noise by ~37% with zero FPS regression (`full_warehouse.usd` & `small_warehouse_digital_twin.usd` showcase PNGs refreshed and visually inspected).
- **Ubuntu 24.04 Docker Plugin Build & Container ABI Smoke (`./scripts/build-ubuntu-pathtracer-docker.sh`)**: zero host RPATH, `-Wl,-z,defs` clean, and **`UBUNTU24_V0714_ABI_SMOKE=PASS abi_version=5`** inside `ghcr.io/nekomario28/isaac-radeon-bridge:v0.7.13` (verified symbols `rpt_set_camera_distortion`, `rpt_set_camera_clip_range`, `rpt_aov_generation`, `rpt_device_pci_bus_id`).

### Fresh RX 7800 XT & Ubuntu 24.04 Docker receipts on `main` (2026-12-21, `v0.7.13` — Omniverse Warehouse MDL/UE4 Real-Time Vulkan Path Tracing, 1024 Bindless Textures + Stage Reclamation, Content-Hash BLAS Dedup, & Newton GPU Coexistence)

- **Omniverse Warehouse MDL Path Tracing + Newton GPU Visual Coexistence (`./python.sh -B scripts/probe-warehouse-mdl-pathtracer.py`, `compat/apps/isaacsim.exp.full.newton.kit`, `1047×580` `realtime` preset)**: **`WAREHOUSE_MDL_PATHTRACER_VERIFY=PASS`**
  - `full_warehouse.usd` (`3,471` MDL materials, `131` remote S3 textures, `141` deduplicated BLASes): moving-camera **`52.78–56.88 FPS`** (`17.58–18.94 ms/frame`), aisle/overview captures visually verified with cardboard boxes, glowing ceiling fixtures, orange traffic cones, yellow wet-floor signs, and aisle signage.
  - `small_warehouse_digital_twin.usd` (`100` MDL materials, `125` remote textures, `117` deduplicated BLASes): moving-camera **`45.80 FPS`** (`21.83 ms/frame`) with live empty-stage texture reclamation (`maybeReclaimTexturesOnEmptySceneLocked()` reclaimed all `131` `full_warehouse.usd` textures cleanly on stage switch instead of accumulating to `256`).
  - Live Newton MuJoCo-Warp GPU (`cuda:0` via ZLUDA) + `HdRadeonPathTracer` coexistence in the same Kit process: 0.6 m orange cube dropped from `z = 2.0 m` settled at **`z = 0.2999 m`** (`[1.9985, 1.6358, 0.6352, 0.2999]`, `0.1 mm` vs exact `0.3000 m`), visually confirmed in `HdRadeonPathTracer` (`orange_top: 13,716 → 0`, `orange_bot: 0 → 14,144` with contact shadow), and cleanly restored on `tl.stop()` (`FABRIC_RESET_Z=2.0`, `USD_RESET_Z=2.0`, clean Session Layer).
- **Ubuntu 24.04 Docker Plugin Build & Container ABI Smoke (`./scripts/build-ubuntu-pathtracer-docker.sh`)**: zero host RPATH, all required OpenUSD libs (`usd_ar`, `usd_sdr`, `usd_usd`, `usd_usdShade`, `usd_usdUtils`) linked with `-Wl,-z,defs`, and **`UBUNTU24_V0713_ABI_SMOKE=PASS abi_version=4`** inside `ghcr.io/nekomario28/isaac-radeon-bridge:v0.7.12`.
- **Honest scope note**: arbitrary custom MDL expression graphs remain unsupported (covers OmniPBR / OmniGlass / OmniSurface presets, UE4 warehouse functions, and inline `let { texture_2d(...) }` patterns); upstream Newton 0.6.1 rejects zero-extent Box colliders authored in `small_warehouse_digital_twin.usd` (`Only plane shapes are allowed to have a size of zero`).

### Fresh RX 7800 XT, RDNA2 APU & Docker receipts on `main` (2026-12-21, `v0.7.12` Release Candidate — 17/17 Full Regression + Visual Shader/OIDN Fixes + 6/6 PhysX 5 GPU-vs-CPU Parity + C/C++/Py Trace & ABI v4 BDF Coherence)

- **Full 17-Gate Integrated Regression Suite (`./scripts/run-radeon-regression-suite.sh --full --check-baseline`)**: **17/17 PASS** in `369 s` (`failed=0`, `skipped=0`, `REGRESSION_RECEIPT_GUARD` `errors=[]`), covering all 4 offline gates (`static-audit`, `pytest`, `zluda-patches` 13 legacy + 10 `master`, `doctor-json`) and all 13 live RX 7800 XT hardware gates (`kitless-pathtracer`, `pathtracer-v73-kitless-v2`, `pathtracer-v73-adversarial`, `isaaclab-cuda-graph`, `physx-mesh-collisions`, `physx-gpu-cpu-parity`, `pathtracer-v72`, `official-compat`, `storm-visual-fidelity`, `pathtracer-restir-gi`, `pathtracer-multicam-rl`, `p22-two-process-ipc`, `nav2-closed-loop`).
- **PhysX 5 GPU (ZLUDA) vs CPU 1-to-1 Parity & Determinism (`scripts/probe-physx-gpu-vs-cpu-parity.py`, gate `physx-gpu-cpu-parity`)**: **6/6 PASS** (`cuda:0` via Warp/ZLUDA vs local host `cpu`; explicitly not an NVIDIA GPU reference):
  - `ballistics_and_bounce`: max pos error `2e-6 m`, apex error `0.0 m` (`0.8524 m`);
  - `friction_sliding`: max pos error `6.4e-5 m`, final `x` error `4e-5 m`;
  - `stacked_boxes_and_contacts` (4-box stack): max box error `0.000458 m`, vertical contact force `39.323 N` vs CPU `39.249 N` (`0.188%` rel err; expected `39.240 N`);
  - `articulation_drive_and_pendulum`: `q0` RMSE `0.000121 rad`, `q1` RMSE `0.011003 rad`, max joint error `0.024939 rad`;
  - `mesh_convex_decomp_vs_trimesh`: final `z` error `1e-5 m`, radial error `2e-5 m`, early free-fall RMSE `0.0 m`;
  - `gpu_determinism_repeat` (2 fresh GPU subprocesses): max joint diff `0.0 rad`, max vel diff `0.0 rad/s`.
- **Rendering / Shader / OIDN Visual Defect Fixes & Live PNG Verification (`shaders/radeon-pathtracer*.comp`, `plugins/hdRadeonPathTracer/`)**:
  - Clamped Catmull-Rom + RCAS taps to per-tile trace bounds and fixed `enableAa == 0` scaled upscale (`TILED_2X2_SCALED_SEAM_AND_FXAA_OFF_VERIFY=PASS`, visually verified zero cross-tile bleed on 2×2 `0.67`-scaled PNGs), fixed OIDN trace-resolution staging/scratch + NaN sanitization (1080p `@0.67` glass/chrome & MaterialX/Multi-UV/UDIM PNGs visually verified clean), added `sanitizeRadiance()` across all 4 shader stages, and fixed ReSTIR-GI first-moment accumulation (`RESTIR_GI_SPATIAL_BENCH` 8/8 PASS, `-66.0%` HF noise vs MC, `+8.50 dB` PSNR, `0.0` light leak).
- **Unified C/C++/Python Trace, Typed Env Hygiene, ABI v4 PCI BDF Coherence, & ZLUDA Patch `0013` (`compat/radeon_trace.h`, `compat/radeon_env.hpp`, `compat/python/radeon_config.py`, `compat/zluda-upstream-patches/0013-*`)**:
  - Verified live on RDNA2 APU (`1002:13c0`, `0000:73:00.0`, `LIVE_RDNA2_APU_VERIFY=PASS`, `cross_gpu_rejected=True`) and ROS 2 Rolling Docker (`ROS2_ROLLING_TWO_PROCESS_BUFFER_BACKEND_ROUNDTRIP=PASS`, `ROS2_ROLLING_P21_RETIRE_LOAN_REJECTION=PASS`, `ROS2_ROLLING_COLCON_PLUGINLIB_ROUNDTRIP=PASS`).

### Fresh RX 7800 XT, RDNA2 APU & Hosted CI receipts on `main` (2026-12-21 — Upstream ZLUDA 10/10 PRs + OIDN `#312`, Hosted P22 Two-Process Qualification, Multi-Gen Unified Memory, & Structural Bug-Prevention Architecture)

- **Upstream Submissions Completed (`compat/zluda-upstream-master-prs/`, `docs/ZLUDA_UPSTREAM_PATCHES.md`)**:
  - All **10/10** PR-eligible `vosen/ZLUDA` `master` patches are now submitted upstream: **2 merged** (`#707`, `#713`) and **8 open `MERGEABLE`** (`#711`, `#712`, `#716`, `#720`, `#721`, `#723` stream-ordered mempools, `#724` external semaphore interop, `#725` graph mem alloc/free + capture deps + `AUTO_FREE_ON_LAUNCH` race guard).
  - Filed upstream Intel OIDN issue [`RenderKit/oidn#312`](https://github.com/RenderKit/oidn/issues/312) documenting RDNA3 (`gfx1101`) `ck_conv_wmma` non-deterministic corruption vs clean RDNA2 (`gfx1036`) `ck_conv_dl`.
- **Hosted P22 `rosidl::BufferBackend` & Multi-Gen Radeon Hardening (`docs/CURRENT_P22_FRONTIER.md`, `docs/HARDWARE_COMPATIBILITY_MATRIX.md`, `scripts/verify-ros2-rolling-colcon-docker.sh`, `plugins/hdRadeonPathTracer/radeon_pathtracer_vk.hpp`, `scripts/common-env.sh`)**:
  - Hosted pinned ROS 2 Rolling provenance workflow (`.github/workflows/p22-rolling-rootfs-provenance.yml`, run [`50641441327`](https://github.com/nekomario28/isaac-radeon-bridge/actions/runs/50641441327)) is **SUCCESS**; `verify-ros2-rolling-colcon-docker.sh` now validates true `fork()` two-process `rosidl::BufferBackend` `AF_UNIX` `SCM_RIGHTS` + `SO_PEERCRED` byte-exact roundtrip and P21 `retire_loan()` stale-token rejection in Hosted CI.
  - Added RDNA4 (`7552` RX 9070 GRE) and RDNA3.5 Krackan Point (`1114` `gfx1152`) PCI IDs, `makeBuffer()` `VK_ERROR_OUT_OF_DEVICE_MEMORY` unified-memory GTT fallback, and verified live on RDNA2 APU (`1002:13c0`, `RADV RAPHAEL_MENDOCINO`, `is_igpu=1`, auto `render_scale=0.50`, `aov_gen=1`, `render_ms=2.80`, `fd_delta=0`).
- **Structural Bug-Prevention Architecture (`plugins/hdRadeonPathTracer/radeon_pathtracer_capi.h`, `compat/python/radeon_config.py`, `compat/radeon_pathtracer_tensor_bridge.py`, `compat/isaaclab_radeon_renderer.py`, `docs/research/ARCHITECTURAL_HARDENING_AND_GHOST_COMPARISON.md`)**:
  - Eliminated cross-language ABI drift with canonical `radeon_pathtracer_capi.h` + load-time `rpt_abi_version()` / `rpt_struct_sizes()` handshake + offline header↔ctypes parity test.
  - Exposed C++ `PathTracerEngine::renderTargetGen_` via `rpt_aov_generation()` and `hdRadeonPathTracerAovGeneration()` so Python/HIP external-memory caches key on exact Vulkan reallocation generations instead of tuple heuristics.
  - Consolidated all Python `hipImportExternalMemory` / `hipExternalMemoryGetMappedBuffer` callers into one canonical `import_external_memory_aov_fd()` authority with unconditional FD close and `MappedAovHandle.to_cpu_numpy()` safe readback.
  - Centralized typed `ISAAC_RADEON_*` env parsing and opt-in zero-overhead JSONL decision tracing (`ISAAC_RADEON_TRACE_LOG`) in `compat/python/radeon_config.py`.

### Fresh RX 7800 XT receipts on `main` (2026-12-20, `v0.7.12` — Phase 6–10: `HdRadeonPathTracer v7.3`, Kitless Renderer v2, 8/8 Replicator SDG Annotators, P22 DMA-BUF Two-Process IPC, Nav2 Closed-Loop, & 15-Gate Regression Runner + Receipt Guard)

- **`HdRadeonPathTracer v7.3` & Kitless `RadeonPathTracerRenderer v2` (`plugins/hdRadeonPathTracer/`, `shaders/radeon-pathtracer-aa.comp`, `compat/isaaclab_radeon_renderer.py`, `compat/radeon_replicator_annotators.py`, `scripts/probe-pathtracer-v73-and-kitless-v2.py`)**:
  - **1080p Catmull-Rom + RCAS Spatial Upscaling (`rpt_set_render_scale` / `ISAAC_RADEON_PT_RENDER_SCALE`)**: traces at configurable `0.5–1.0` internal scale (`width_×height_`), upscales to full `outWidth_×outHeight_` via 16-tap bicubic Catmull-Rom + RCAS sharpening in `radeon-pathtracer-aa.comp`, and reports exact per-AOV dimensions (`aovWidth`/`aovHeight`) across `rpt_export_aov_fd` and `hdRadeonPathTracerExportAovFd`. Live RX 7800 XT (`PATHTRACER_V73_KITLESS_V2=PASS`): native 1080p **`18.82 ms` (`53.1 FPS`)** → upscaled `0.67→1080p` **`9.63 ms` (`103.8 FPS`, `1.95×` speedup)**.
  - **Vulkan BLAS Compaction (`VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR` + `VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR`)**: live RX 7800 XT RADV BVH compaction saves **`33.61%` BVH VRAM** (`1,366,848 B → 907,392 B`, even alongside an uncompacted deformable mesh), surfaced via `rpt_get_stats_v2` and Hydra `GetRenderStats()`.
  - **Deformable Mesh / `UsdSkel` In-Place BLAS Refit (`rpt_update_mesh_vertices`)**: updates GPU vertex buffer, recomputes smooth vertex normals, and executes `VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR` in **`0.808 ms`** on a 2,450-triangle cloth mesh (`blas_refits=1`, `blas_builds` unchanged, measured depth shift `3.2322 m → 2.9412 m`).
  - **Zero-Rebuild Domain Randomization API (`rpt_update_materials` / `rpt_update_lights`) & 2D PBR Texture Extraction**: updates GPU materials SSBO and lights/dome HDRI yaw in-place with `0` BLAS rebuilds (`sphere_rgb_delta=1.0168`), extracts connected USD `UsdUVTexture` / MaterialX 2D albedo/normal/roughness/metallic/opacity/emissive/AO maps (`box_rgb_std=0.2612`), and adds GPU-accelerated dynamic transform sync + `SEMANTIC_SEGMENTATION` LUT.
  - **AMD-Native Replicator SDG Annotator Compatibility Layer (`compat/radeon_replicator_annotators.py`)**: produces all **8/8** standard Replicator annotators (`rgb`, `distance_to_camera`, `distance_to_image_plane`, `normals`, `instance_id_segmentation`, `semantic_segmentation`, `bounding_box_2d_tight`, `bounding_box_3d`) directly from `HdRadeonPathTracer` Vulkan AOVs with explicit `backend="HdRadeonPathTracer-Vulkan"` (and GPU-clone-first ROCm external-memory readback safety).
  - **Multi-Camera (Wrist + Overhead) Zero-Copy RGB-D Manipulation Vision-RL**: single-submit 2-view batched atlas `(2, 4, 256, 256)` on `cuda:0` driving a 7-DoF PyTorch ROCm CNN policy (`loss 0.18098 → 0.04647`).
- **Production Robotics E2E, P22 Two-Process DMA-BUF IPC, & Multi-Gen Radeon Auto-Tuning (`scripts/common-env.sh`, `scripts/run-p22-two-process-ipc.sh`, `scripts/run-p22-phase2-same-allocation.sh`, `scripts/probe-nav2-closed-loop-radeon.py`)**:
  - **P22 Two-Process Vulkan/DMA-BUF IPC (`run-p22-two-process-ipc.sh`)**: live RX 7800 XT **PASS** (`memory_handle_kind="dma-buf"`, `distinct_os_processes=true`, `descriptor_wire_bytes=118`, `payload_bytes_copied_over_wire=0`, `verified_points=4096/4096`, `timeline_roundtrip_1_to_2=true`, `p21_loan_retired=true`, `stale_token_rejected_after_retire=true`) + **P22 Phase 2 Same-Allocation Parity (`run-p22-phase2-same-allocation.sh`)**: **PASS** (`PREFLIGHT`/`SHADER`/`BACKEND_BUILD`/`UNIT` all PASS). (Hosted GitHub Actions Gate A+B `rosidl::BufferBackend` requalification remains honestly tracked as Hosted-blocked in `docs/CURRENT_P22_FRONTIER.md`.)
  - **ROS 2 Nav2 Closed-Loop Reactive Navigation (`probe-nav2-closed-loop-radeon.py`)**: live RX 7800 XT **PASS** (`nav2_closed_loop_pass=true`, `clock_msgs=101`, `odom_msgs=101`, `scan_msgs=17`, `cmd_sent=210`, detected wall at `1.232 m`, turned `+70.5°`, cleared to `8.0 m`, traveled `1.086 m` in `7.97 s`).
  - **Multi-Gen Radeon Auto-Tuning**: tier-aware `ISAAC_RADEON_PT_RENDER_SCALE` (`1.0` for RDNA3/4 dGPU, `0.75` for RDNA3.5 Strix Halo APU, `0.50` for RDNA2 iGPU, never overriding explicit user settings).
- **CI Regression Receipt Guard, 15-Gate Integrated Runner, ZLUDA Dual-Series Verifier, & Prebuilt Provenance (`scripts/run-radeon-regression-suite.sh`, `scripts/check-regression-receipt.py`, `ci/rx7800xt-regression-baseline.json`, `scripts/verify-zluda-upstream-patch-series.sh`, `scripts/package-prebuilt-bundle.sh`)**:
  - Extended `run-radeon-regression-suite.sh` to **15 gates** (`4` `--offline` / `9` `--quick` / `15` `--full`) with `--check-baseline` receipt validation against `ci/rx7800xt-regression-baseline.json` (enforcing exact SHA, zero failures/skips, required gate closure, and duration bounds).
  - Extended `verify-zluda-upstream-patch-series.sh` to validate BOTH the legacy 12-patch series and the 10 staged `vosen/ZLUDA` `master` patches (`compat/zluda-upstream-master-prs/`).
  - Extended `package-prebuilt-bundle.sh` manifest with `git_sha`, `kitless_pathtracer_engine`, and `pathtracer_spirv_count`.

### Fresh RX 7800 XT & Multi-GPU RDNA2 receipts on `main` (2026-12-20, Phase 3–4: ZLUDA Upstream `master` Patch `0010`, RDNA2 iGPU Hardware Smoke, Sustained E2E Soaks, & Hardware Report Tooling)

- **Phase 3 — Upstream `vosen/ZLUDA` `master` Patch `0010` Staged & Live RX 7800 XT Verified (`compat/zluda-upstream-master-prs/0010-zluda-implement-graph-mem-alloc-free-and-capture-deps.patch`, `docs/ZLUDA_UPSTREAM_PATCHES.md`)**:
  - Authored and staged upstream-ready Patch `0010` directly against `vosen/ZLUDA` `master` (`e9959ef`), wiring `cuGraphAddMemAllocNode`, `cuGraphMemAllocNodeGetParams`, `cuGraphAddMemFreeNode`, `cuGraphMemFreeNodeGetParams`, `cuStreamUpdateCaptureDependencies{,_ptsz,_v2,_v2_ptsz}`, and the ROCm HIP `hipGraphInstantiateFlagAutoFreeOnLaunch` paired-node async replay guard (`AUTO_FREE_SYNC_EXECS`).
  - Formatted with `rustfmt --edition 2021`, verified `git apply --check --whitespace=error` cleanly on `e9959ef`, and passed live on RX 7800 XT (`cargo test -p zluda --lib graph_mem_alloc_free_capture_deps_and_auto_free_replay_zluda`: **`1 passed; 0 failed` in `0.02 s`** across 16 consecutive `AUTO_FREE_ON_LAUNCH` launches). All 10 PR-eligible upstream patches (`0001`–`0010`) are now staged & GPU-tested.
- **Phase 4.1 — Live Multi-GPU RDNA2 iGPU (`1002:13c0`, `gfx1036`, `RADV RAPHAEL_MENDOCINO`, 2 CUs) Hardware Smoke (`docs/HARDWARE_COMPATIBILITY_MATRIX.md`)**:
  - Verified native Vulkan Ray-Query Path Tracer (`libradeon_pathtracer_engine.so`) end-to-end on RDNA2 iGPU via `ISAAC_RADEON_VK_DEVICE=1002:13c0`: upload + 4 deduplicated BLAS builds = `6.27 ms`, `640×360` 2 SPP = **`73.91 ms`**, **4-env `320×320` batched atlas** = **`29.52 ms` (`33.9 FPS`)**, in-place TLAS update = **`0.253 ms`**, `VK_KHR_external_memory_fd` `OPAQUE_FD` export = **`true` (`819,200` bytes)**, OIDN CPU fallback OK.
  - Documented live RDNA2 `gfx1036` ROCm/HIP pitfalls: PyTorch ROCm lacks `gfx1036` kernels (`hipErrorInvalidImage`), `HSA_OVERRIDE_GFX_VERSION=10.3.0` hides the device under host ROCm 10.2 HIP or yields zeroed tensors on bundled PyTorch HIP, and ZLUDA compiles & runs Warp eager + CUDA Graph kernels on `gfx1036` but H2D KFD memcpy is non-coherent/zeroed — confirming why automatic dGPU isolation (`isaac_radeon_detect_hip_dgpu_index()` + `MESA_VK_DEVICE_SELECT`) is essential on dual-GPU Ryzen 7000/9000 hosts.
- **Phase 4.2 — Live RX 7800 XT Sustained E2E Robotics Soaks**:
  - **Kitless 16-env Vision-RL (`Isaac-Cartpole-Camera-Direct`, `160×160` RGB, `use_cuda_graph=True`, 200 steps / 3,200 env-steps)**: **`1,259.5 env-steps/s`** (`2.54 s`, median step `12.33 ms`, batched `640×640` Vulkan PathTracer atlas **`1.217 ms` median** / `1.732 ms` p95, `blas_builds: 1→1`, `tlas_updates_delta=200`, **`0.0 MB` VRAM delta** `2299.46→2299.46 MB`, `0` NaN/Inf).
  - **Full Isaac Sim 6.0.1 Kit + GPU PhysX 5 + 8 Dynamic Articulations + TriangleMesh Floor Collider + 256 `UsdGeom.PointInstancer` (`VtQuathArray`) + `HdRadeonPathTracer v7.2` (1280×720, `balanced` 4 SPP, 300 frames)**: **`77.0 avg FPS`** (`3.90 s`, median `3.79 ms`, p95 `40.78 ms`, all 8 dynamic articulations settled on floor at exact `z=0.225 m`, **`-3.73 MB` VRAM delta** `2929.95→2926.22 MB`, **`0` `rc=600` / page faults / crashes**).
- **Phase 4.3 — Community Hardware Report Tooling (`scripts/setup-radeon-env.sh`, `.github/ISSUE_TEMPLATE/hardware_report.yml`, `docs/HARDWARE_COMPATIBILITY_MATRIX.md`)**:
  - Added `./isaac-sim.compatibility_check.sh --report` (copy-pasteable Markdown report with bridge version/SHA, kernel, Mesa RADV, ROCm version, GPU table, component readiness including kitless `libradeon_pathtracer_engine.so`, and active env overrides) plus extended `--json` telemetry, updated the GitHub hardware report issue template, and recorded both RX 7800 XT (RDNA3) and Ryzen 9800X3D iGPU (RDNA2) live receipts in the compatibility matrix.

### Fresh RX 7800 XT receipts on `main` (2026-12-20, Phase 1–2: Batched Multi-Env Kitless Atlas Rendering, Warehouse-Scale PointInstancer Optimization, & GPU PhysX Multi-Robot Profile)

- **Kitless Isaac Lab `RadeonPathTracerRenderer` Multi-Env Atlas Batching & USD PBR/HDRI Extraction (`plugins/hdRadeonPathTracer/radeon_pathtracer_vk.hpp`, `radeon_pathtracer_capi.cpp`, `shaders/radeon-pathtracer*.comp`, `compat/isaaclab_radeon_renderer.py`)**:
  - Added single-submit multi-view tiled atlas rendering (`GpuViewCamera`, binding `36` `ViewCamerasBuf`, `PathTracerEngine::renderMultiViewPass`, C ABI `rpt_render_batch`, vectorized `build_camera_matrices_glsl_batch`, `batch_views=True` default) with strict tile-clamped neighborhoods across ReSTIR-DI/GI, SVGF/A-Trous denoising, and FXAA so independent RL environments never bleed across tile edges.
  - Added USD `DomeLight` HDRI equirectangular texture extraction/upload and full USD PBR material extraction (`UsdPreviewSurface` / MaterialX / OmniPBR roughness, metallic, IOR, transmission, clearcoat, emissive) into `RptMaterialDesc`.
  - Live RX 7800 XT **10/10 PASS** (`./scripts/run-isaaclab-radeon.sh --verify-pathtracer`, `ISAACLAB_RADEON_PATHTRACER_VERIFY=PASS`): Cartpole-Camera 4-env `160×160` **`71.0 env-steps/s`** (`0.355 ms` batched atlas GPU render, `blas_builds: 1→1`, `tlas_updates=21`, `1,866` moving pixels); `384×384` 8-SPP + SVGF 5-AOV showcase **`1.922 ms` GPU** (`normals_mean_len=1.0`, `depth_median_m=7.058`).
- **Warehouse-Scale `PointInstancer` Profiling, Thread-Safe `HdRadeonInstancer`, & Zero-Leak In-Place TLAS (`plugins/hdRadeonPathTracer/hdRadeonPathTracer.cpp`, `radeon_pathtracer_vk.hpp`, `radeon_pathtracer_capi.cpp`)**:
  - Fixed a live-reproduced TBB multi-prototype `UsdGeom.PointInstancer` SIGSEGV in `HdRadeonInstancer::ComputeInstanceTransforms` caused by concurrent non-const `VtArray::operator[]` (`_DetachIfNotUnique()`) races across Hydra worker threads; made `ComputeInstanceTransforms` `const` + `cdata()` + `mutable std::mutex`-synchronized, added `VtQuathArray` / `VtQuatfArray` / `VtQuatdArray` orientation support, fixed row-vector `S * R * T * I * X` multiplication order, and added nested parent instancer composition (`GetParentId()`).
  - Eliminated duplicate CPU vertex/index/normal/UV copies for shared nonzero `geometryKey` prototypes in both Hydra (`populatedGeomKeys`) and C ABI (`seenGeomKeys`), added zero-allocation `rebuildTlasInPlace()` + leak-free `buildTlas()` teardown, and gated triangle-material / display-color SSBO flushes (`triMatDirty`, `dcDirty`) on actual changes.
  - Live RX 7800 XT warehouse measurements:
    - Standalone `libradeon_pathtracer_engine.so` **2,048 instances / 3.10M instanced triangles / 6 unique prototypes / 12 RectLights**: upload + BLAS/TLAS build **`4.43 ms`** (**`6` BLAS builds**, `+7.5 MB` geometry/BVH VRAM), **200 consecutive dynamic TLAS updates** = **`0.219 ms` median** (`p95=0.231 ms`, **`0.0 MB` VRAM delta** `2868.1→2868.1 MB`, `0` BLAS rebuilds), **720p** 2 SPP + ReSTIR-DI/GI + SVGF + FXAA = **`19.28 ms` (`51.9 FPS`)**, **1080p** = **`42.47 ms` (`23.5 FPS`)**.
    - Full Isaac Sim 6.0.1 Kit + Hydra `HdRadeonPathTracer` (`1,024` rotated `UsdGeom.PointInstancer` warehouse instances with `VtQuathArray` orientations across 3 prototypes + 8 dynamic AMRs @ 1280×720 `balanced` 4 SPP, zero-copy Vulkan↔HgiGL interop): **`32.7–34.3 ms/frame` (~30 FPS)**, **`0.00 MB` VRAM delta** across frames 50–99 (`2541.62→2541.62 MB`), `0` crashes.
- **GHCR Docker Overlay & Real-Scene GPU PhysX Viewport Profile**:
  - Added workflow `concurrency` guard (`cancel-in-progress: true`) in `.github/workflows/docker-overlay.yml` and verified `isaac-radeon-overlay:v0.7.11` Ubuntu 24.04 container smoke (ZLUDA, Vulkan RADV, `libradeon_pathtracer_engine.so`, 4 `.spv` shaders).
  - Profiled real multi-articulation GPU PhysX + convex/mesh collision + `HdRadeonPathTracer` viewport loop on RX 7800 XT: steady frame pacing, `0` `rc=600` (`CUDA_ERROR_NOT_READY`) errors, `0` GPU page faults, and flat VRAM.

### Fresh RX 7800 XT receipts on `main` (2026-12-19, `HdRadeonPathTracer v7.2` MaterialX/Multi-UV/UDIM + 1080p Ping-Pong, Kitless Isaac Lab `RadeonPathTracerRenderer`, & 9/9 CUDA Graph ON Task Matrix)

- **`HdRadeonPathTracer v7.2` MaterialX Node Graph, Multi-UV (`st0`/`st1`), `<UDIM>` Multi-Tile Textures, & Ping-Pong 1080p Optimization (`plugins/hdRadeonPathTracer/`, `shaders/radeon-pathtracer*.comp`, `scripts/probe-radeon-pathtracer-v72-materialx-udim-1080p.py`)**:
  - Extended Hydra material/geometry parsing and GLSL shaders with full multi-hop MaterialX/USD node-graph evaluation (`ND_standard_surface_surfaceshader`, `ND_open_pbr_surface_surfaceshader`, `ND_image_*`, `ND_tiledimage_*`, `ND_place2d_vector2`, `ND_texcoord_vector2`, `UsdPrimvarReader_float2`, `ND_normalmap`, `ND_separate*`/`ND_extract*`, `ND_multiply*`, `ND_mix*`, `ND_convert*`/`ND_swizzle*`/`ND_range*`/`ND_remap*`), secondary UV sets (`st1`/`uv1`/`map2`, binding 34 `uvs1[]`, per-slot UV bitmask in `opacityFlags[7..13]`), and `<UDIM>`/`<udim>` multi-tile bindless lookup (binding 35 `udimTiles[]`, tiles `1001..1099`).
  - Eliminated **265.5 MB/frame (`531 MB` DRAM R+W @ 1080p)** of redundant end-of-frame `vkCmdCopyBuffer` history copies via double-buffered ping-pong descriptor sets (`descriptorSets_[2]`, `giSpatialSets_[2]`, `denoiseSets_[4]`, `temporalParity_`), plus channel-gated diffuse/specular reads, `nDot` early-out, and skipped unused `outSpec` writes on the final A-Trous pass in `shaders/radeon-pathtracer-denoise.comp`.
  - Live RX 7800 XT **8/8 PASS** (`RADEON_PT_V72_VERIFY=PASS`, `docs/assets/radeon-pathtracer-v72-materialx-udim-rx7800xt.png`):
    - MaterialX multi-hop graph (`ND_place2d` + `ND_tiledimage` → `ND_multiply` gold tint, `ND_normalmap`, `ND_separate3_color3` ORM metallic/roughness split): `mean_rgb=[102.4, 95.8, 60.9]`, `std=71.0`, glossy metal left `79.6` vs matte dielectric right `93.2`.
    - Multi-UV (`st0` + `st1`) on `ND_open_pbr_surface_surfaceshader`: `st0` magenta `[228.7, 127.1, 233.6]` / teal `[64.0, 224.2, 217.8]` independent of `st1` right-half emissive `[251.9, 251.0, 242.8]` (`left_luma=182.6` vs `right_luma=248.6`).
    - `<UDIM>` 4-tile mesh: `1001_red=[233.1, 55.2, 56.4]`, `1002_green=[77.2, 160.8, 64.2]`, `1011_blue=[71.9, 135.5, 215.1]`, `1012_gold=[152.2, 157.0, 79.0]`.
    - Full **1920×1080** 12-light + glass + chrome + animated cube benchmark (ping-pong active, `blasBuilds=4`, `tlasOnlyUpdates=47`): **2 SPP** = **`25.02 ms` GPU (`580.1 MRays/s`, `40.0 FPS` GPU / `19.43 FPS` Kit wall)**; **4 SPP** = **`36.98 ms` GPU (`785.1 MRays/s`, `27.0 FPS` GPU / `15.96 FPS` Kit wall)**.
  - Full live RX 7800 XT non-regression sweep (**5/5 PASS**, `ALL_5_NON_REGRESSION_PROBES=PASS`): `v7-features` (7/7), `mdl-advanced` (4/4), `v5-restir` (`anim_2spp_fps=28.13`, `conv_fps=572.8`, `floor_hf_noise=0.564`), `restir-gi-spatial` (8/8, `energy_ratio=1.000`, `psnr_gain=+8.85 dB`, `zero_light_leak=0.0`, `fps=112.3`), and `multicam-zerocopy-rl` (5/5 ptr match, `0.265 s`).
- **OIDN 2.5.1 HIP (`gfx1101`) Root-Cause Diagnosis & Hardening (`plugins/hdRadeonPathTracer/oidn_denoiser.hpp`)**:
  - Confirmed Arch Linux `libOpenImageDenoise_device_hip.so.2.5.1` passes cleanly on RDNA2 `gfx1036` (`ck_conv_dl.cpp`, `maxDiff=0.0205`) while RDNA3 `gfx1101` (`ck_conv_wmma.cpp` `DeviceGroupedConvFwdMultipleD_Wmma_CShuffle`) exhibits non-deterministic output corruption (`maxDiff=0.17..3.98` across identical runs even under `AMD_SERIALIZE_KERNEL=3`, `GPU_MAX_HW_QUEUES=1`, `HSA_ENABLE_SDMA=0`).
  - Hardened `oidn_denoiser.hpp` with a 2-run determinism + accuracy self-test (`maxDiff < 0.05 && maxRunDelta < 1e-3`), `ISAAC_RADEON_OIDN_BACKEND=cpu|hip|auto`, and `ISAAC_RADEON_OIDN_QUALITY=fast|balanced|high` (on Ryzen 7 9800X3D AVX-512 @ 1080p: `fast=161.7 ms`, `balanced=288.7 ms`, `high=280.9 ms`, `maxDiff=0.0465`).
- **Native Kitless Isaac Lab v3.0.0 `RadeonPathTracerRenderer` Backend (`plugins/hdRadeonPathTracer/radeon_pathtracer_capi.cpp`, `compat/isaaclab_radeon_renderer.py`, `compat/isaaclab-radeon-site/sitecustomize.py`, `scripts/probe-isaaclab-radeon-pathtracer-renderer.py`)**:
  - Built standalone zero-USD / zero-Kit `libradeon_pathtracer_engine.so` (`readelf -d`: ONLY `libvulkan.so.1`, `libstdc++`, `libm`, `libgcc_s`, `libc`, zero RPATH) and full Isaac Lab `BaseRenderer` + `RendererCfg` (`launcher_type=None`, opt-in via `ISAAC_RADEON_RENDERER=pathtracer`) with 1:1 `NewtonBackend.model` geometry/BLAS deduplication, zero-BLAS-rebuild `rpt_update_transforms`, and zero-copy `VK_KHR_external_memory_fd` → ROCm HIP → `torch.Tensor` (`cuda:0`) AOV export (`rgb`, `rgba`, `rgb_hdr`, `albedo`, `depth`, `distance_to_camera`, `distance_to_image_plane`, `normals`, `instance_id_segmentation_fast`).
  - Live RX 7800 XT **10/10 PASS** (`./scripts/run-isaaclab-radeon.sh --verify-pathtracer`, `ISAACLAB_RADEON_PATHTRACER_VERIFY=PASS`, `docs/assets/isaaclab-radeon-pathtracer-renderer-rx7800xt.png`): unmodified `Isaac-Cartpole-Camera-Direct` (4 envs, `160×160`, CUDA Graph ON) = `3.72 s` startup, `0.257 ms` GPU render, `62.6 env-steps/s`, `blas_builds: 1→1`, `tlas_updates=21`, `939` moving pixels; `384×384` 8-SPP + SVGF 5-AOV showcase = `2.355 ms` GPU render, `normals_mean_len=1.0000`, `depth_median_m=7.058`, `unique_instance_ids=[0, 2, 3, 4]`.
- **Isaac Lab v3.0.0 Full Hardware CUDA Graph ON 9/9 Task Matrix (`scripts/run-isaaclab-radeon.sh`, added `pytetwild[all]>=0.3.0,<0.4` to `--bootstrap`)**:
  - Live RX 7800 XT **9/9 PASS** with default `use_cuda_graph=true` and `0` GPU faults:
    - `Isaac-Cartpole-Direct` **8,192 envs**: **`302,811 steps/s`** (`CUDA graph took: 0.334 s`, `17 s` wall — new RX 7800 XT record)
    - `Isaac-Cartpole-Direct` **4,096 envs**: **`221,560 steps/s`** (`0.330 s`, `16 s`)
    - `Isaac-Velocity-Rough-UnitreeGo2` (256 envs, Rough Terrain + `RayCaster`): **`6,132 steps/s`** (`0.580 s`, `44 s`)
    - `Isaac-Velocity-Rough-AnymalD` (256 envs, Rough Terrain + `RayCaster`): **`5,401 steps/s`** (`0.402 s`, `46 s`)
    - `Isaac-Velocity-Flat-G1` (256 envs, Unitree G1 Humanoid): **`4,485 steps/s`** (`0.416 s`, `35 s`)
    - `Isaac-Reorient-Cube-Shadow-Direct` (256 envs, 24-DoF Shadow Hand): **`8,696 steps/s`** (`0.379 s`, `57 s`)
    - `Isaac-Lift-Soft-Franka` (16 envs, Coupled MJWarp+VBD Soft Body): **`276 steps/s`** (`0.509 s`, `25 s`)
    - `Isaac-Lift-Cable-Franka` (16 envs, Coupled MJWarp+VBD Cable): **`181 steps/s`** (`0.571 s`, `28 s`)
    - `Isaac-Lift-Cloth-Franka` (16 envs, Coupled MJWarp+VBD Cloth): **`138 steps/s`** (`0.514 s`, `66 s`)

### Fresh RX 7800 XT receipts on `main` (2026-12-19, ZLUDA Patch `0012` `11.61×` CUDA Graph Fix, Upstream PRs `#720`/`#721`, Multi-Cam Zero-Copy Vision-RL & PhysX 5 GPU Mesh Manipulation RL)

- **MuJoCo-Warp / Isaac Lab v3.0.0 Full Hardware CUDA Graph Replay (`compat/zluda-upstream-patches/0012`, `compat/isaaclab-radeon-site/sitecustomize.py`, `scripts/run-isaaclab-radeon.sh`)**:
  - Root-caused the back-to-back MuJoCo-Warp `use_cuda_graph=True` GPU page fault to a ROCm HIP async use-after-free race in `hipGraphInstantiateFlagAutoFreeOnLaunch` (flag `0x1`): launch #2 unmapped in-graph `MemAllocNode` VRAM pages still read by launch #1's in-flight GPU kernels.
  - Shipped ZLUDA Patch `0012` (`ZLUDA_PATCH_SERIES_VERIFY=PASS count=12 standalone_checked=4 whitespace_clean=true byte_exact_with_monolith=true`), which strips `AUTO_FREE_ON_LAUNCH` when every `MemAllocNode` is already paired with a `MemFreeNode` (and serializes relaunch otherwise), paired with `compat/isaaclab-radeon-site/sitecustomize.py` (`m.opt.graph_conditional=False` + `get_default_renderer_cfg()` → `NewtonWarpRendererCfg`) so `scripts/run-isaaclab-radeon.sh` now defaults to **`use_cuda_graph=true`**.
  - Live RX 7800 XT measurements (zero `LD_PRELOAD` shims, zero faults):
    - `Isaac-Cartpole-Direct` (256 envs × 300 steps): Eager `2,693.4 env-steps/s` (`28.51 s`) → CUDA Graph **`31,265.6 env-steps/s` (`2.46 s`, `11.61×` speedup, `vram_delta_mb=0.0`)**; `./scripts/run-isaaclab-radeon.sh --verify` (15 PPO iters, `CUDA graph took: 0.373 s`): **`20,873 steps/s`**, ep len `9.06 → 113.65`, `13.16 s` total — **PASS**.
    - Unmodified `Isaac-Reach-Franka` (256 envs, 15 PPO iters, `use_cuda_graph=true` default): **`6,529 steps/s`** (`0.875 s` collection, `CUDA graph took: 0.366 s`) — **PASS**.
    - `Isaac-Cartpole-Camera-Direct` (16 envs, `NewtonWarpRenderer` + `use_cuda_graph=true`): **`1,561.4 env-steps/s`** (`shape=[16, 6, 96, 96]`, `finite=true`, `motion_delta_mean=0.00638`, `default_renderer_fallback="NewtonWarpRendererCfg"`) — **PASS** (`scripts/probe-isaaclab-vision-and-graph.py --verify-vision`).
- **Reusable Zero-Copy Multi-Camera Vision-RL Bridge (`compat/radeon_pathtracer_tensor_bridge.py`, `scripts/probe-radeon-pathtracer-multicam-zerocopy-rl.py`)**:
  - Live RX 7800 XT **PASS**: 4 cameras (`Overhead`, `Wrist`, `LeftShoulder`, `RightShoulder`) × 5 AOVs (`color`, `depth`, `normal`, `albedo`, `ids`) exported via `VK_KHR_external_memory_fd` → `hipImportExternalMemory` → zero-copy `__cuda_array_interface__` `torch.Tensor` on `cuda:0` (**5/5 `zero_copy_ptr_match=true`**, `0.287 s`), batched `(4, 4, 240, 320)` RGB-D trained end-to-end with a 7-DoF PyTorch ROCm CNN (`loss: 0.002962 → 0.000560`; `docs/assets/multicam-zerocopy-vision-rl-rx7800xt.png`).
- **16-Env PhysX 5 GPU Complex-Mesh Manipulation RL (`scripts/probe-physx-mesh-manipulation-rl.py`)**:
  - Live RX 7800 XT **PASS** (`all_pass=true`, `0` PhysX errors/faults, `17,280 env-steps` in `9.93 s`, **`1,740.3 env-steps/s`**): 16 vectorized concave `triangleMesh` trays + dynamic `convexDecomposition` tori + dynamic pushers actuated via `omni.physics.tensors` (`cuda:0`) + PyTorch ROCm REINFORCE policy: mean reward **`-0.4716 → -0.2047`**, goal distance **`0.3768 m → 0.053 m`** (eval `0.1863 m`), max displacement **`0.7475 m`** (`docs/assets/physx-mesh-manipulation-rl-rx7800xt.png`).
- **Upstream `vosen/ZLUDA` PRs & Staged `master` Series (`compat/zluda-upstream-master-prs/`)**:
  - Submitted **PR `#720`** (`0007`: `cuLaunchHostFunc` + `cuMemcpy{2D,3D}Async_v2`) and **PR `#721`** (`0008`: `cuMipmappedArray*` + HIP external memory interop), both `MERGEABLE` on `e9959ef` alongside `#711`, `#712`, `#716` (with `#707` and `#713` already merged).
  - Staged and RX 7800 XT tested **`0009-zluda-implement-external-semaphore-interop.patch`** (`external_semaphore_validation_and_zero_count_zluda`: `ok`, `0.07 s`, `git apply --check --whitespace=error` clean on `e9959ef`).

### Fresh RX 7800 XT receipts on `main` (2026-12-19, `HdRadeonPathTracer v7.1` ReSTIR-GI Spatial Reuse & ZLUDA Warp-Intrinsic Audit)

- **`HdRadeonPathTracer v7.1` Spatiotemporal ReSTIR-GI Spatial Reuse (`shaders/radeon-pathtracer-restir-gi.comp`, `scripts/probe-radeon-pathtracer-restir-gi-spatial.py`)**:
  - Upgraded GI reservoir layout to 64 B/px (`samplePos + W`, `radiance + M`, `visPos + oct16(sampleNormal)`, `frameGiPass1 + half2(alphaD, giKdAo)`) with exact geometric solid-angle Jacobian (`computeGiJacobian`) in Pass 1 temporal reuse and a dedicated Pass 1.5 compute shader implementing exact Bitterli (2022) Eq. 49 Pairwise MIS (`K=6` golden-angle stratified concentric spiral, visibility-aware canonical & neighbor `rayQuery` tests, G-buffer normal/depth/plane rejection, opt-out via `ISAAC_RADEON_PT_RESTIR_GI_SPATIAL=0`).
  - Also fixed a global Hydra lighting bug in `plugins/hdRadeonPathTracer/hdRadeonPathTracer.cpp`: Kit's synthetic fallback `HdPrimTypeTokens->simpleLight` (identity transform at `(0,0,0)`) is now suppressed whenever any real stage `UsdLux` light exists (`hasStageUsdLuxLight`), matching `pxr-storm-shadow-shim`.
  - Live RX 7800 XT raw 4-SPP indirect-only uplight-cove + 6 cm thin-wall barrier benchmark (`DENOISE=0`, vs 128-SPP unbiased MC reference): **8/8 PASS** — high-frequency Laplacian noise **`19.938`** (cleaner than 128-SPP raw MC `23.145`; **`−71.4%`** vs 4-SPP MC `69.733`, **`−65.2%`** vs Temporal-only `57.336`), RMSE **`30.543`** (`−66.3%` vs MC `90.672`), PSNR **`18.43 dB`** (**`+9.45 dB`** vs MC `8.98 dB`, **`+6.53 dB`** vs Temporal `11.90 dB`), unbiased energy ratio **`1.018`** vs 128-SPP ref, **`0.000`** light leakage across the 6 cm wall (`right_dark_mean=0.0, max=0.0`), overhead **`+0.16 ms`** (`126.8 FPS` vs `129.6 FPS`).
  - Live RX 7800 XT non-regression PASS: `probe-radeon-pathtracer-v7-features.py` (7/7 PASS, 5/5 Vulkan→HIP zero-copy AOVs) and `probe-radeon-pathtracer-v5-restir.py` (1280×720 24-light warehouse, `v5_restir_pass=true`, `floor_hf_noise=0.565`, `anim_2spp_fps=27.2`, `conv_fps=580.6`).
- **ZLUDA Warp-Intrinsic `noundef`/Poison Audit & Patch-Series Hardening (`compat/zluda-upstream-patches/`, `scripts/verify-zluda-upstream-patch-series.sh`)**:
  - Audited linked `zluda_ptx_impl.bc` warp intrinsics (`shfl.sync`, `vote.sync`, `match.sync`, `redux.sync`): confirmed LLVM 21 marks scalar value arguments `noundef` on warp intrinsics, validating Patch `0010` generic scalar/vector local-alloca zero-initialization as covering the full warp-intrinsic defect class with negligible steady-state cost.
  - Cleaned Patch `0002` trailing-blank-line warning and enforced `git apply --whitespace=error` in `scripts/verify-zluda-upstream-patch-series.sh`: `ZLUDA_PATCH_SERIES_VERIFY=PASS count=11 standalone_checked=4 whitespace_clean=true byte_exact_with_monolith=true`; live RX 7800 XT 6/6 PhysX mesh-collision suite PASS (`all_pass=true, overflow_or_fault=false`).

### Fresh RX 7800 XT receipts on `main` (2026-12-19, `v0.7.10` — PhysX GPU Mesh-to-Mesh Collisions 5/5, ZLUDA Patches 0010–0011, Isaac Lab Vision RL, `HdRadeonPathTracer v7`, & Kit `carb.cudainterop` Zero-Copy)

- **PhysX 5 GPU Mesh-to-Mesh Collisions (`compat/zluda-upstream-patches/0010`, `scripts/probe-zluda-physx-mesh-collisions.py`)**:
  - Root-caused LLVM 21 `noundef`/`poison` UB guard elimination on uninitialized PTX `.reg` allocas (converted to `StateSpace::Local` by `insert_explicit_load_store`), zero-initialized scalar/vector local allocas in `ptx/src/pass/llvm/emit.rs`, and bumped ZLUDA cache `compiler_version` to `"builtin-regzero"`.
  - Live RX 7800 XT `./python.sh` verification: **5/5 PASS** (`convexHull_vs_trimesh`, `convexDecomp_vs_convexDecomp`, `convexDecomp_vs_trimesh`, `sdf_dyn_vs_static`, `sdf_dyn_vs_dyn`) with `0` page faults and `0` contact-buffer overflows, plus non-regression PASS on `scripts/probe-zluda-physx-convex-and-particles.py`.
- **ZLUDA Patch `0011` (`cuGraphMemAllocNodeGetParams` / `cuGraphMemFreeNodeGetParams` / `cuStreamUpdateCaptureDependencies{,_ptsz}`), KFD HIP dGPU Auto-Selection, & Isaac Lab Vision RL (`scripts/probe-isaaclab-vision-and-graph.py`)**:
  - `ZLUDA_PATCH_SERIES_VERIFY=PASS count=11 standalone_checked=4 byte_exact_with_monolith=true`.
  - `scripts/common-env.sh` `isaac_radeon_detect_hip_dgpu_index` automatically resolves the discrete Radeon HIP index on APU+dGPU hosts.
  - `Isaac-Cartpole-Camera-Direct` (`NewtonWarpRenderer` + `CNNModel` PPO) completed live on RX 7800 XT (**13.0 s**, **585 steps/s**, finite responsive tensor `shape=[4, 6, 96, 96]`, `motion_delta_mean=0.007273`); `wp.ScopedCapture` and `torch.cuda.CUDAGraph` verified live; MuJoCo-Warp `m.opt.graph_conditional=False` identified as the official non-conditional CUDA Graph path on ROCm 7.1.
- **`HdRadeonPathTracer v7` + Vulkan → HIP / ZLUDA Zero-Copy AOVs + Kit `carb.cudainterop` (`scripts/probe-radeon-pathtracer-v7-features.py`)**:
  - Live RX 7800 XT **7/7 PASS**: `emissive_texture` (`231.12` vs `9.57`), `ao_texture` (`141.57` vs `35.73`), `mesh_light_nee` (`225.18` warm with 0 USD lights), `cylinder_light` (`148.85` cyan), `portal_light` (`165.46`), `restir_gi` (indirect red bounce `+21.23` with `DomeLight intensity=0` fix), and **5/5 Vulkan → HIP zero-copy AOVs** (`color`, `depth`, `normal`, `albedo`, `ids` via `hdRadeonPathTracerExportAovFd` + `hipImportExternalMemory`).
  - Live Kit `carb.cudainterop` + ZLUDA `cuImportExternalMemory` / `cuExternalMemoryGetMappedBuffer` / `cuDeviceGetUuid` (`00000000030000000000000000000000`) verified live on RX 7800 XT (`536,676` non-zero RGBA16F bytes read from Vulkan VRAM with `0` errors).
  - v5 24-light ReSTIR-DI non-regression PASS (`anim_2spp_fps=24.85`, `conv_fps=480.7`, `floor_hf_noise=0.704`).
  - OIDN 2.5.1 HIP standalone on `gfx1101` measured `maxDiff=1.322` corruption on constant `0.5` grey (plus in-process ROCm 7.1/7.17 HSA ABI collision); defaulted to safe CPU backend with explicit opt-in `ISAAC_RADEON_OIDN_BACKEND=hip`.

### Fresh RX 7800 XT receipts on `main` (2026-12-18, `HdRadeonPathTracer v6` — Split Diffuse/Specular NRD SVGF, Virtual Motion Vectors, Quality Presets, & Full Bug-Sweep)

- **`HdRadeonPathTracer v6` Split Diffuse/Specular NRD SVGF + Virtual Motion Vectors + Quality Presets**:
  - Split primary Monte Carlo output into dedicated albedo-demodulated diffuse irradiance (`diffAccum`), specular/glass (`specAccum`, `gbufSpecAlbedo`), and 0-blur primary emissive/sky (`emitGbuf`) channels with exact coverage-preserving silhouette recombination (`diff * diffAlb + spec * specAlb + emit`), roughness/hit-distance-capped specular A-Trous filtering (`maxSpecFilterStep`, 0% blur on mirrors/glass), Virtual Motion Vector planar specular reprojection (`P_virt = P0 + primaryRayDir * specHitDist`), parallax-aware moving-mirror/glass disocclusion (`specParallax`), stratified lobe sampling, and Hydra `qualityPreset` / `ISAAC_RADEON_PT_QUALITY` (`fast`=2 SPP / `balanced`=4 SPP [default] / `high`=8 SPP / `ultra`=16 SPP):
    - 720p animated textured HDRI robotics (`verify-radeon-pathtracer-v2.py --mode animate`): **`34.92 FPS`** (`balanced` 4 SPP, `28.64 ms/frame`) / **`39.24 FPS`** (`fast` 2 SPP, `25.48 ms/frame`, `0` BLAS rebuilds, `30/30` fast TLAS, razor-sharp gold/floor/moving-chrome/glass reflections & zero cyan LED bleed).
    - 720p camera orbit + motion-to-static convergence (4 SPP → 128 SPP + OIDN): **`36.10 FPS`** orbiting with **`MAE = 3.352 / 255`** (1.3%) vs 128-SPP ground truth and `0` sky spikes.
    - 720p 24-light animated warehouse (`probe-radeon-pathtracer-v5-restir.py`): **`28.99 FPS`** @ 4 SPP (`floor_hf_noise = 0.405`, `579.6 FPS` conv) / **`28.62 FPS`** @ 2 SPP (`floor_hf_noise = 0.558`, `555.9 FPS` conv) with zero ReSTIR reservoir fireballs and zero black silhouette rims.
    - 720p 128-SPP + OIDN showcase (`verify-radeon-pathtracer-v2.py --mode showcase`): **`0.943 s`** (`52.36 ms/frame`), **`sky_spikes(>15) = 0`** (down from `192` after fixing `encodeHalfBits` odd-exponent mantissa rounding carry `|` → `+`).
  - Full live RX 7800 XT regression sweep PASS: `probe-radeon-pathtracer-aovs.py` (8/8 AOVs), `verify-radeon-pathtracer-v3-features.py` (`V3_ALL_FEATURES=PASS`), `probe-radeon-pathtracer-mdl-advanced.py` (4/4 BSDFs PASS), `probe-radeon-pathtracer-v4-features.py` (7/7 PASS), `probe-radeon-pathtracer-usdskel.py` (`usdskel_pass=true`).
  - Additional v6 bug fixes verified: camera-motion `computeExpectedPrevZ` (perspective + ortho), perspective behind-camera `prevClip.w > 1e-6`, motion-to-static unbiased progressive accumulation (`prevFrameWasTemporal`), silhouette sky/geometry G-buffer & `s == 0u` miss safety, smooth-normal grazing terminator guard + geometric-hemisphere reflection lift (eliminating black curved-mesh rims), bounded ReSTIR-DI `W` (eliminating reservoir fireballs) & uninitialized `prevReservoirsBuf_` guard (`restirHasPrev`), area-light / DistantLight double-counting prevention, `uvXformScale` normal/roughness/metallic mip LODs + Toksvig AA, DomeLight rotation invalidation, OIDN GPU upload `_cpuValid` sync, and direct linear ACES early-out in FXAA 3.11.

### Fresh RX 7800 XT receipts on `main` (2026-12-18, `v0.7.8` + Path Tracer v5.1 FXAA 3.11 + Zero-Copy + Object Motion Vectors + Spatiotemporal ReSTIR-DI)

- **`HdRadeonPathTracer v5.1` FXAA 3.11 Edge AA, Exact Glass Optics, & Vulkan ↔ OpenGL Zero-Copy `GetResource()`**:
  - Added post-tonemap 12-step FXAA 3.11 compute AA (`shaders/radeon-pathtracer-aa.comp`), silhouette hit-only G-buffer averaging (`primaryHitCount`), exact Split-Fresnel + stratified multi-bounce glass, path-space SDS firefly clamping, and adaptive specular/glass temporal reprojection:
    - 720p animated 2-SPP textured robotics showcase (`verify-radeon-pathtracer-v2.py --mode animate`): **`47.87 FPS` (`20.89 ms/frame`)**, crisp anti-aliased edges and natural glass refractions (`0` OpenGL errors).
    - 720p 24-light animated warehouse (`probe-radeon-pathtracer-v5-restir.py`): **`40.67 FPS` (`24.59 ms/frame`)**, denoised `floor_hf_noise` reduced to **`0.253`**, converged viewport **`554.6–588.1 FPS` (`1.70–1.80 ms/frame`)**.
  - `VK_KHR_external_memory_fd` + `GL_EXT_memory_object_fd` PBO → `HgiGL` GPU texture (`plugins/hdRadeonPathTracer/`) + lazy on-demand staging buffers + zero-copy transform-only Hydra scene sync:
    - 720p converged viewport: **`1.70–1.74 ms/frame` (`575–588 FPS`)** vs `11.99 ms` (`83.4 FPS`) CPU fallback (**7.1× faster**, `0` OpenGL errors).
    - 720p animated 2-SPP path tracing (with unfrozen `totalFrameCounter_` RNG/TAA + albedo-demodulated 5-pass tangent-plane SVGF + Split-Fresnel glass): **`12.94 ms` (`77.3 FPS`)** on dynamic cube; **`44.00 FPS` (`22.73 ms`, 2 SPP) / `47.74 FPS` (1 SPP, `4.16–4.48 ms` GPU render)** on 7-texture + HDRI animated robotics showcase (`verify-radeon-pathtracer-v2.py --mode animate`) even under 77–98% concurrent GPU load.
    - 720p idle Isaac Sim 6.0.1 + Kit + Hydra + `HdRadeonPathTracer` VRAM delta: **`625.9 MB` (`0.61 GB`)**.
    - All 8 AOVs (`probe-radeon-pathtracer-aovs.py`) & all 7 v4 features (`probe-radeon-pathtracer-v4-features.py`) PASS 100% with zero-copy active and lazy `glGetTexImage` CPU `Map()` fallback.
- **Exact Per-Instance Object Motion Vectors (`prevModelRow0..2`) & Spatiotemporal ReSTIR-DI**:
  - `scripts/probe-radeon-pathtracer-v5-restir.py` (24-light animated warehouse + moving robot/crates, 1280×720 live RX 7800 XT): `v5_restir_pass=true`; raw 2-SPP (`DENOISE=0`) ReSTIR-DI ON vs OFF reduced floor high-frequency noise by **21.3%** (`5.921` vs `7.521`) while running **8.0% faster** (`36.54` vs `33.84 FPS`, unbiased `mean_luma=131.57` vs `130.13`); denoised 2-SPP floor noise dropped to **`0.325`** with `577.3 FPS` converged viewport (`docs/assets/radeon-pathtracer-v5-warehouse-24lights-2spp.png`).

### Fresh RX 7800 XT receipts on `main` (2026-12-17, `v0.7.6` + Path Tracer v4 + Portable Ubuntu Prebuilt + In-Process ROCm PyTorch)

- **`HdRadeonPathTracer v4` Live Hardware Gate & 720p Benchmarks**:
  - `scripts/probe-radeon-pathtracer-v4-features.py` (5.67 s wall clock): `v4_features_pass=true` on RX 7800 XT verifying hardware bindless `VkImage` `sampler2D[512]` (`RGBA8_SRGB` 4× VRAM reduction, `RGBA16_SFLOAT` HDRI), SVGF-lite 2×2 temporal reprojection + variance-guided A-Trous across camera orbits, power-weighted 16-light CDF NEE (up to 512 lights), cubic `UsdGeom.BasisCurves` (`red_curve_px=28,485`), `UsdGeom.Points` (`green_points_px=8,120`), thin-lens DoF (`f/0.7`, `dof_mean_abs_delta=47.899`), and Orthographic camera (`ortho_mean_abs_delta=54.782`). Zero-RPATH portable `libhdRadeonPathTracer.so` verified live with `probe-radeon-pathtracer-aovs.py` (8/8 AOVs PASS, 5.59 s) and built natively for Ubuntu 24.04 (`glibc 2.39`) via `scripts/build-ubuntu-pathtracer-docker.sh`.
  - `scripts/verify-radeon-pathtracer-v2.py` (1280×720 live RX 7800 XT, measured even with concurrent GPU load):
    - `--mode showcase` (7 textures + Radiance `.hdr` DomeLight, 128 SPP + OIDN): **`0.858 s`** (peak **1,646 MRays/s**, **2.85× faster** than v3's `2.45 s`!).
    - `--mode animate` (30 moving frames, 2 SPP + SVGF-lite with mirror/glass temporal bypass `roughness < 0.15`): **`41.40 FPS`** (`24.16 ms/frame` Kit wall-clock, `blasBuilds=14`, `tlasOnlyUpdates=30/30`).
- **Expanded Transparent Sensor & Replicator Compat (`compat/python/isaac_radeon_sensors.py`)**: added `isaacsim.sensors.camera.camera`, `isaacsim.sensors.rtx.lidar_rtx`, legacy `omni.isaac.sensor`, `RadeonRenderProduct`, `RadeonAnnotatorRegistry`, and opt-in `ISAAC_RADEON_REPLICATOR_COMPAT=1` for `omni.replicator.core`.

- **In-Process Native ROCm PyTorch Overlay in `isaac-python` (`compat/python/sitecustomize.py`, `scripts/radeon-compat-env.sh`)**: eliminates `cudaErrorSymbolNotFound` from Isaac Sim 6.0.1's SASS-only `torch 2.11.0+cu128` (`0/444` PTX modules) and `device=1, num_gpus=1` NVML mismatch (`CUDA_VISIBLE_DEVICES`). Preloads system `libdrm` (`RTLD_GLOBAL`) + native `torch 2.11.0+rocm7.1` before `SimulationApp.__init__` Kit startup; verified live on RX 7800 XT across bare `torch.randn`, `SimulationApp`-first (`nn.Sequential` + `backward()` + `Adam` + `wp.from_torch()` + PhysX 5 GPU `World(backend="torch", device="cuda:0")` + `HdRadeonPathTracer`), and `torch`-first orders.

- **Single-GPU Default on dGPU+iGPU Hosts (`compat/python/sitecustomize.py`, `scripts/radeon-compat-env.sh`)**: unmodified `./python.sh` (`SimulationApp({"headless": True})`) and `./isaac-sim.sh --headless` both verified live on RX 7800 XT + Ryzen 7 9800X3D iGPU with `LIVE_NOISE_COUNT=0` (**0** `No CUDA device found for graphics device 1`, **0** `CUDA error 101`, **0** `Peer Memory Copies`, **0** `CommandList::~CommandList()` assertions; explicit `multi_gpu=True` / `ISAAC_RADEON_ALLOW_MULTI_GPU=1` preserved).
- **Advanced MDL / MaterialX BSDFs (`scripts/probe-radeon-pathtracer-mdl-advanced.py`)**: 4/4 PASS (`mdl_advanced_pass=true`) on RX 7800 XT (`aniso_rot0_aspect=1.5759` vs `rot90=1.1930`, `sss_red_gain=+0.3673` / `R/B=2.781`, `coat_p99=0.9294` vs `0.8405`, `sheen_lum=0.1344` vs `0.1075`; `docs/assets/radeon-pathtracer-mdl-advanced-rx7800xt.png`).
- **Remote NVIDIA S3 / `ArResolver` Textures & 4K HDRI**: verified live in unmodified `./python.sh` on `simple_room.usd + franka.usd` (`abandoned_parking_4k.hdr` 2048×1024 Linear HDR loaded directly via `HioImage` + `ArResolver`, `pct_white=0.0%`).
- **ZLUDA Patch 0009 (`cuStreamGetId` / `cuStreamGetCtx` / `cuStreamGetDevice` / `cuStreamGetFlags`)**: verified live in `Isaac-Lift-Franka` (`rsl_rl` PPO, 64 envs) with zero `get_stream_id` (801) or `radix_sort_pairs_device` (101) warnings (`ZLUDA_PATCH_SERIES_VERIFY=PASS count=9`).

```text
GPU: AMD Radeon RX 7800 XT (RADV NAVI32, Mesa 26.3.1, PCI 0000:03:00.0, 1002:747e)
Isaac Sim: 6.0.1-rc.7+release.42383.32955d8d.gl

0. Native AMD Radeon Hardware Path Tracer v3 (HdRadeonRendererPlugin / Vulkan VK_KHR_ray_query): PASS
   plugin: plugins/hdRadeonPathTracer/ (libhdRadeonPathTracer.so + radeon-pathtracer.comp.spv
           + radeon-pathtracer-denoise.comp.spv + oidn_denoiser.hpp + OpenUSD HioImage)
   gates:  ./python.sh scripts/verify-radeon-pathtracer-v2.py --mode showcase|animate
           ./python.sh scripts/verify-radeon-pathtracer-v3-features.py --width 1280 --height 720 --passes 16
   - Linear Float16Vec4 HDR color AOV (exact single linear->sRGB via HdxColorCorrectionTask)
     + Intel OIDN 2.x AI Denoiser (2 ms self-test auto-fallback to AVX-512 CPU) + Mesa GL 1282 fix (0 GL errors)
     + Veach Power-Heuristic MIS + Smith-GGX VNDF + 2D HDRI CDF importance sampling:
       Textured + Normal-Mapped + Radiance .hdr DomeLight (7 textures, 1280x720, 128 SPP + OIDN): 2.45 s
         artifact: docs/assets/radeon-pathtracer-v2-textured-hdri-rx7800xt.png
       Robotics Lab (1280x720, 128 SPP + OIDN): 1.12 s | Studio Optics (1280x720, 128 SPP + OIDN): 1.33 s
   - Path Tracer v3 USD asset parity (multi-material HdGeomSubset + uniform/vertex/faceVarying normals
     + per-vertex displayColor + UsdTransform2d/OmniPBR UV transforms + non-opaque ray-query alpha cutout
     + UsdLux.ShapingAPI SpotLight + auto Y-up/Z-up + 3x3 DomeLight rotation + purpose="guide" collider filter):
       Real TurtleBot3 Lime USD (turtlebot3_lime_tuned.usda, 35 visual CAD meshes, 18 guide colliders filtered):
         1280x720, 128 SPP + OIDN in 1.932 s (lime_px=33,922, dark_chassis_tyre_px=124,917, 0 GL errors)
         artifact: docs/assets/radeon-pathtracer-v3-turtlebot3-lime-rx7800xt.png
       Feature matrix (GeomSubset cube + 4x 45-deg UsdTransform2d + 5-hole alpha cutout & shadow + SpotLight): PASS
       Auto Y-up + DomeLight 90-deg rotation A/B: top_green=203.7 vs bot_green=48.0, rot_mean_diff=58.67: PASS
   - Animated 6-DOF robot arm + props (30 consecutive moving frames @ 1280x720, 2 SPP, 6 bounces,
     3-pass edge-preserving A-Trous spatial denoiser ON, ReBAR DEVICE_LOCAL|HOST_VISIBLE VRAM upload +
     GPU ACES packHalf2x16 Float16Vec4 7.37 MB readback + linear-space trilinear mipmaps):
       render pass: ~5.12 ms/frame (1,250-1,300 MRays/s; ~5.5x faster than prior ~28.5 ms CPU post-process)
       full Kit viewport + PhysX + Hydra wall clock: 25.77 ms/frame (38.80 FPS, 0 OpenGL errors)
       blasBuilds=14 (CONSTANT — ZERO BLAS rebuilds across all 30 animated frames)
       tlasOnlyUpdates=30/30 (100% fast incremental TLAS path)
       artifact: docs/assets/radeon-pathtracer-v2-denoised-2spp.png
   - Robotics AOVs (scripts/probe-radeon-pathtracer-aovs.py): PASS
       Kit viewport LdrColor (RGBA8_UNORM, std=50.60), HdrColor (RGBA16_SFLOAT, std=0.1985),
       Depth (D32_SFLOAT_S8_UINT_X24, min=0.0 max=0.3953 std=0.1493) live readback PASS;
       OpenUSD UsdImagingGL GetRendererAovs() exposes {color, primId, depth, normal, Neye}
       and SetRendererAov() accepts all 8 AOVs (color, depth, cameraDepth, normal, Neye, albedo, primId, instanceId).
   - UsdSkel hardware-raytraced skinning (scripts/probe-radeon-pathtracer-usdskel.py): PASS (both modes)
       default Fabric Scene Delegate (_FsdUsdSkelBridge Session Layer): rest mean_x=129.60 -> bent 156.38 (+26.78 px, right 0->1,625 px)
       --no-fsd native C++ HdExtComputation (HdExtComputationUtils): rest mean_x=129.67 -> bent 156.20 (+26.52 px, right 0->1,539 px)
   - isaacsim.sensors.camera & Replicator AOVs (scripts/probe-camera-replicator-aovs.py): PASS
       Vulkan Ray-Query P17 + live HdRadeonPathTracer viewport capture: exact box_depth_min=2.600 m,
       box_front_normal_y=-1.000, normal_unit_len_median=1.0000, 3 tight 2D bboxes, 10,521 pointcloud pts,
       USD semantic_segmentation {BACKGROUND, floor, target_box, target_pillar}, 7/7 RadeonReplicatorAnnotators PASS.
   - Peak standalone Vulkan ray-query throughput: 1.56 GRays/s

1. Native OpenUSD 25.11 Hydra Storm dynamic shadow maps + PBR + normal maps: 4/4 PASS
   bridge: compat/pxr-storm-shadow-shim.cpp (HdxTaskController::SetEnableShadows(true),
           UsdImagingDelegate::GetLightParamValue("hasShadow" -> "shadow:enable"),
           HdxShadowParams + orthographic HdxShadowMatrixComputation + scene shadowCollection)
   gate: scripts/run-radeon-visual-fidelity.sh (1280x720, HdStormRendererPlugin)
   - native_dynamic_shadows (UsdLux.ShadowAPI False -> True):
       26,504 darkened px (99.96% of changed, 0 brightened), mean_darkening=95.7, max=157
   - dynamic_shadow_motion (sun azimuth +38 -> -38 deg):
       22,279 darkened px (0 brightened), shadow centroid shifted 174.54 px across floor
   - tangent_normal_map (flat -> relief UsdUVTexture normal map):
       315,125 changed px, mean_delta=54.1, max_delta=110
   - pbr_color_separation (crimson cube, satin gold sphere, cobalt cylinder, emerald cone + DomeLight IBL):
       red=52,346 px, blue=25,413 px, green=1,677 px, gold=1,280 px
   - daily-use launcher (scripts/run-isaac-radeon.sh) runs ZLUDA UUID shim + Storm shadow bridge together:
       daily_use_ready=true, UI + URDF + 90-step simulation PASS
   - interactive multi-physics + shadow showcase (scripts/run-radeon-showcase-demo.sh --no-window):
       75 GPU steps (2-link Featherstone arm + 289-vert VBD cloth + 768-particle MPM fluid) + 4x 1280x720
       shadow-mapped Storm captures in 9.14 s, 74,160 changed px start->end, all_pass=true

2. Bundled Newton 1.2.1 GPU physics suite on cuda:0 (Warp 1.16.0 + ZLUDA): 5/5 PASS
   gate: scripts/probe-zluda-newton-full-physics.py
   - rigid_stack_contact (SolverXPBD): z_bottom=0.2414 m (exp 0.25), z_top=0.7347 m (exp 0.75), sep=0.4933 m
   - articulation_control (SolverFeatherstone): q_final=0.5309 rad vs target 0.60 rad (err=0.069)
   - cloth_drape_collision (SolverVBD, 289 particles over sphere): z_max=0.968 m, z_min=0.017 m, span=0.952 m, all_finite=true
   - fluid_mpm_dam_break (SolverImplicitMPM, 768 particles, _use_cuda_graph=False eager loop for ZLUDA):
       z_mean: 0.4250 -> 0.0023 m, xy_spread: 0.1621 -> 0.4285 m, z_min=+3.1e-6 m, all_finite=true
   - parallel_256_envs (SolverFeatherstone, 256 envs x 60 steps): 1,003,155 env-steps/sec

3. 256-env GPU parallel robot RL training on cuda:0 (Newton 1.2.1 + Warp 1.16.0 + ZLUDA): PASS
   gate: scripts/probe-zluda-newton-rl-train.py (CartPole, 256 envs, horizon=120, 50 epochs = 1,536,000 env-steps)
   - throughput: 599,035 env-steps/sec (2.564 s total training wall time)
   - held-out evaluation: return 30.17 -> 119.43 / 120.0 (+89.26), upright_ratio 0.0% -> 100.0%,
     mean_abs_angle 6.040 rad -> 0.0135 rad (0.77 deg)

4. Stock NVIDIA PhysX 5 GPU + Official Workflows + Docker Overlay + Upstream ZLUDA PRs: PASS
   - PhysX 5 GPU under patched ZLUDA: 61/61 modules load, 485/485 (100%) kernels resolved & executed
     (including convexHull 0.03 mm error + 216-particle PxPBDParticleSystem); see
     docs/research/PHYSX_GPU_ZLUDA_485_KERNEL_AUDIT_2026-12-08.md.
   - Unmodified turtlebot3-lime-isaac-sim Tutorials 00/01/04/07/08/09 PASS on host AND inside Ubuntu 24.04
     Docker overlay (docker/Dockerfile.isaac-radeon-overlay).
   - Upstream vosen/ZLUDA master PRs MERGED: #707 (cuMemcpy/cuMemHostRegister, f483e62 / v7-preview.23) and
     #713 (PTX red atomic reduction, ddfd719 / v7-preview.24); OPEN: #711 (CUDA Graph APIs), #712 (fatbin SM
     selection), and #716 (stream info/query APIs); staged & RX 7800 XT GPU-tested on e9959ef in
     compat/zluda-upstream-master-prs/: 0003 (stream-ordered mempools), 0007 (cuLaunchHostFunc + async 2D/3D
     memcpy), and 0008 (cuMipmappedArray + HIP external memory interop).
   - ZLUDA Patch 0007 Vulkan <-> CUDA/HIP zero-copy external interop (scripts/probe-zluda-vulkan-external-interop.sh):
     ZLUDA_ATTRS posix_fd=1 timeline_semaphore=1, VkBuffer <-> CUdeviceptr zero-copy + cuPointerGetAttribute,
     VkImage -> CUmipmappedArray -> Level 0 (dynamic dlsym for PyTorch ROCm 7.1 ABI compatibility),
     binary & timeline VkSemaphore <-> Linux DRM syncobj via hipLaunchHostFunc: ZLUDA_VULKAN_EXTERNAL_INTEROP=PASS.
   - ZLUDA Patch 0008 cuStreamQuery/cuStreamQuery_ptsz -> hipStreamQuery + omni.physx.tensors live GPU probe:
     libPhysXGpu_64.so cu* driver coverage: 50/50 exported (missing=[]), ZLUDA_PATCH_SERIES_VERIFY=PASS (count=8,
     byte_exact_with_monolith=true).
     scripts/probe-zluda-physx-tensors.py (ArticulationView + RigidContactView on cuda:0 Warp GPU pipeline):
       articulation_count=1, dof target=0.75 rad -> final=0.749985 rad (err=1.5e-5 rad, dof_tracked=true),
       DropCube z: 0.8973 -> 0.2500 m, max_contact_force_z=431.40 N (contact_detected=true): physx_tensors_gpu_pass=true.
   - Official unmodified Isaac Lab v3.0.0 Locomotion, Vision RL & 4 RL Libraries on RX 7800 XT:
     Vision RL (NewtonWarpRenderer / SensorTiledCamera, 32 envs, 96x96 tiled cameras, CNN PPO):
       RGB: 859 steps/s (17.86 s, 5 iters, success_rate=1.0000) | Depth: 879 steps/s | Albedo: 794 steps/s: PASS.
     Quadruped & Humanoid Locomotion (rsl_rl, 64 envs, 3 iters):
       Isaac-Velocity-Rough-UnitreeGo2 (terrain curriculum + height scanner): 1,663 steps/s (18.96 s): PASS.
       Isaac-Velocity-Rough-AnymalD (rough terrain + RayCaster): 1,566 steps/s (10.49 s): PASS.
       Isaac-Velocity-Flat-G1 (Unitree G1 humanoid): 1,381 steps/s (18.24 s): PASS.
     Manipulation & Dexterous Hand (rsl_rl, 64 envs, 3 iters):
       Isaac-Lift-Franka (Franka Panda 7-DoF cube lift): 1,653 steps/s (38.6 s): PASS.
       Isaac-Reach-UR10 (Universal Robots UR10 6-DoF reach): 1,442 steps/s (20.58 s): PASS.
       Isaac-Reorient-Cube-Shadow-Direct (24-DoF Shadow Dexterous Hand): 1,420 steps/s (45.93 s): PASS.
       Isaac-Open-Drawer-Franka (Franka articulated cabinet drawer): 961 steps/s (38.48 s): PASS.
     Official Unmodified Isaac Sim 6.0.1 Manipulation, MoveIt & Closed-Loop Nav2:
       franka/pick_place.py --test --device cuda (all 7 phases on cuda:0 GPU PhysX): PASS (14.4 s).
       franka/stacking.py --test --device cuda (2-cube stack on cuda:0 GPU PhysX): PASS.
       isaacsim.ros2.bridge/moveit.py --test (S3 simple_room + franka.usd + ROS 2 ActionGraph): PASS (11.1 s).
       scripts/probe-nav2-closed-loop-radeon.py (/clock 101, /odom 101, Vulkan P17 /scan 17, wall 1.250 m -> +70.5 deg turn -> 8.0 m clear, 1.086 m travel): nav2_closed_loop_pass=true.
     Additional RL Libraries (Isaac-Cartpole-Direct):
       skrl 2.1.2 PPO (64 envs): 3,065 steps/s (47.90 it/s, 5.88 s, checkpoint saved): PASS.
       stable-baselines3 2.9.2 PPO (64 envs): 3,135 it/s (2,048 timesteps in 3.56 s): PASS.
       rl_games PPO (512 envs): 61,746 step FPS / 50,907 total FPS (5.7 s): PASS.
   - HdRadeonMaterial P0 OmniPBR/OmniGlass/OmniSurface parity + Mipmaps + Relaxed HDR Clamps:
     enable_emission/emission_weight gating, diffuse_texture replacing diffuse_color_constant,
     enable_ORM_texture/ORM_texture + UsdUVTexture channel routing, albedo_brightness/add/desaturation/diffuse_tint,
     bump_factor, flip_tangent_u/v, thin_walled, linear-space box-filtered mip pyramid + ray-cone trilinear LOD:
     OMNIPBR_P0_LIVE left_rgb=[9.0, 134.8, 16.9] right_rgb=[253.0, 37.0, 49.7] + V3_ALL_FEATURES=PASS.
```

## Radeon daily-use lane — real RX 7800 XT + Isaac Sim 6.0.1

The Radeon daily-use app now has evidence-backed editor, robot-control, RGB-camera, and metric-depth paths without loading NVIDIA's CUDA-linked `isaacsim.ros2.bridge` native plugin. Rendering stays on the existing PXR/Storm viewport, physics stays on the CPU-compatible PhysX path, and ROS 2 uses Isaac Sim's bundled Humble `rclpy` runtime.

Fresh local hardware evidence on 2026-09-16:

```text
GPU: AMD Radeon RX 7800 XT (RADV NAVI32), PCI 1002:747e
Isaac Sim: 6.0.1
renderer: HdStormRendererPlugin

/clock external roundtrip: PASS
  received: 0.050000000, 0.066666667, 0.083333333 s
  monotonic=true

JointState command semantics on a live CPU PhysX articulation: PASS
  position: requested 0.6 rad -> 0.5997573137283325 rad
  velocity: requested 0.4 rad/s -> 0.3999999761581421 rad/s
  effort: requested 0.05 Nm -> external reading about 0.05000007 Nm with resulting motion
  named mixed/NaN routing: PASS
    JointA velocity about +0.3000 rad/s
    JointB position about 0.3500 rad
    JointC velocity -0.25 rad/s

Real imported P12 Dual Scorpion ROS 2 command loop: PASS
  articulation root: /dual_scorpion_left/Geometry/base_link
  command: joint3 position = 0.4 rad
  external /joint_states regression: 0.0076676 -> 0.3527676 rad, target_seen=true
  Isaac final position regression: 0.40267473459243774 rad
  target held within 0.05 rad for 60 frames

Storm viewport -> SensoryFrame RGB: PASS
  same active viewport/render product for both captures
  CameraA: 1280x720 RGBA, SHA-256 18d669c69fdebdbd94a0ee919eb6e834a6da677a75289887540234c74e7d7826
  CameraB: 1280x720 RGBA, SHA-256 01eb5cea90e6c1e6f5941da5dee703f29df255c1bbc8455e1049bb41181cd369
  both non-uniform; camera change changed the rendered artifact

Storm RGB -> external ROS 2 compressed image: PASS
  topic: /camera/image/compressed
  message: sensor_msgs/CompressedImage
  frame_id: /World/Camera
  format: png
  1280x720, 51737 bytes
  SHA-256 b41b54c50281b27aeb810756418df057ca69472c7d591cc4fab7c77d2b6cc1aa

Storm RGB -> standard ROS 2 image + CameraInfo: PASS
  topics: /camera/image_raw + /camera/camera_info
  image: sensor_msgs/Image, rgba8, 1280x720, step=5120, 3686400 bytes, non-uniform=true
  camera info: sensor_msgs/CameraInfo, frame_id=/World/Camera, plumb_bob, zero distortion
  intrinsics: fx=fy=1848.888888888889, cx=640.0, cy=360.0
  raw / CameraInfo / compressed frame_id, timestamp, and dimensions matched in the external subscriber

Radeon Vulkan visual depth -> standard ROS 2 Image + CameraInfo: PASS
  topics: /camera/depth/image_raw + /camera/depth/camera_info
  image: sensor_msgs/Image, 32FC1, 160x90, step=640, 57600 bytes
  exact metric fixture: stage metersPerUnit=0.01 with camera-facing surfaces at 2.0 m and 4.0 m
  external result: min=1.9999994039535522 m, max=4.000000953674316 m
  2.0 m band: 1456 pixels; 4.0 m band: 11616 pixels
  depth / CameraInfo frame_id, timestamp, and dimensions matched
  backend: P17 Vulkan ray query over supported visible USD Mesh/Cube/Sphere/Cylinder/Cone/Capsule geometry
  PointInstancer visual prototypes share BLAS and preserve authored instance IDs across reorder/motion
  normal --with-ros2 launcher rebuilt stale backend + SPIR-V and repeated the same metric PASS

Storm RGB + Radeon Vulkan depth simultaneous external ROS 2 roundtrip: PASS
  active camera/frame: /OmniverseKit_Persp
  RGB: 1280x720 rgba8, 3686400 bytes
  depth: 160x90 32FC1, finite pixels=13072
  observed depth range=1.9999994039535522..4.000000953674316 m
  paired occurrences: 5/5, matching frame IDs and per-modality CameraInfo dimensions
  paused simulation stamp: [0, 0], paired by occurrence
  first-to-fifth pair wall span: 4.25955031400008 s

Storm direct-buffer RGB -> standard ROS 2 compressed image: PASS
  viewport capture source: LdrColor -> in-memory RGBA bytes (no temporary PNG file)
  compressed topic: /camera/image/compressed
  observed default-camera PNG: 1280x720, 31822 bytes, valid PNG header/dimensions
  same run also delivered valid non-uniform rgba8 raw Image and CameraInfo

P12 robot + standard ROS 2 camera in one editor session: PASS
  active camera: /OmniverseKit_Persp, framed on the imported P12 articulation
  camera: raw + CameraInfo + compressed roundtrip=true, non-uniform=true, matching stamp/frame/dimensions
  default-camera intrinsics: fx=fy=1108.5125019853992, cx=640.0, cy=360.0
  same-session joint3 command: 0.4 rad, external target_seen=true
  Isaac final joint3: 0.40297460556030273 rad, within 0.05 rad for 60 frames

P12 stage close -> reopen -> robot + ROS 2 continuity: PASS
  normal USD lifecycle: opened=true, closed=true, stage absent after close=true, reopened=true
  reopened viewport framed on /dual_scorpion_left/Geometry/base_link
  reopened /clock external roundtrip=true, monotonic=true
  reopened camera: raw + CameraInfo + compressed roundtrip=true, non-uniform=true
  reopened camera frame=/OmniverseKit_Persp, 1280x720 rgba8, matching stamp/frame/dimensions
  reopened joint3 command: 0.4 rad, external target_seen=true
  Isaac final joint3: 0.40892326831817627 rad, within 0.05 rad for 60 frames

P12 reopen + robot + RGB + depth in one held editor session: PASS
  explicit visible integration target authored 1.5 m along the active viewport camera axis
  joint3 command before camera use: external target_seen=true, 0.0076676 -> 0.3533882 rad
  RGB: raw + CameraInfo + compressed roundtrip=true, non-uniform=true
  depth: 160x90 32FC1, finite pixels=5706, non-uniform samples=1830
  observed depth range=1.2002384662628174..1.593759536743164 m
  joint3 command after depth use: external target_seen=true, final=0.4046945571899414 rad
  internal probe: reopened=true, target held within 0.05 rad for 60 frames, 50 s post-target hold complete
```

The normal interactive launcher is `scripts/run-isaac-radeon.sh`. `--with-ros2` enables `/clock`, on-demand Storm-backed `/camera/image_raw`, `/camera/camera_info`, `/camera/image/compressed`, and on-demand `/camera/depth/image_raw` + `/camera/depth/camera_info`; adding `--with-cpu-provider` also enables `/joint_states` and `joint_command` position/velocity/effort control. The launcher now ensures the P17 Vulkan depth backend and SPIR-V before adding Isaac's bundled Humble libraries to `LD_LIBRARY_PATH`, so a missing/stale depth backend can be rebuilt without contaminating host `git`/`curl` with Isaac's bundled `libssl`. RGB capture is subscriber-driven at 5 Hz by default and now consumes the Storm `LdrColor` viewport capture directly in memory; `/camera/image/compressed` is encoded from those RGBA bytes without a temporary capture file. Depth shares that subscriber-driven cadence and defaults to 160x90. These are compatibility paths rather than high-rate zero-copy camera paths.

The P12 test model preserves the imported joint/link contract but uses explicitly non-physical proxy dynamics, so that result proves the imported-articulation ROS 2 control path rather than physical fidelity of the robot model. Its proxy geometry is `purpose=guide`, so the same-session depth regression intentionally adds a visible fixture instead of treating guide collision proxies as camera-visible geometry. The close/reopen result proves this bounded imported-stage lifecycle and reacquisition path; it does not yet prove arbitrary user stages or every editor lifecycle transition. The RGB path is PXR/Storm viewport capture. The depth path is a Radeon compatibility sensor built from the active USD camera plus P17 Vulkan ray queries; it currently covers visible Mesh/Cube/Sphere/Cylinder/Cone/Capsule geometry and PointInstancer prototypes, and is **not** RTX Camera, Replicator, RTX annotator, arbitrary USD-renderer geometry, normals/IDs, or RTX depth equivalence. This lane also does **not** prove or replace P22 GPU zero-copy transport, READY/COMPLETE ownership, DMA-BUF/timeline import, payload byte/hash correctness across that transport, or cross-host transport.

The repeated camera timeout observed during direct-buffer bring-up was traced to a redundant `next_viewport_frame_async()` pre-wait before `capture_viewport_to_buffer()`. The capture API already schedules its own `LdrColor` capture; removing that extra wait produced a fresh camera-only raw + CameraInfo + PNG roundtrip on the first capture and a fresh 5/5 simultaneous RGB+depth roundtrip. The same held RX 7800 XT session then completed its 90 s fixture lifetime with zero `Radeon ROS 2 Storm camera capture failed` messages and zero `VkResult: TIMEOUT` messages. The Radeon app now sets `omni.gpu_foundation.startup.skipErrorDialogs=true`, so expected non-NVIDIA startup discovery is not presented as a GPU Foundation error dialog. NVIDIA/CUDA discovery messages remain in the raw Kit log as diagnostics, alongside frequent GL interop warnings and the `omni.scene.optimizer.core` missing-`omni.scene` startup error; renderer/startup noise and broader repeated-session/editor lifecycle coverage remain active compatibility work.

## Fresh-main convergence — 2026-09-17

The daily-use implementation was replayed onto fresh `main` and requalified at runtime-source commit `8652419` on the real RX 7800 XT host. This fresh check is deliberately narrower than the complete 2026-09-16 campaign above.

```text
Radeon app / Storm / URDF / CPU PhysX: PASS
  MESA_VK_DEVICE_SELECT=1002:747e!
  renderer=pxr / HdStormRendererPlugin
  Stage + Property + Content + Console present
  URDF import=true
  CPU simulation steps=90

CPU provider native build: PASS
  P12_JOINTSTATE_AUDIT_SYMBOL=PASS
  CPU_PROVIDER_CUDA_HARDLINK=NO

ROS 2 CPU joint position external roundtrip: PASS
  requested=0.6 rad
  internal final=0.5997573137283325 rad
  external /joint_states target_seen=true

ROS 2 /clock external roundtrip: PASS
  0.050000000, 0.066666667, 0.083333333 s
  monotonic=true

Storm RGB + Radeon Vulkan depth external roundtrip: PASS
  paired occurrences=5/5
  RGB=1280x720 rgba8, 3686400 bytes
  depth=160x90 32FC1, finite pixels=13072
  observed depth range=1.9999994039535522..4.000000953674316 m
```

The detailed position/velocity/effort, P12 imported-robot, reopen, and held-session results above remain the 2026-09-16 hardware receipts for the same promoted daily-use implementation. They are not relabeled as new `8652419` hardware executions.

## Current CUDA / ZLUDA boundary

Fresh RX 7800 XT evidence on 2026-09-17 established a second, separate boundary for the normal editor process: ZLUDA v7-preview.3 can expose the Radeon GPU through the CUDA Driver API, but stock ZLUDA reports HIP's UUID while Omniverse `carb.cudainterop` compares against RADV's Vulkan UUID. On this host both identities refer to PCI `0000:03:00.0`, but the UUID byte strings differ. A bounded HIP interposer now rewrites only `hipDeviceGetUuid()` for the PCI-matched device to the exact selected Vulkan UUID after the real HIP call succeeds.

Measured result with `HIP_VISIBLE_DEVICES=0` and the UUID shim:

```text
cuda:0 = AMD Radeon RX 7800 XT [ZLUDA], 16 GiB
PhysXFoundation: CUDA device 0 found via Driver API
queryCudaDeviceOrdinal: CUDA device ordinal: 0
No CUDA device found for graphics device 0: ABSENT
CUDA error 35 / 801 in the exercised daily-use path: ABSENT
RADEON_DAILY_USE_PROBE daily_use_ready=true
```

The same launcher/runtime also passed a semantic execution oracle rather than discovery alone:

```text
Warp CUDA available=true
device=cuda:0 = AMD Radeon RX 7800 XT [ZLUDA]
kernel: add_one([1, 2, 4, 8])
GPU readback: [2, 3, 5, 9]
kernel_pass=true
```

The reproducible entry point is `scripts/probe-zluda-warp.py`, launched through `scripts/run-isaac-radeon.sh --exec ...`.

Fresh RX 7800 XT evidence on 2026-12-08 extended this boundary with three bounded checks:

```text
Static fatbin inspection (scripts/inspect-cuda-fatbins.py --max-sm 88 on libPhysXGpu_64.so):
  total_modules=61, valid_modules=61, modules_with_ptx=61, modules_with_eligible_ptx=61
  embedded PTX & CUBIN SMs per module: 52, 70, 80, 86, 89, 90, 100, 120

Patched ZLUDA v7-preview.3 PhysX module & function probe (scripts/probe-zluda-physx-modules.py):
  cuda_init=0, device_get=0, context_create=0
  loaded=61/61 (modules_ok=true), first_failure=null
  functions_resolved=465/485 (20 unresolved with CUDA_ERROR_NOT_FOUND=500 concentrated in 4 modules: 3, 17, 22, 44)
  red.global.add.f32 equivalence proof (scripts/probe-zluda-physx-red-f32-equiv.py):
    Module 3 (20 rewrites -> computeArtiCOM=0) + Module 44 (58 rewrites -> all 7 iso_*=0) => 473/485 (97.5%)
    Remaining 12/485 (Modules 17 & 22) isolated to PTX .func + indirect call prototype_N (292 / 136 call sites)
  full receipt: docs/research/PHYSX_GPU_ZLUDA_485_KERNEL_AUDIT_2026-12-08.md

Standalone Warp 1.16.0 + ZLUDA physics/robotics suite (scripts/probe-zluda-warp-standalone.py, no Kit required):
  warp_version=1.16.0, device=AMD Radeon RX 7800 XT [ZLUDA], arch=88, mempool_supported=false (honest fallback)
  scalar_add_one: PASS ([2.0, 3.0, 5.0, 9.0])
  rigid_transform_3d (vec3 + quat): PASS (max_abs_error=0.0)
  atomic_add_1024: PASS (524800.0 == 524800.0)
  physics_integrator_10step_256bodies (gravity + ground bounce): PASS (max_pos_err=8.94e-8, max_vel_err=3.58e-7)

Vulkan timeline-semaphore submission A/B/C bench (scripts/run-vulkan-timeline-submit-bench.sh):
  device=AMD Radeon RX 7800 XT (RADV NAVI32), 64 steps x 4096 floats (64 workgroups), 3 interleaved rounds
  all_oracle_pass=true (max_abs_error=1.55e-6 identical across sync/chained/ring2)
  sync:    1.821 ms/batch (28.45 us/dispatch)
  chained: 0.228 ms/batch (3.56 us/dispatch, 8.00x vs sync)
  ring2:   0.194 ms/batch (3.03 us/dispatch, 9.40x vs sync, 1.18x vs chained)

P18+P19 real Vulkan Ray Query + PointCloud Compaction chained A/B/C bench (scripts/run-p19-chained-ab-bench.sh):
  device=AMD Radeon RX 7800 XT (RADV NAVI32), 4096 rays x 12-cube scene (1840 hits), 64 frames x 3 rounds
  bit-exact parity across separate vs chained: p18_summary_exact=true, p19_meta_exact=true, p19_points_exact=true
  separate (2 submits):      0.547 ms/frame
  chained (1 submit):        0.327 ms/frame (1.67x vs separate)
  chained_ring3 (3 slots):   0.110 ms/frame (4.96x vs separate, 2.96x vs chained)

ZLUDA capability & UUID shim audit (scripts/probe-zluda-attributes.py + ISAAC_RADEON_COMPAT_TRACE):
  device=AMD Radeon RX 7800 XT [ZLUDA], driver_version=13000, pci_bus_id=0000:03:00.0
  advertised_sm=88, total_mem_bytes=17163091968
  MEMORY_POOLS_SUPPORTED(115)=1 (wired to HIP stream-ordered mempools in patch 0004)
  VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED(102)=0 (honestly disabled)
  HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED(103)=1, TIMELINE_SEMAPHORE_INTEROP_SUPPORTED(114)=1 (wired in patch 0007; P20-P22 Vulkan DMA-BUF remains authoritative for sensors)
  SHIM trace: action=rewritten, real_uuid=62656130-3164-6333-3362-313939326534 -> served_uuid=00000000-0300-0000-0000-000000000000

Live restored Isaac Sim 6.0.1 + ZLUDA probes (2026-12-08, /data/isaacsim -> ~/isaacsim, patches 0001..0008):
  Radeon daily-use (run-isaac-radeon.sh --no-window --exec scripts/probe-radeon-daily-use.py): PASS (rc=0)
    daily_use_ready=true, renderer=pxr/HdStormRendererPlugin, Stage+Property+Content+Console=true, urdf_imported=true, 90 simulation steps, startup_error_dialogs_suppressed=true
  In-Kit Warp (run-isaac-radeon.sh --no-window --exec scripts/probe-zluda-warp.py): PASS (rc=0)
    Omniverse GPU0: AMD Radeon RX 7800 XT (RADV NAVI32), Active=Yes:0, 16368 MB
    Warp cuda:0: AMD Radeon RX 7800 XT [ZLUDA] (16 GiB, sm_88, mempool enabled)
    kernel_output=[2.0, 3.0, 5.0, 9.0], kernel_pass=true, SHIM trace events=28
  Newton 1.2.1 GPU Physics (scripts/probe-zluda-newton-gpu-physics.py --steps 90): PASS (rc=0)
    newton_version=1.2.1 (bundled in Isaac Sim 6.0.1), warp_version=1.16.0, SolverXPBD on cuda:0
    0.5 m cube dropped from z=2.0 m onto ground plane: z_final=0.2453 m (expected rest 0.25 m), fell_and_landed=true
  In-Kit live GPU-PhysX & omni.physx.tensors (patches 0005-0008; historical early HSA fault & 20 missing functions RESOLVED):
    libPhysXGpu_64.so: 50/50 cu* symbols exported, 61/61 modules loaded, 485/485 (100%) kernels resolved & executed
    scripts/probe-zluda-physx-convex-and-particles.py: convexHull (0.03 mm error) + 216-particle PxPBDParticleSystem PASS
    scripts/probe-zluda-physx-tensors.py (ArticulationView + RigidContactView on cuda:0):
      target_dof=0.75 -> final_dof=0.749985 rad, DropCube z=0.8973 -> 0.2500 m, max_contact_force_z=431.40 N: PASS
```

This closes the Omniverse Vulkan↔CUDA **device identity mapping** failure, proves in-Kit Warp execution and live Newton GPU physics, and confirms that under the 8-patch ZLUDA series (`0001`–`0008`), all 61 `libPhysXGpu_64.so` CUDA modules and 485/485 kernels compile and execute cleanly (including rigid bodies, articulations, `convexHull`, `PxPBDParticleSystem`, and `omni.physx.tensors` `ArticulationView`/`RigidContactView`), plus Vulkan ↔ CUDA/HIP external memory & binary/timeline semaphore interop. VMM (`VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED=0`), multi-GPU P2P, and proprietary NVIDIA OptiX/RTX/DLSS/TensorRT semantics remain honestly unsupported boundaries.

For the currently observed low-level PhysX raycast boundary, the native route is closed and remains authoritative. See [`research/PHYSX_GPU_ZLUDA_485_KERNEL_AUDIT_2026-12-08.md`](research/PHYSX_GPU_ZLUDA_485_KERNEL_AUDIT_2026-12-08.md) for the 485-kernel and runtime fault audit.

```text
PASS_LOWLEVEL_PHYSX_RAYCAST
cuda-avoidable
-> keep native CPU/Vulkan authority
-> isolate residual CUDA-linked preload noise
-> do not admit ZLUDA for this boundary
```

A `libcuda.so.1` preload failure can still appear from unrelated Isaac components while this bounded CPU PhysX oracle succeeds. No `PASS_ZLUDA_WARP_ORACLE` or `READY_ZLUDA_ISAAC_FIXTURE` was required or reached for this boundary. This does not claim that every Isaac CUDA dependency is avoidable, that ZLUDA works with Isaac Sim, or that general CUDA/GPU PhysX/RTX semantics are available on Radeon.

## Governing boundary

```text
COMMONIZE MECHANISMS; PRESERVE OWNER TRUTH AND AUTHORITY.
UNKNOWN != MISSING != FALSE != DENIED.
```

GPU sensor ownership chain:

```text
P18 async loaned GPU LiDAR
-> P19 compaction
-> P20 external memory/timeline
-> P21 completion/deferred retirement/reacquire/reuse authority
-> P22 transport adaptation
```

P21 remains sole authority for allocation identity, READY/COMPLETE, cancellation, retirement, reacquire, and reuse.

## Historical Phase Archives (P11 / P22)

The 2026-09 P22 (`#49`) and P11 (`#57`) frontier freeze notes remain archived in their owner-local canonical pointers and research receipts; do not promote historical prep cuts without fresh exact-head qualification:

- **P22 canonical ROS `rosidl::BufferBackend` transport:** [`docs/CURRENT_P22_FRONTIER.md`](CURRENT_P22_FRONTIER.md) and [`docs/research/P22_POST_GREEN_ADMISSION_HARDENING_2026-09-04.md`](research/P22_POST_GREEN_ADMISSION_HARDENING_2026-09-04.md) (P22 local DMA-BUF/timeline primitives are on `main`; two-process ROS `rosidl::BufferBackend` closure remains future work; do not promote `prep/p22-post-green-lifecycle-20260903` before exact single-lease Gate A+B GREEN).
- **P11 normal-map semantics:** [`docs/CURRENT_P11_FRONTIER.md`](CURRENT_P11_FRONTIER.md) (superseded for daily use by `HdRadeonPathTracer` and `scripts/run-radeon-visual-fidelity.sh` on `main`).
- **2026-09 GitHub Hosted pre-start incident receipts:** [`docs/research/GITHUB_HOSTED_PRESTART_FAILURE_2026-09-03.md`](research/GITHUB_HOSTED_PRESTART_FAILURE_2026-09-03.md), [`docs/research/GITHUB_HOSTED_PRESTART_RECOVERY_CHECKLIST_2026-09-03.md`](research/GITHUB_HOSTED_PRESTART_RECOVERY_CHECKLIST_2026-09-03.md), and [`docs/research/GITHUB_HOSTED_PRESTART_RECHECK_2026-09-04.md`](research/GITHUB_HOSTED_PRESTART_RECHECK_2026-09-04.md). Do not bypass hosted-first qualification by moving newly changed static authority to self-hosted runners.

## Non-goals / forbidden promotion

- no fake CUDA device or fabricated `cuInit()` success;
- no fabricated RTX renderer capability;
- no duplicate P22 allocator/lifetime/completion authority;
- no raw process-local handle integers presented as cross-host transport;
- no synthetic result promoted to hardware evidence;
- no prep mechanism promoted before its prerequisite qualified cut;
- no normal-map/roughness/metallic/opacity claim without its own qualified evidence;
- no zero-copy claim without measured end-to-end no-payload-copy evidence on the exercised route.
