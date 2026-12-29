# Script map

`scripts/` contains stable milestone entry points, shared infrastructure, and historical diagnostic/repair helpers. Do not assume every script is a supported runtime API.

## Stable milestone & daily-use entry points

For interactive Radeon daily use on `main`, prefer the top-level official-parity entry points (`./install.sh`, `./isaac-sim.sh`, `./python.sh`, `./isaac-sim.newton.sh`) or the Docker wrapper (`./scripts/docker-isaac.sh`). The legacy Kit launcher helper is also preserved:

```text
../install.sh [--with-rocm-torch] [--isaac-root DIR]
dev.sh [build | shaders | test | audit | xray | shader-lab | upstream | exp | gpu | quality | kit | docker | sync-6.2 | clean-pyc]
docker-isaac.sh [isaac-sim.sh | isaac-python ...]
setup-radeon-env.sh [--doctor | --report | --install-deps | --bootstrap | --install-rocm-torch]
run-radeon-regression-suite.sh [--offline | --quick | --full | --only G1,G2 | --list]
run-isaaclab-radeon.sh [--bootstrap | --bootstrap-lerobot | --verify | --verify-vision | --verify-pathtracer | demo-vla | train ...]
run-isaac-radeon.sh [--with-cpu-provider] [--with-ros2]
port/static_checks.py --isaac DIR --bridge .   # GPU-free Isaac Sim release porting suite (see scripts/port/README.md)
```

### Internal developer workflow toolkit (`scripts/devtools/` via `dev.sh`)

- `./scripts/dev.sh shaders [--all | --only SUBSTR]` — parallel incremental `glslangValidator` + `spirv-val` compile (~0.4 s for all 16 shaders, stages `.spv` directly into `build/hd-radeon-pathtracer/plugin/`).
- `./scripts/dev.sh xray [shaders --check | env | symbols QUERY | isaaclab-api]` — zero-dependency cross-language inspector checking GLSL↔C++ push-constant parity, LDS budgets, env var coverage, line-range symbols, and Isaac Lab v3.0→v3.2 deprecated APIs.
- `./scripts/dev.sh shader-lab [compile | bench --scene warehouse_like --moving | ab --a atrous --b wmma]` — cached 256-SPP Ground-Truth GPU benchmarks across 3 scenes (`cornell`, `warehouse_like`, `robotics_table`), orbital moving-camera temporal flicker metrics, and 4-panel visual A/B diff + zoom PNG sheets.
- `./scripts/dev.sh upstream [snapshot | diff OLD NEW | zluda-prs]` — tracks Isaac Lab / Isaac Sim 7.0 (`ovstage`/`ovphysx`) package & binary drift and live `vosen/ZLUDA` / `ROCm/rocm-systems` / `RenderKit/oidn` PR/issue states.
- `./scripts/dev.sh exp [record | list | diff RUN_A RUN_B | best --metric KEY]` — local gitignored `.dev-runs/ledger.jsonl` experiment ledger that auto-parses `MARKER={...}` JSON outputs.

### One-command integrated regression runner

Use `scripts/run-radeon-regression-suite.sh` to validate both offline static/unit/ZLUDA contracts and live AMD Radeon hardware gates in one command with structured JSON receipts bound to the exact `HEAD` SHA and GPU identity:

- `./scripts/run-radeon-regression-suite.sh --offline` — zero-GPU static audit (`static-audit.sh`), offline `pytest`, ZLUDA patch-series verification (legacy 13 + staged `master` 10), and doctor JSON check (`4` gates, ~15 s).
- `./scripts/run-radeon-regression-suite.sh --quick` — `--offline` + core RX 7800 XT hardware gates (`kitless-pathtracer`, `pathtracer-v73-kitless-v2`, `pathtracer-v73-adversarial`, `isaaclab-cuda-graph`, `physx-mesh-collisions`, `physx-gpu-cpu-parity`, `pathtracer-v72`; `11` gates).
- `./scripts/run-radeon-regression-suite.sh --full` — `--quick` + `official-compat`, `storm-visual-fidelity`, `pathtracer-restir-gi`, `pathtracer-multicam-rl`, `p22-two-process-ipc`, and `nav2-closed-loop` (`17` gates).
- `./scripts/run-radeon-regression-suite.sh --list` / `--only <gate1,gate2>` / `--json-summary <path>` / `--check-baseline` (enforces `scripts/check-regression-receipt.py` against `ci/rx7800xt-regression-baseline.json`).
- `./python.sh -B scripts/probe-warehouse-mdl-pathtracer.py` — live RX 7800 XT Omniverse S3 warehouse MDL/texture path-tracing (`full_warehouse.usd` + `small_warehouse_digital_twin.usd`) + Newton GPU visual drop & Reset-on-Stop verification probe (network-backed S3 USD assets; run manually alongside `--quick`/`--full`).

Prefer these for current manual milestone validation:

```text
run-p10-base-compat.sh
run-p11-storm-visual-fidelity.sh
run-p11-storm-dome-separation.sh
run-p12-dual-scorpion.sh
run-p13-vulkan-compute.sh
run-p14-vulkan-ray.sh
run-p15-scene-ray.sh
run-p16-persistent-scene.sh
run-p17-scene-hardening.sh
run-p18-async-gpu-lidar.sh
run-p19-gpu-pointcloud.sh
run-p20-zero-copy-interop.sh
run-p21-deferred-retirement.sh
run-p22-linux-native-caps.sh
run-p22-dmabuf-drm-loans.sh
run-p22-vulkan-drm-timeline-bridge.sh
run-p22-phase2-same-allocation.sh
```

P6–P9 are also preserved as focused CPU-provider sensor runners in their corresponding workflow paths.

Use the matching classifier for structured evidence:

```text
classify-p10-base-compat.py
classify-p11-storm-viewport.py
classify-p11-dome-separation.py
classify-p12-dual-scorpion.py
classify-p13-vulkan-compute.py
classify-p14-vulkan-ray.py
classify-p15-scene-ray.py
classify-p16-persistent-scene.py
classify-p17-scene-hardening.py
classify-p18-async-gpu-lidar.py
classify-p19-gpu-pointcloud.py
classify-p20-zero-copy-interop.py
classify-p21-deferred-retirement.py
classify-p22-linux-native-caps.py
classify-p22-dmabuf-drm-loans.py
classify-p22-vulkan-drm-timeline-bridge.py
classify-p22-phase2-same-allocation.py
classify-p22-ros-lifecycle.py
```

P6–P21 and the P22 local external-memory/DMA-BUF primitives are merged into `main`. See `docs/CURRENT_STATUS.md`, `docs/CURRENT_P22_FRONTIER.md`, and `docs/CURRENT_P11_FRONTIER.md` for active unmerged frontiers.

## Shared infrastructure

Important shared helpers include:

- `common-env.sh` — common environment, device selection, extension folders, timeout helpers.
- `bootstrap-vulkan-headers.sh` — exact pinned Vulkan header bootstrap used by GPU gates.
- `bootstrap-glslang.sh` — exact pinned shader compiler bootstrap used by ray gates.
- `build-cpu-provider.sh` — CPU prim-data provider build.
- `prepare-provider-source.sh` — exact pinned Isaac provider source preparation.
- `prepare-dual-scorpion-upstream.sh` — pinned Dual Scorpion source preparation.
- `bootstrap-zluda.sh` — pinned/hashed ZLUDA v7-preview.3 bootstrap for the interactive Radeon CUDA-compatibility lane.
- `ensure-zluda-physx-sm-selection.sh` — builds the pinned one-line-selection ZLUDA fix that rejects PTX targets newer than ZLUDA's advertised CUDA compute capability before choosing a fatbin image.
- `ensure-zluda-radv-uuid-shim.sh` — builds the bounded HIP UUID interposer (with optional `ISAAC_RADEON_COMPAT_TRACE` JSONL Real→Served logging) used to make Omniverse match the selected RADV and ZLUDA views of the same PCI GPU.
- `inspect-cuda-fatbins.py` — static NVIDIA fatbin/PTX/cubin container inspector (no CUDA/GPU required) for enumerating embedded SM targets and compression flags in `libPhysXGpu_64.so` or arbitrary binaries.
- `probe-zluda-attributes.py` — audits ZLUDA CUDA Driver API device identity, UUID matching, and capability-honesty attributes (e.g., `MEMORY_POOLS_SUPPORTED`, VMM, POSIX-FD handles).
- `bench-telemetry.py` — zero-dependency Linux AMD DRM sysfs wrapper that samples `gpu_busy_percent`, VRAM baseline/peak/delta (`mem_info_vram_used`), SCLK, temperature, and power around any benchmark command and prints a `BENCH_TELEMETRY={...}` JSON receipt.
- `probe-zluda-physx-modules.py` — loads the installed PhysX GPU module table (61 modules) and checks `PxGpuGetCudaFunctionTable` (485 functions) through ZLUDA.
- `probe-zluda-physx-red-f32-equiv.py` — verifies that rewriting PTX `red.global.add.f32` to sink-register `atom.global.add.f32` resolves all 8 remaining red-instruction PhysX kernels (Modules 3 & 44).
- `ensure-pxr-storm-shadow-shim.sh` — builds `compat/pxr-storm-shadow-shim.cpp`, enabling native OpenUSD 25.11 Hydra Storm dynamic shadow maps (`HdxTaskController::SetEnableShadows`, `UsdLux.ShadowAPI` `shadow:enable` bridge, `HdxShadowParams`, scene `shadowCollection`) and optional stage-lighting mode (`ISAAC_RADEON_STORM_STAGE_LIGHTING=1`).
- `run-radeon-showcase-demo.sh` / `demo-radeon-full-showcase.py` — interactive real-time Isaac Sim 6.0.1 showcase combining GPU articulated robot arm (`SolverFeatherstone`), 16×16 cloth draping (`SolverVBD`), 768-particle MPM fluid dam-break (`SolverImplicitMPM`), and native 2048×2048 Hydra Storm dynamic cast shadows + normal-mapped backdrop + studio IBL (supports both live GUI and headless `ISAAC_RADEON_DEMO_CAPTURE_DIR` PNG verification).
- `run-radeon-visual-fidelity.sh` / `probe-radeon-visual-fidelity.py` — 4-check 1280×720 RX 7800 XT Hydra Storm visual fidelity gate verifying PBR color separation + DomeLight IBL, UV checkerboard texture, tangent-space normal-map relief delta, native `UsdLux.ShadowAPI` OFF→ON dynamic cast shadows, and sun-rotation shadow motion.
- `probe-zluda-isaac-gpu-physx.py` — in-Kit live GPU-PhysX rigid-body drop oracle under ZLUDA (launched via `run-isaac-radeon.sh --exec`).
- `probe-zluda-newton-gpu-physics.py` — live Newton 1.2.1 (`SolverXPBD`, bundled in Isaac Sim 6.0.1) GPU rigid-body contact simulation oracle on `cuda:0` through Warp + ZLUDA.
- `probe-zluda-newton-full-physics.py` — 5-domain Newton 1.2.1 GPU physics suite on `cuda:0` via Warp + ZLUDA: rigid stack contact (`SolverXPBD`), articulation PD control (`SolverFeatherstone`), cloth drape & sphere collision (`SolverVBD`), fluid dam-break (`SolverImplicitMPM` eager non-graph loop), and 256-env parallel stepping.
- `probe-zluda-newton-rl-train.py` — 256-env GPU parallel CartPole reinforcement learning training proof on `cuda:0` via Newton 1.2.1 + Warp 1.16.0 + ZLUDA (on-GPU tanh MLP policy + antithetic NES + Adam convergence verification).
- `probe-zluda-warp.py` — in-Kit CUDA execution oracle: JIT/launches a small Warp kernel on `cuda:0`, synchronizes it, and validates GPU result readback rather than accepting discovery alone.
- `probe-zluda-warp-standalone.py` — standalone (no Kit required) Warp + ZLUDA robotics/physics execution suite (scalar, 3D rigid transform, GPU atomics, 10-step ground-contact physics integrator) validated against CPU oracles.
- `run-vulkan-timeline-submit-bench.sh` / `classify-vulkan-timeline-submit-bench.py` — same-process A/B/C Vulkan timeline-semaphore submission benchmark (`sync` vs `chained` vs `ring2`) with mandatory CPU-oracle parity gating.
- `run-p19-chained-ab-bench.sh` / `probe-p19-chained-ab.py` — real-device P18+P19 Vulkan Ray Query + PointCloud Compaction A/B/C benchmark (`separate` vs `chained` vs `chained_ring3`) with bit-exact point/summary parity verification.
- `build-ubuntu-pathtracer-docker.sh` — compiles a portable zero-RPATH Ubuntu 24.04 (`glibc 2.39`) `libhdRadeonPathTracer.so` + SPIR-V bundle inside Docker for `--pathtracer-plugin-dir` prebuilt packaging.
- `probe-radeon-pathtracer-v4-features.py` — live hardware probe verifying `HdRadeonPathTracer v4` bindless `VkImage` `sampler2D`, SVGF-lite temporal reprojection, 16-light power-weighted CDF NEE, `UsdGeom.BasisCurves`, `UsdGeom.Points`, thin-lens DoF, and Orthographic cameras.
- `probe-radeon-pathtracer-v7-features.py` — live hardware probe verifying `HdRadeonPathTracer v7` Emissive/AO texture maps, Emissive Mesh Light NEE, `UsdLux.CylinderLight`, `UsdLux.PortalLight`, ReSTIR-GI indirect bounce, and 5-AOV Vulkan → ROCm HIP zero-copy `OPAQUE_FD` import.
- `probe-radeon-pathtracer-restir-gi-spatial.py` — live RX 7800 XT 4-mode benchmark (`128-SPP ref` vs `4-SPP MC` vs `Temporal-only ReSTIR-GI` vs `Spatial ReSTIR-GI`, denoiser OFF) measuring Laplacian HF noise, RMSE/PSNR, energy unbiasedness, 6 cm thin-wall zero light-leakage, and frame-time overhead.
- `probe-zluda-physx-mesh-collisions.py` — live 6-case GPU-PhysX 5 mesh-to-mesh & primitive-vs-trimesh collision probe under ZLUDA (`convexHull`, `convexDecomposition`, `triangleMesh`, SDF, and 36-body concave bowl drop).
- `probe-physx-mesh-manipulation-rl.py` — live 16-env vectorized GPU-PhysX 5 complex-mesh manipulation RL training loop (`convexDecomposition` tori pushed inside concave `triangleMesh` trays via `omni.physics.tensors` GPU views + PyTorch ROCm REINFORCE policy + `HdRadeonPathTracer v7.1` showcase capture).
- `probe-isaaclab-vision-and-graph.py` — live Isaac Lab Vision RL (`NewtonWarpRenderer`, `use_cuda_graph=True`), default-renderer fallback check, and Warp/PyTorch CUDA Graph capture probe.
- `dev.sh` — unified fast developer CLI: incremental shader/C++ rebuild (`build`), offline checks (`test`, `audit`), live v8.0 RTX-RT 2.0 GPU probe (`gpu`), 256-SPP Ground-Truth quality gate (`quality`), Kit regression probes (`kit`), Ubuntu 24.04 Docker plugin build (`docker`), and 6.2.0 sync checks (`sync-6.2`).
- `probe-pathtracer-v8-rtxrt2.py` / `verify-pathtracer-quality.py` / `train-radeon-neural-denoiser.py` — `HdRadeonPathTracer v8.0/v8.1` RTX-RT 2.0 verification (SHaRC, TAAU/DLAA, 6-stage Wavefront SER, Specular ReSTIR, FP16 WMMA Neural Denoiser), 256-SPP unbiased MC Ground-Truth PSNR/blotch/TIR quality gate, and ROCm PyTorch WMMA weight trainer.
- `probe-gpu-sensor-adapters.py` — live verification of drop-in `ISAAC_RADEON_SENSOR_COMPAT=1` `Camera` and `LidarRtx` adapters.
- `probe-isaaclab-radeon-pathtracer-renderer.py` — live RX 7800 XT verification of the native kitless `RadeonPathTracerRenderer` backend in Isaac Lab `v3.0.0` / `v3.1.0` (`ISAAC_RADEON_RENDERER=pathtracer`, zero-BLAS-rebuild dynamic TLAS sync, 5-AOV Vulkan → HIP zero-copy PyTorch output).
- `probe-isaac7-ovstage-ovphysx.py` — forward-readiness probe for Isaac Sim 7.0's modular kitless stack (`ovstage 0.4+` + `ovphysx 0.8+` DirectGPU PhysX via ZLUDA + Warp 1.20+ + clean-room Vulkan `libradeon_pathtracer_engine.so` rendering with zero Kit/`ovrtx`/OptiX).
- `probe-radeon-pathtracer-v72-materialx-udim-1080p.py` — live RX 7800 XT verification of `HdRadeonPathTracer v7.2` MaterialX multi-hop node graphs, Multi-UV (`st0` + `st1`), `<UDIM>` multi-tile bindless lookup, and 1920×1080 12-light + glass ping-pong throughput.
- `probe-radeon-pathtracer-multicam-zerocopy-rl.py` — live 4-camera × 5-AOV zero-copy `HdRadeonPathTracer v7.1` → ROCm HIP → PyTorch `cuda:0` Vision-RL CNN training probe via `compat/radeon_pathtracer_tensor_bridge.py`.

## Current ray/LiDAR & transport progression

- P15 — scene-scale ray benchmark + in-process Isaac raycast/LiDAR bridge.
- P16 — persistent per-prim BLAS/TLAS cache and identity-aware sensor adapter.
- P17 — shared prototype BLAS, USD collision filters, lifetime stress, GPU-generated LiDAR input, and PointInstancer prototype sharing.
- P18 — loaned GPU-resident LiDAR output frames, timeline completion, GPU summary consumer, and explicit compatibility readback.
- P19 — GPU LiDAR hit compaction into GPU point-cloud frames + same-device consumer.
- P20 — external-memory/timeline export for same-device zero-copy consumers with explicit ownership handoff.
- P21 — timeline-driven deferred retirement and canonical reacquire/reuse authority.
- P22 — Linux/Vulkan external-memory capability gates, DMA-BUF/DRM timeline loan contract, same-allocation OPAQUE_FD↔DMA_BUF parity, and two-process ROS 2 Rolling `rosidl::BufferBackend` zero-copy `PointCloud2` IPC (`benchmark-ros2-rolling-zerocopy-e2e.sh`).

The reusable native backends live under `tools/` and the Kit-side adapters under `experiments/sensory_lite/`; these gates are not merely subprocess benchmarks.

## Diagnostic / reproducibility helpers & `scripts/legacy/`

Files named `patch-*`, early `probe-*`, `repair-*`, old Storm launch variants, and older provider-pipeline helpers record concrete compatibility investigations. Some are still invoked by workflows or build preparation; others are retained to explain/reproduce earlier fixes.

Zero-reference superseded one-shot probes (early bundled-ROS 2 subscriber probes, early Storm/P17/CUDA-Graph experiments, and `run-provider-pipeline.sh`) have been moved cleanly into **`scripts/legacy/`** (24 files, preserved with relative-root paths intact and syntax-checked by `static-audit.sh`) to keep top-level `scripts/` focused on active entry points and CI gates.

They should be treated as **diagnostic implementation artifacts**, not as the preferred user-facing command surface.

Do not delete one solely because its name contains an older milestone. Check workflow/build references and the pinned-source transformation chain first.

## Rule for new work

Follow `docs/RESEARCH_FIRST_INTEGRATION_POLICY.md`. For P16 and later, prefer:

1. broad upstream/adjacent-field/historical/paper research before substantial implementation;
2. one stable `run-pNN-*.sh` entry point;
3. one structured `classify-pNN-*.py` hard gate;
4. reusable native/runtime code outside ad-hoc patch scripts where possible;
5. diagnostic scripts only when they preserve a specific reproducible investigation;
6. measured evidence in CI before updating the project status documentation.
