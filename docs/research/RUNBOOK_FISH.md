# isaac-radeon-bridge — fish runbook

This runbook describes the current `main` workflow (Radeon daily-use lane + P6–P22 local primitives). Older `v15` / `v17` / `v19` documents remain as historical reproduction notes, not as the current roadmap.

All executable Kit probes are bounded by application quit timeouts and/or a process timeout. Hardware gates write a machine-readable marker plus `RUNNER_EXIT_CODE`; use the matching classifier rather than judging success from process exit alone.

## 0. Environment & Radeon daily-use quick start

From the repository root:

```fish
set -x ISAAC ~/isaacsim
mkdir -p results
```

The tested Radeon target is an RX 7800 XT through Mesa RADV. The scripts select the expected Vulkan device where required.

For interactive daily use with PXR/Storm, URDF import, optional CPU provider, and bundled Humble ROS 2 (`/clock`, `/joint_states`, `joint_command`, Storm RGB, Vulkan metric depth):

```fish
./scripts/run-isaac-radeon.sh
./scripts/run-isaac-radeon.sh --with-cpu-provider --with-ros2
```

## 1. Fast static/offline audit

```fish
./scripts/static-audit.sh
./scripts/run-offline-audit.sh $ISAAC results/offline.log
./scripts/probe-isaac-install.sh $ISAAC results/isaac-install.txt
./scripts/probe-cachyos-compat.sh $ISAAC
```

These checks are useful before spending self-hosted runner time, but they do not replace the hardware gates.

## 2. CPU provider / physics baseline

The current CPU-provider stack underpins the P6–P12 sensor and articulation gates. Useful direct entry points include:

```fish
./scripts/build-cpu-provider.sh $ISAAC $PWD/_deps/usd-release

./scripts/run-cpu-provider-imu-live.sh $ISAAC results/imu.log
./scripts/run-cpu-provider-contact.sh $ISAAC results/contact.log
./scripts/run-cpu-provider-joint-state.sh $ISAAC results/joint-state.log
./scripts/run-cpu-provider-effort.sh $ISAAC results/effort.log

./scripts/run-p10-base-compat.sh $ISAAC results/p10/base-compat.log
./scripts/run-p12-dual-scorpion.sh $ISAAC results/p12/dual-scorpion.log
```

If `_deps/usd-release` is absent, use the repository bootstrap flow rather than mixing arbitrary OpenUSD or Carbonite versions into the Isaac 6.0.1 ABI.

## 3. P13 — Vulkan compute

P13 validates the exact RX 7800 XT target, deterministic compute correctness against a CPU oracle, GPU timestamps, dispatch latency, transfer roundtrip, and Vulkan capability evidence.

```fish
mkdir -p results/p13
./scripts/run-p13-vulkan-compute.sh results/p13/local.log
python3 scripts/classify-p13-vulkan-compute.py results/p13/local.log
```

Correctness/device selection are hard gates. Performance is evidence, not an arbitrary pass/fail threshold.

## 4. P14 — Vulkan ray

P14 validates Vulkan Ray Query and RT Pipeline behavior against a CPU oracle.

```fish
mkdir -p results/p14
./scripts/run-p14-vulkan-ray.sh results/p14/local.log
python3 scripts/classify-p14-vulkan-ray.py results/p14/local.log
```

The runner bootstraps the pinned Vulkan headers/glslang path it needs, compiles the shaders, builds the C++ probe, and executes the bounded benchmark.

## 5. P15–P22 — Vulkan ray, GPU LiDAR ownership chain, and local DMA-BUF primitives

P15 exercises multiple BLAS, many TLAS instances, TLAS UPDATE, divergent and LiDAR-style rays, then loads the reusable Vulkan ray backend directly into the Isaac Kit process:

```fish
mkdir -p results/p15
./scripts/run-p15-scene-ray.sh $ISAAC results/p15/local.log
python3 scripts/classify-p15-scene-ray.py results/p15/local.log
```

The runner internally sets the validated opt-in backend variables for its Kit probe:

```text
ISAAC_RADEON_VULKAN_RAY_LIB
ISAAC_RADEON_VULKAN_RAY_SPV
ISAAC_RADEON_RAY_BACKEND=vulkan
ISAAC_RADEON_RAY_BACKEND_STRICT=1
```

Do not globally export the strict P15 settings merely to make unrelated Isaac workloads use the experimental backend. PhysX remains the normal fallback for unsupported or semantics-sensitive queries.

Merged mainline progression beyond P15 (all under `scripts/run-pNN-*.sh` with matching `scripts/classify-pNN-*.py`):

- `P16` (`run-p16-persistent-scene.sh`) — persistent per-prim BLAS/TLAS cache and identity-aware sensor adapter.
- `P17` (`run-p17-scene-hardening.sh`) — USD prototype/PointInstancer sharing, collision filters, lifetime stress, and GPU-resident LiDAR input.
- `P18` (`run-p18-async-gpu-lidar.sh`) — loaned async GPU LiDAR frames with timeline-semaphore lifecycle.
- `P19` (`run-p19-gpu-pointcloud.sh`) — GPU hit compaction into GPU point-cloud frames + same-device consumer.
- `P20` (`run-p20-zero-copy-interop.sh`) — external-memory/timeline export and explicit ownership handoff.
- `P21` (`run-p21-deferred-retirement.sh`) — timeline-driven deferred retirement and canonical reacquire/reuse authority.
- `P22 local primitives` (`run-p22-linux-native-caps.sh`, `run-p22-dmabuf-drm-loans.sh`, `run-p22-vulkan-drm-timeline-bridge.sh`, `run-p22-phase2-same-allocation.sh`) — Linux external-memory capabilities, DMA-BUF/DRM timeline loans, and same-allocation OPAQUE_FD↔DMA_BUF parity.

## 6. CI is the canonical milestone gate

The self-hosted workflows are the canonical evidence for milestone completion:

```text
P6   .github/workflows/p6-live-imu.yml
P7   .github/workflows/p7-contact.yml
P8   .github/workflows/p8-joint-state.yml
P9   .github/workflows/p9-effort.yml
P10  .github/workflows/p10-base-compat.yml
P11  .github/workflows/p11-storm-viewport.yml
     .github/workflows/p11-storm-visual-fidelity.yml
     .github/workflows/p11-storm-dome-separation.yml
P12  .github/workflows/p12-dual-scorpion.yml
P13  .github/workflows/p13-vulkan-compute.yml
P14  .github/workflows/p14-vulkan-ray.yml
P15  .github/workflows/p15-scene-ray.yml
P16  .github/workflows/p16-persistent-scene.yml
P17  .github/workflows/p17-scene-hardening.yml
P18  .github/workflows/p18-async-gpu-lidar.yml
P19  .github/workflows/p19-gpu-pointcloud.yml
P20  .github/workflows/p20-zero-copy-interop.yml
P21  .github/workflows/p21-deferred-retirement.yml
P22  .github/workflows/p22-linux-native-capabilities.yml
     .github/workflows/p22-phase2-same-allocation.yml
```

A local probe is useful for diagnosis, but a milestone should only be called green after its structured classifier/evidence and same-head regression gates succeed on the intended runner.

## 7. What not to use as the current API

The repository contains old provider repair scripts, one-off `patch-*` diagnostics, historical Storm launch variants, and early provider pipeline documents. They are intentionally retained when they preserve reproducibility of a compatibility decision.

For normal work:

- start from the documented `run-p*` scripts;
- use the matching `classify-p*` script;
- use `scripts/common-env.sh` and bootstrap helpers rather than copying environment logic;
- consult `scripts/README.md` before treating a diagnostic helper as a stable interface.

## 8. Next development boundaries

P16–P21 and the P22 local external-memory/DMA-BUF primitives are already merged into `main`. Current unmerged frontiers are tracked in:

- `docs/CURRENT_STATUS.md` — global routing index (Radeon daily-use lane, ZLUDA boundary, active frontiers).
- `docs/CURRENT_P22_FRONTIER.md` — Priority 1: two-process ROS `rosidl::BufferBackend` transport on `diag/p22-backend-endpoint-match-control` and post-GREEN prep on `prep/p22-post-green-lifecycle-20260903`.
- `docs/CURRENT_P11_FRONTIER.md` — Priority 2: isolated P11 normal-map gate on `feat/p11-normal-map-gate-20260903`.
- branch `feat/zluda-cuda-compat` — experimental PCI-scoped ZLUDA/RADV UUID shim, Warp execution oracle, and PhysX SM-selection patch/probe.

## 9. Self-hosted runner recovery

Hardware workflows require a `self-hosted` Radeon runner. If GitHub-hosted jobs are GREEN while all `runs-on: self-hosted` jobs remain queued and no self-hosted job is in progress, treat runner availability as an operational boundary before changing Isaac/Radeon code.

The repository's prior runner evidence used this installation directory:

```fish
cd ~/github-runners/isaac-radeon-bridge
```

For a runner installed as a systemd service, use the GitHub-provided service helper:

```fish
sudo ./svc.sh status
sudo ./svc.sh start
sudo ./svc.sh status
```

A healthy runner should then pick up the oldest compatible queued job. Do not create extra hardware runs merely to test whether the runner is online; use the already-queued P22/P11 gates first.

If `svc.sh` reports that no service is installed, run the configured runner interactively only for diagnosis:

```fish
./run.sh
```

The terminal should reach the connected/listening state before expecting queued Actions jobs to start. Stop the foreground runner with `Ctrl-C` after diagnosis rather than starting a second copy alongside a working service.

Current priority when the runner returns:

```text
1. P22 p22-isaac-parent-synthetic chained Gate A -> Gate B
2. P11 p11-storm-visual-fidelity
3. legacy/stale queued jobs are not authority
```

Do not move these hardware gates to GitHub-hosted runners to bypass an offline self-hosted runner. Real Isaac installation, `/dev/dri`, RX 7800 XT Vulkan/RADV, external-memory import, GPU lifetime and framebuffer evidence remain self-hosted-only boundaries.
