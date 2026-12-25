# Documentation Index

Curated documentation for `isaac-radeon-bridge`. All hardware status claims are anchored to measured AMD Radeon RX 7800 XT and Radeon 8060S receipts.

## Current Status & Frontiers
- [`BENCHMARKS_AND_METHODOLOGY.md`](BENCHMARKS_AND_METHODOLOGY.md) — Three-tier validation taxonomy (Kernel / Subsystem / Application), exact scene/physics/render configurations, VRAM receipts, and `bench-telemetry.py` reproducibility guide.
- [`CURRENT_STATUS.md`](CURRENT_STATUS.md) — Global hardware evidence summary, daily-use lane, Newton GPU physics/RL, Storm dynamic shadows, and known boundaries.
- [`CURRENT_P11_FRONTIER.md`](CURRENT_P11_FRONTIER.md) — Hydra Storm rendering milestone notes and limits.
- [`CURRENT_P22_FRONTIER.md`](CURRENT_P22_FRONTIER.md) — Linux Vulkan external-memory / DMA-BUF / ROS zero-copy transport frontier.

## Setup & Component Guides
- [`INSTALL_AND_TROUBLESHOOTING.md`](INSTALL_AND_TROUBLESHOOTING.md) — Cross-distro (Ubuntu / Fedora / Arch / CachyOS) & RDNA2/3/3.5/4 setup, Storm shadow tuning, and troubleshooting.
- [`HARDWARE_COMPATIBILITY_MATRIX.md`](HARDWARE_COMPATIBILITY_MATRIX.md) — RDNA2 / RDNA3 / RDNA3.5 / RDNA4 GPU compatibility matrix.
- [`ISAACLAB_ON_RADEON.md`](ISAACLAB_ON_RADEON.md) — Official NVIDIA Isaac Lab `v3.0.0` / `v3.1.0` kitless PPO & Vision-RL training on AMD Radeon.
- [`ZLUDA_UPSTREAM_PATCHES.md`](ZLUDA_UPSTREAM_PATCHES.md) — 13 atomic `v7-preview.3` backport patches, 10 staged `vosen/ZLUDA` `master` PRs (2 merged, 8 open), and CUDA 13.4 interop notes.
- [`ECOSYSTEM_INTEGRATION_ROADMAP.md`](ECOSYSTEM_INTEGRATION_ROADMAP.md) — Project & robotics ecosystem roadmap (Isaac Sim 6.2.0, `HdRadeonPathTracer v8.1`, Isaac ROS, Nav2, MoveIt 2, zero-copy `rosidl::BufferBackend`, Isaac Lab `v3.1/3.2+`, Isaac Sim 7.0 watch, and `v1.0.0` criteria).
- [`BOOTSTRAP.md`](BOOTSTRAP.md) — Minimal host prerequisite notes.
- [`CACHYOS_COMPAT.md`](CACHYOS_COMPAT.md) — Arch / CachyOS Mesa RADV and ROCm compatibility notes.
- [`CPU_PRIMDATA_PROVIDER.md`](CPU_PRIMDATA_PROVIDER.md) — Experimental Radeon CPU prim-data provider extension guide.
- [`NATIVE_SENSOR_BACKEND.md`](NATIVE_SENSOR_BACKEND.md) — Native sensor backend architecture.
- [`SENSORY_LAYER_MATRIX.md`](SENSORY_LAYER_MATRIX.md) — Sensor backend capability and fallback matrix.

## Policy & Third-Party Governance
- [`RESEARCH_FIRST_INTEGRATION_POLICY.md`](RESEARCH_FIRST_INTEGRATION_POLICY.md) — Evidence-first integration and gate discipline.
- [`THIRD_PARTY_SOURCE_NOTES.md`](THIRD_PARTY_SOURCE_NOTES.md) — Third-party source attribution and license hygiene.

## Technical Research & Audits (`docs/research/`)
- [`research/ARCHITECTURAL_HARDENING_AND_GHOST_COMPARISON.md`](research/ARCHITECTURAL_HARDENING_AND_GHOST_COMPARISON.md) — Structural ABI v5 handshake, generation-tracked Vulkan→HIP interop, typed env/trace hygiene, and architectural audit.
- [`research/PHYSX_GPU_ZLUDA_485_KERNEL_AUDIT_2026-12-08.md`](research/PHYSX_GPU_ZLUDA_485_KERNEL_AUDIT_2026-12-08.md) — PhysX GPU 61-module / 485-kernel audit (485/485 resolved with `.callprototype` devirtualization), ZLUDA `shfl.sync` 5-bit lane-mask root cause, and live GPU-PhysX breakthrough on RX 7800 XT.
- [`research/RUNBOOK_FISH.md`](research/RUNBOOK_FISH.md) — Historical Fish shell runbook for P6–P22 manual milestone reproduction.
- [`research/CI_PHASE_ROUTING.md`](research/CI_PHASE_ROUTING.md) — Phase-local CI routing policy.
- [`research/P18_ASYNC_GPU_LIDAR_REUSE.md`](research/P18_ASYNC_GPU_LIDAR_REUSE.md) & [`research/P18_PAPER_NOTES.md`](research/P18_PAPER_NOTES.md) — P18 async GPU LiDAR ownership design.
- [`research/P19_GPU_POINTCLOUD_REUSE.md`](research/P19_GPU_POINTCLOUD_REUSE.md) — P19 GPU point-cloud compaction design.
- [`research/P20_ZERO_COPY_INTEROP_REUSE.md`](research/P20_ZERO_COPY_INTEROP_REUSE.md) — P20 external-memory/timeline export design.
- [`research/P21_DEFERRED_RETIREMENT_REUSE.md`](research/P21_DEFERRED_RETIREMENT_REUSE.md) — P21 canonical deferred-retirement authority.
- [`research/P22_CAPABILITY_EVIDENCE_PLAN.md`](research/P22_CAPABILITY_EVIDENCE_PLAN.md), [`research/P22_DMABUF_DRM_LOAN_PHASE1.md`](research/P22_DMABUF_DRM_LOAN_PHASE1.md), [`research/P22_PHASE2_SAME_ALLOCATION_PARITY.md`](research/P22_PHASE2_SAME_ALLOCATION_PARITY.md), [`research/P22_TRANSPORT_TOPOLOGY_CONTRACT_2026-09-01.md`](research/P22_TRANSPORT_TOPOLOGY_CONTRACT_2026-09-01.md) — P22 DMA-BUF/DRM timeline transport specifications and parity proofs.

## Visual Assets (`docs/assets/`)
- RX 7800 XT renders used in the top-level [`README.md`](../README.md) showcasing `HdRadeonPathTracer` v8.1 (WMMA Neural Denoiser & Post-FX, Omniverse `full_warehouse.usd` & `small_warehouse_digital_twin.usd` MDL, TurtleBot3 Lime CAD USD, advanced MDL/MaterialX BSDFs, Multi-UV/`<UDIM>`, kitless Isaac Lab 4-AOV, multi-cam Vision-RL, PhysX mesh RL), multi-physics simulation, and native Hydra Storm dynamic cast shadows / normal maps.
