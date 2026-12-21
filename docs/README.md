# Documentation Index

Curated documentation for `isaac-radeon-bridge`. All hardware status claims are anchored to measured AMD Radeon RX 7800 XT receipts.

## Current Status & Frontiers
- [`BENCHMARKS_AND_METHODOLOGY.md`](BENCHMARKS_AND_METHODOLOGY.md) — Three-tier validation taxonomy (Kernel / Subsystem / Application), exact scene/physics/render configurations, VRAM receipts, and `bench-telemetry.py` reproducibility guide.
- [`CURRENT_STATUS.md`](CURRENT_STATUS.md) — Global hardware evidence summary, daily-use lane, Newton GPU physics/RL, Storm dynamic shadows, and known boundaries.
- [`CURRENT_P11_FRONTIER.md`](CURRENT_P11_FRONTIER.md) — Hydra Storm rendering milestone notes and limits.
- [`CURRENT_P22_FRONTIER.md`](CURRENT_P22_FRONTIER.md) — Linux Vulkan external-memory / DMA-BUF / ROS zero-copy transport frontier.

## Setup & Component Guides
- [`INSTALL_AND_TROUBLESHOOTING.md`](INSTALL_AND_TROUBLESHOOTING.md) — Cross-distro (Ubuntu / Fedora / Arch / CachyOS) & RDNA2/3/3.5/4 setup, Storm shadow tuning, and troubleshooting.
- [`HARDWARE_COMPATIBILITY_MATRIX.md`](HARDWARE_COMPATIBILITY_MATRIX.md) — RDNA2 / RDNA3 / RDNA3.5 / RDNA4 GPU compatibility matrix.
- [`ISAACLAB_ON_RADEON.md`](ISAACLAB_ON_RADEON.md) — Official NVIDIA Isaac Lab v3.0.0 PPO training on AMD Radeon.
- [`ZLUDA_UPSTREAM_PATCHES.md`](ZLUDA_UPSTREAM_PATCHES.md) — 11 atomic upstream-ready ZLUDA patches and `vosen/ZLUDA` PR queue.
- [`ECOSYSTEM_INTEGRATION_ROADMAP.md`](ECOSYSTEM_INTEGRATION_ROADMAP.md) — Isaac ROS, Nav2, MoveIt 2, RViz2/Foxglove, zero-copy `rosidl::BufferBackend`, and RL/VLA integration roadmap.
- [`BOOTSTRAP.md`](BOOTSTRAP.md) — Minimal host prerequisite notes.
- [`CACHYOS_COMPAT.md`](CACHYOS_COMPAT.md) — Arch / CachyOS Mesa RADV and ROCm compatibility notes.
- [`CPU_PRIMDATA_PROVIDER.md`](CPU_PRIMDATA_PROVIDER.md) — Experimental Radeon CPU prim-data provider extension guide.
- [`NATIVE_SENSOR_BACKEND.md`](NATIVE_SENSOR_BACKEND.md) — Native sensor backend architecture.
- [`SENSORY_LAYER_MATRIX.md`](SENSORY_LAYER_MATRIX.md) — Sensor backend capability and fallback matrix.

## Policy & Third-Party Governance
- [`RESEARCH_FIRST_INTEGRATION_POLICY.md`](RESEARCH_FIRST_INTEGRATION_POLICY.md) — Evidence-first integration and gate discipline.
- [`THIRD_PARTY_SOURCE_NOTES.md`](THIRD_PARTY_SOURCE_NOTES.md) — Third-party source attribution and license hygiene.

## Technical Research & Audits (`docs/research/`)
- [`research/PHYSX_GPU_ZLUDA_485_KERNEL_AUDIT_2026-12-08.md`](research/PHYSX_GPU_ZLUDA_485_KERNEL_AUDIT_2026-12-08.md) — PhysX GPU 61-module / 485-kernel audit (485/485 resolved with `.callprototype` devirtualization), ZLUDA `shfl.sync` 5-bit lane-mask root cause, and live GPU-PhysX breakthrough on RX 7800 XT.
- [`research/CI_PHASE_ROUTING.md`](research/CI_PHASE_ROUTING.md) — Phase-local CI routing policy.
- [`research/P18_ASYNC_GPU_LIDAR_REUSE.md`](research/P18_ASYNC_GPU_LIDAR_REUSE.md) & [`research/P18_PAPER_NOTES.md`](research/P18_PAPER_NOTES.md) — P18 async GPU LiDAR ownership design.
- [`research/P19_GPU_POINTCLOUD_REUSE.md`](research/P19_GPU_POINTCLOUD_REUSE.md) — P19 GPU point-cloud compaction design.
- [`research/P20_ZERO_COPY_INTEROP_REUSE.md`](research/P20_ZERO_COPY_INTEROP_REUSE.md) — P20 external-memory/timeline export design.
- [`research/P21_DEFERRED_RETIREMENT_REUSE.md`](research/P21_DEFERRED_RETIREMENT_REUSE.md) — P21 canonical deferred-retirement authority.
- [`research/P22_CAPABILITY_EVIDENCE_PLAN.md`](research/P22_CAPABILITY_EVIDENCE_PLAN.md), [`research/P22_DMABUF_DRM_LOAN_PHASE1.md`](research/P22_DMABUF_DRM_LOAN_PHASE1.md), [`research/P22_PHASE2_SAME_ALLOCATION_PARITY.md`](research/P22_PHASE2_SAME_ALLOCATION_PARITY.md), [`research/P22_TRANSPORT_TOPOLOGY_CONTRACT_2026-09-01.md`](research/P22_TRANSPORT_TOPOLOGY_CONTRACT_2026-09-01.md) — P22 DMA-BUF/DRM timeline transport specifications and parity proofs.

## Visual Assets (`docs/assets/`)
- RX 7800 XT 1280×720 renders used in the top-level [`README.md`](../README.md) showcasing `HdRadeonPathTracer` v3 (TurtleBot3 Lime CAD USD, advanced MDL/MaterialX BSDFs, textured HDRI lab, animated 2-SPP), multi-physics simulation (robot + cloth + fluid), and native Hydra Storm dynamic cast shadows / normal maps.
