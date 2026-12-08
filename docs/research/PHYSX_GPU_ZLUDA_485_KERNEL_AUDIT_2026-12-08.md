# PhysX GPU 61-Module / 485-Kernel Audit & Live Breakthrough under Patched ZLUDA v7-preview.3

Date: 2026-12-08

Host GPU: AMD Radeon RX 7800 XT (RADV NAVI32, PCI `0000:03:00.0`)
Target binary: `omni.physx.gpu-110.1.13+110.1.2.lx64.r.cp312.u7f4/bin/libPhysXGpu_64.so` (354 MB)
ZLUDA revision: `vosen/ZLUDA@af8a3b185660460a6ea1f4c7925bdafd30dcefcd` (`v7-preview.3`) + `compat/zluda-v7-preview.3-physx-sm-selection.patch`

## Summary

| Tier | Count | Share | Status / Root cause |
|---|---:|---:|---|
| Modules loaded via `cuModuleLoadDataEx` | **61 / 61** | 100.0% | **PASS** — `sm_86 <= advertised sm_88` selected after SM-selection patch |
| Kernel functions resolved out-of-the-box (`cuModuleGetFunction`) | **473 / 485** | **97.5%** | **PASS** across 59 fully-resolved modules (including `computeArtiCOM` + all 7 `iso_*` kernels after `red.global.add.f32` rewrite in `zluda/src/impl/module.rs`) |
| Missing due to `.func` indirect `call ... prototype_N` (Modules 17 & 22) | **12 / 485** | 2.5% | **Upstream ZLUDA PTX boundary** — only `convexCore*` (5) and `ps_*` particle-system collision (7) use non-inlined `.func` + indirect calls |
| Live Isaac Sim 6.0.1 stock GPU-PhysX (`probe-zluda-isaac-gpu-physx.py`) | **4,767 / 4,767** launches | **100.0%** | **PASS (`EXIT=0`)** across 64 unique PhysX GPU kernels (SAP broadphase, radix sort, narrowphase, TGS island solver, friction patches, body writeback); 0.5 m drop cube settles at `z = 0.250000 m` |

## Root-Cause Discovery: Why `initializeSapBox1DLaunch` Previously Faulted

### 1. The symptom
Before our `shfl.sync` fix, `initializeSapBox1DLaunch` crashed with an HSA GPU page fault (`Page not present or supervisor privilege`).

### 2. The true root cause (ZLUDA `shfl.sync` missing 5-bit lane mask)
Instrumenting `PxgBroadPhaseDesc` buffers between every broadphase launch revealed that:
- `markCreatedPairsLaunch` populated valid endpoints and box handles `[3, 2, 0xb, 0xa]`.
- Immediately after `radixSortMultiBlockLaunchWithCount` + `radixSortMultiCalculateRanksLaunchWithCount` (Module 7, `block=(1024,1,1)`), buckets `1..15` were **all zero** while only bucket `0` (warp 0, `tid.x ∈ [0, 31]`) survived — scrambling the sorted handles with out-of-bounds memory (`0x3f1f6094`), which then caused `initializeSapBox1DLaunch` to index `box1d + (handle & -8)` gigabytes out of bounds.

Inspecting Module 7's `sm_86` PTX (`radixSortMultiBlockLaunchWithCount` lines 645–680) pinpointed the exact PTX ISA violation in ZLUDA:
- PhysX passes `b = %tid.x - offset` directly into `shfl.sync.idx.b32 d|p, a, b, 31, -1`.
- Per the NVIDIA PTX ISA specification, `shfl.sync.{up,down,bfly,idx}` uses **only the low 5 bits** of `b` (`bval = b[4:0] = b & 0x1F`).
- ZLUDA v7-preview.3 passed the unmasked `delta` into `__zluda_ptx_impl_shfl_sync_*`, where warps `1..15` had `delta >= 32`, triggering `idx > subsection_end` (out of bounds) and returning `self` instead of `lane - offset`.

### 3. The fix (`compat/zluda-v7-preview.3-physx-sm-selection.patch`)
1. **`ptx/src/pass/replace_instructions_with_functions.rs`**: Mask `src_lane` with `0x1F` (`And { B32, src_lane, 31 }`) for all four `ShflSync` modes (`up`, `down`, `bfly`, `idx`) and both predicated/unpredicated forms before calling `__zluda_ptx_impl_shfl_sync_*`.
2. **`zluda/src/impl/module.rs`**:
   - Select the highest PTX `sm_version <= advertised compute_capability` (`sm_86 <= 88`).
   - Rewrite `red.global.add.f32 [addr], val;` to semantically identical scoped sink-register `{ .reg .f32 %f_zluda_red_sink; atom.global.add.f32 %f_zluda_red_sink, [addr], val; }`, resolving all 8 remaining kernels in Modules 3 (`computeArtiCOM`) and 44 (`iso_*`).

## Live RX 7800 XT Verification Receipts

1. **Standalone PhysX Module 7 radix sort**:
   - `radixSortMultiBlockLaunchWithCount`: exact histogram `[(0, 1), (128, 1), (352, 1), (480, 1)]`
   - `radixSortMultiCalculateRanksLaunchWithCount`: bit-exact sorted keys `['0x180000', '0x417ae14', '0xbe851eb', '0xfe7ffff']` and ranks `['0xb', '0x3', '0x2', '0xa']` (`STANDALONE_RADIX_SORT=PASS`).
2. **61-module / 485-kernel resolution (`scripts/probe-zluda-physx-modules.py`)**:
   - `loaded = 61 / 61`, `functions_resolved = 473 / 485` (`97.5%`).
   - Remaining 12 unresolved functions belong exclusively to Modules 17 (`convexCore*`) and 22 (`ps_*`).
3. **Live Isaac Sim 6.0.1 stock GPU-PhysX (`scripts/probe-zluda-isaac-gpu-physx.py`)**:
   - `enableGPUDynamics=True`, `broadphaseType="GPU"`, `solverType="TGS"`, 45 steps:
   - `initial_z = 2.0` → `final_z = 0.24999994` (exact 0.25 m resting height of 0.5 m cube on ground plane), `gpu_physx_pass = true`, `EXIT=0`.
   - Synchronous `cuLaunchKernel` + `cuStreamSynchronize` trace verified **4,767 / 4,767** successful GPU kernel launches across **64 unique PhysX GPU kernels** (`0` failures), including `radixSortMultiBlockLaunchWithCount` (720×), `radixSortMultiCalculateRanksLaunchWithCount` (720×), `initializeSapBox1DLaunch` (90×), `performIncrementalSAP` (88×), `solveWholeIslandTGS` (1,440×), `computeAverageSolverBodyVelocityTGS` (1,530×), `propagateAverageSolverBodyVelocityTGS` (1,530×), and `writeBackBodiesTGS` (90×).

## Bounded Remaining Scope

- Modules 17 (`convexCore*`, 5 kernels) and 22 (`ps_*` particle-system collision, 7 kernels) still require upstream ZLUDA PTX `.func` + indirect `call ... prototype_N` support.
- For GPU cloth (`SolverVBD`), MPM fluid (`SolverImplicitMPM`), and high-throughput 256-env parallel RL (`1,003,155 env-steps/s`), Isaac Sim 6.0.1's bundled **Newton 1.2.1** on `cuda:0` remains the verified flagship path alongside stock **GPU-PhysX** for rigid-body USD stages.
