# PhysX GPU 61-Module / 485-Kernel Audit under Patched ZLUDA v7-preview.3

Date: 2026-12-08

Host GPU: AMD Radeon RX 7800 XT (RADV NAVI32, PCI `0000:03:00.0`)
Target binary: `omni.physx.gpu-110.1.13+110.1.2.lx64.r.cp312.u7f4/bin/libPhysXGpu_64.so` (354 MB)
ZLUDA revision: `vosen/ZLUDA@af8a3b185660460a6ea1f4c7925bdafd30dcefcd` (`v7-preview.3`) + `compat/zluda-v7-preview.3-physx-sm-selection.patch`

## Summary

| Tier | Count | Share | Status / Root cause |
|---|---:|---:|---|
| Modules loaded via `cuModuleLoadDataEx` | **61 / 61** | 100.0% | **PASS** — `sm_86 <= advertised sm_88` selected after SM-selection patch |
| Kernel functions resolved out-of-the-box (`cuModuleGetFunction`) | **465 / 485** | 95.9% | **PASS** across 57 fully-resolved + 2 partially-resolved modules |
| Missing due to `red.global.add.f32` (Modules 3 & 44) | **8 / 485** | 1.6% | **Root cause proven** — rewriting `red.global.add.f32` to sink-register `atom.global.add.f32` resolves **8 / 8** (`473 / 485 = 97.5%`) |
| Missing due to `.func` indirect `call ... prototype_N` (Modules 17 & 22) | **12 / 485** | 2.5% | **Upstream ZLUDA PTX boundary** — the only 2 modules using non-inlined `.func` + indirect calls (292 / 136 call sites) |

## Evidence

### 1. Static fatbin structure (`scripts/inspect-cuda-fatbins.py --max-sm 88`)

All 61 modules in `libPhysXGpu_64.so` embed 8 PTX targets and 8 CUBIN targets (`sm_52, 70, 80, 86, 89, 90, 100, 120`, LZ4/ZLIB compressed). Stock ZLUDA picked the trailing `sm_120` PTX and failed; `compat/zluda-v7-preview.3-physx-sm-selection.patch` bounds selection to `<= 88`, cleanly selecting `sm_86` across all 61 modules.

### 2. Live 485-function resolution (`scripts/probe-zluda-physx-modules.py`)

- `loaded = 61 / 61` (`modules_ok = true`)
- `functions_resolved = 465 / 485`
- All 20 unresolved symbols return `CUDA_ERROR_NOT_FOUND (500)` and belong to only 4 modules:
  - **Module 3 (1/6 missing)**: `computeArtiCOM`
  - **Module 44 (7/34 missing)**: `iso_ComputeNormalsSparse`, `iso_ComputeNormals`, `iso_SmoothNormalsSparse`, `iso_SmoothNormals`, `iso_SmoothVerts`, `iso_ComputeParticleDensitySparse`, `iso_ComputeParticleDensity`
  - **Module 17 (5/5 missing)**: `convexCoreClothmeshNphase_Kernel32`, `convexCoreTetmeshNphase_Kernel32`, `convexCoreTrimeshNphase_Kernel32`, `convexCoreConvexNphase_Kernel`, `convexCorePlaneNphase_Kernel`
  - **Module 22 (7/7 missing)**: `ps_reorderPrimitiveContactsLaunch`, `ps_convexDiffuseCollisionLaunch`, `ps_convexCollisionLaunch`, `ps_primitivesDiffuseCollisionLaunch`, `ps_primitivesCollisionLaunch`, `ps_primitivesBoundSecondPassLaunch`, `ps_primitivesBoundFirstPassLaunch`

### 3. Proof of `red.global.add.f32` root cause (`scripts/probe-zluda-physx-red-f32-equiv.py`)

Opcode diff against the 57 fully-resolved modules isolated `red.global.add.f32` as the exact instruction present in all 8 missing kernels of Modules 3 and 44 and absent from all 32 resolved kernels in those same two modules. Replacing `red.global.add.f32 [addr], val;` with a scoped sink-register `atom.global.add.f32 %f_red_sink, [addr], val;` (20 sites in Module 3, 58 sites in Module 44) yields:

- Module 3: `computeArtiCOM -> 0`
- Module 44: all 7 `iso_*` kernels `-> 0`

### 4. Boundary for Modules 17 & 22 (12 functions)

Modules 17 (`convexCore*`, 28 `.func` helpers, 292 indirect calls) and 22 (`ps_*` particle-system collision, 15 `.func` helpers, 136 indirect calls) are the only modules in `libPhysXGpu_64.so` relying on PTX `.func` + indirect `call ... prototype_N`. Core rigid-body / articulation / broadphase / solver kernels (outside `computeArtiCOM` and `convexCore*` / particle-system `ps_*` / isosurface `iso_*`) already resolve 100% under the current SM-selection-patched ZLUDA.

### 5. Live Isaac Sim 6.0.1 GPU-PhysX runtime trace (`scripts/probe-zluda-isaac-gpu-physx.py`)

With Isaac Sim `6.0.1-rc.7+release.42383.32955d8d.gl` restored at `/data/isaacsim` and launched through `scripts/run-isaac-radeon.sh --no-window`:

- `CudaKernelWrangler` loads all 61 modules and logs the exact 20 expected missing functions above.
- Instrumenting every `cuLaunchKernel` with synchronous `cuStreamSynchronize` during the first `iface.update_simulation()` step proves that the first **18 GPU broadphase kernel launches** execute and synchronize cleanly (`launch=0, sync=0`):
  - `radixSortMultiBlockLaunchWithCount` × 8 (`grid=(32,3,1)`, `block=(1024,1,1)`)
  - `radixSortMultiCalculateRanksLaunchWithCount` × 8 (`grid=(32,3,1)`, `block=(1024,1,1)`)
  - `computeEndPtsHistogram` (`grid=(32,3,1)`, `block=(256,1,1)`)
  - `outputEndPtsHistogram` (`grid=(32,3,1)`, `block=(256,1,1)`)
- The **exact first runtime fault** occurs on kernel #19, **`initializeSapBox1DLaunch`** (`grid=(1,1,1)`, `block=(256,1,1)`), raising `Memory access fault by GPU node-1 ... Reason: Page not present or supervisor privilege` (same fault with `HSA_ENABLE_SDMA=0`).

## Claims still bounded

Live GPU-PhysX simulation on ZLUDA remains blocked at `initializeSapBox1DLaunch` (HSA GPU page fault) and the 20 unresolved kernels above. For verified GPU rigid-body, contact, articulation, cloth, fluid, and parallel RL simulation on RX 7800 XT today, use Isaac Sim 6.0.1's bundled **Newton 1.2.1** on `cuda:0` (`scripts/probe-zluda-newton-full-physics.py` and `scripts/probe-zluda-newton-rl-train.py`), and CPU PhysX for legacy PhysX-only USD stages.
