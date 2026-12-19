# Upstream-Ready ZLUDA Patch Series

Rather than maintaining an opaque binary fork, every ZLUDA change required to run NVIDIA Isaac Sim 6.0.1 (**485/485 PhysX 5 GPU kernels**, **50/50 `libPhysXGpu_64.so` driver symbols**, full PhysX 5 GPU mesh-to-mesh collisions including `convexDecomposition` & SDF, `omni.physx.tensors`, Newton CUDA Graphs, Isaac Lab v3.0.0, and Vulkan ↔ CUDA/HIP zero-copy external interop) is maintained as **11 atomic `git format-patch` commits** under [`compat/zluda-upstream-patches/`](../compat/zluda-upstream-patches/).

Applying `0001`–`0011` sequentially onto `vosen/ZLUDA` `v7-preview.3` (`af8a3b185660460a6ea1f4c7925bdafd30dcefcd`) produces a source tree byte-for-byte identical to [`compat/zluda-v7-preview.3-physx-sm-selection.patch`](../compat/zluda-v7-preview.3-physx-sm-selection.patch).

## Patch Series (`v7-preview.3` Base)

| # | Patch | Scope / Unlocks |
|---|---|---|
| **01** | [`0001-ptx-mask-shfl.sync-lane-index-to-low-5-bits-and-supp.patch`](../compat/zluda-upstream-patches/0001-ptx-mask-shfl.sync-lane-index-to-low-5-bits-and-supp.patch) | Mask `shfl.sync` lane index to `b[4:0]` (`& 0x1f`) and support unpredicated `shfl.sync` (PhysX multi-warp radix sort) |
| **02** | [`0002-zluda-wire-cuMemcpy-hipMemcpyDefault-and-cuMemHostRe.patch`](../compat/zluda-upstream-patches/0002-zluda-wire-cuMemcpy-hipMemcpyDefault-and-cuMemHostRe.patch) | Wire `cuMemcpy` (`hipMemcpyDefault`) and `cuMemHostRegister{,_v2}` / `cuMemHostUnregister` |
| **03** | [`0003-zluda-wire-15-CUDA-Graph-driver-APIs-to-HIP-graph-pr.patch`](../compat/zluda-upstream-patches/0003-zluda-wire-15-CUDA-Graph-driver-APIs-to-HIP-graph-pr.patch) | Wire 15 `cuGraph*` driver APIs to ROCm `hipGraph*` (Newton CUDA Graph RL) |
| **04** | [`0004-zluda-wire-CUDA-stream-ordered-memory-pool-APIs-to-H.patch`](../compat/zluda-upstream-patches/0004-zluda-wire-CUDA-stream-ordered-memory-pool-APIs-to-H.patch) | Wire stream-ordered CUDA memory pools (`cuMemAllocAsync` / `cuMemFreeAsync` → HIP mempools, Isaac Lab) |
| **05** | [`0005-zluda-filter-fatbin-PTX-by-compute-capability-and-lo.patch`](../compat/zluda-upstream-patches/0005-zluda-filter-fatbin-PTX-by-compute-capability-and-lo.patch) | Filter fatbin PTX entries by compute capability and lower `red.global.add.f32` → `atom.global.add.f32` |
| **06** | [`0006-zluda-devirtualize-PTX-.callprototype-indirect-funct.patch`](../compat/zluda-upstream-patches/0006-zluda-devirtualize-PTX-.callprototype-indirect-funct.patch) | Devirtualize PTX `.callprototype` indirect function calls (`convexCore*` & `PxPBDParticleSystem` — completes 485/485 PhysX kernels) |
| **07** | [`0007-zluda-wire-Vulkan-external-memory-semaphore-mipmapped.patch`](../compat/zluda-upstream-patches/0007-zluda-wire-Vulkan-external-memory-semaphore-mipmapped.patch) | Vulkan ↔ CUDA/HIP zero-copy `cuImportExternalMemory`, `MappedBuffer` / `MappedMipmappedArray`, `cuMipmappedArray*`, `cu{Import,Signal,Wait,Destroy}ExternalSemaphore*` (HIP + Linux DRM syncobj binary/timeline fallback), `cuLaunchHostFunc*`, and `cuMemcpy{2D,3D}Async_v2*` |
| **08** | [`0008-zluda-wire-cuStreamQuery-for-PhysX-async-polling.patch`](../compat/zluda-upstream-patches/0008-zluda-wire-cuStreamQuery-for-PhysX-async-polling.patch) | Wire `cuStreamQuery` / `cuStreamQuery_ptsz` → `hipStreamQuery` (50/50 `libPhysXGpu_64.so` symbols + `omni.physx.tensors`) |
| **09** | [`0009-zluda-implement-cuStreamGetId-Ctx-Device-Flags.patch`](../compat/zluda-upstream-patches/0009-zluda-implement-cuStreamGetId-Ctx-Device-Flags.patch) | Implement `cuStreamGetId{,_ptsz}`, `cuStreamGetCtx{,_ptsz}`, `cuStreamGetDevice{,_ptsz}`, and `cuStreamGetFlags{,_ptsz}` (eliminates Warp 1.17 `get_stream_id` / `radix_sort_pairs_device` errors) |
| **10** | [`0010-ptx-zero-initialize-scalar-vector-local-allocas.patch`](../compat/zluda-upstream-patches/0010-ptx-zero-initialize-scalar-vector-local-allocas.patch) | Zero-initialize scalar/vector `StateSpace::Local` (converted `.reg`) allocas + bump cache key `"builtin-regzero"` (fixes LLVM 21 `noundef`/`poison` UB across `shfl.sync` and audited warp intrinsics deleting PhysX warp-cooperative guards; unlocks 6/6 GPU PhysX mesh-to-mesh collisions: `convexDecomposition` vs `triangleMesh`, SDF vs SDF, 36-body concave bowl) |
| **11** | [`0011-zluda-wire-graph-mem-alloc-free-nodes-and-capture-de.patch`](../compat/zluda-upstream-patches/0011-zluda-wire-graph-mem-alloc-free-nodes-and-capture-de.patch) | Wire `cuGraphMemAllocNodeGetParams`, `cuGraphMemFreeNodeGetParams`, and `cuStreamUpdateCaptureDependencies{,_ptsz}` to ROCm HIP (Isaac Lab / Warp async graph capture) |

## Applying & Verifying

```bash
# Verify patch numbering, headers, and byte-exact equivalence with the monolithic patch:
./scripts/verify-zluda-upstream-patch-series.sh

# Apply cleanly on a fresh vosen/ZLUDA checkout (af8a3b185660460a6ea1f4c7925bdafd30dcefcd):
git am /path/to/isaac-radeon-bridge/compat/zluda-upstream-patches/000*.patch
```

See [`compat/zluda-upstream-patches/README.md`](../compat/zluda-upstream-patches/README.md) for per-patch file lists.

## Upstream `vosen/ZLUDA` `master` Triage & PR Roadmap (Checked against `e9959ef`, 2026-12-19)

Every change in the 11-patch `v7-preview.3` backport series is triaged below against live `vosen/ZLUDA` `master` (`e9959ef`) into five buckets: **Merged**, **Open PRs**, **Next PR Queue**, **Coordinate / Issue First**, and **Bridge-Local Only**.

### 1. Already Merged Upstream (`master`)

| Local Backport | Upstream PR / Commit | Notes |
|---|---|---|
| **01** (`shfl.sync` 5-bit lane mask) | `vosen/ZLUDA#668` (`b0737a7`) | Fixed upstream in `ptx/lib/zluda_ptx_impl.cpp:314`; dropped from `master` queue |
| **02** (`cuMemcpy`, `cuMemHostRegister*`, `cuMemHostUnregister`) | **Merged: [`vosen/ZLUDA#707`](https://github.com/vosen/ZLUDA/pull/707)** (`f483e62` / `v7-preview.23`) | Includes `add_allocation` tracking and `#[test_cuda]` tests |
| **05** part 2 (`red.global.add.f32`) | **Merged: [`vosen/ZLUDA#713`](https://github.com/vosen/ZLUDA/pull/713)** (`ddfd719` / `v7-preview.24`) | Re-implemented properly in `ptx_parser` + AST + LLVM `atomicrmw` (`test_ptx!`) |
| **08** base (`cuStreamQuery`) | Already in `master` | `_ptsz` variant folded into open PR `#716` |

### 2. Open Upstream PRs (All `MERGEABLE` on `e9959ef`, 0 Conflicts)

| Master Patch | Local Backport | Open PR | Scope |
|---|---|---|---|
| `0002` | **03** | [`vosen/ZLUDA#711`](https://github.com/vosen/ZLUDA/pull/711) | 15 CUDA Graph inspection, instantiation, and upload APIs with explicit `hipGraphNodeType` → `CUgraphNodeType` mapping + `#[test_cuda]` |
| `0004` | **05** part 1 | [`vosen/ZLUDA#712`](https://github.com/vosen/ZLUDA/pull/712) | Select highest compatible SM version from fatbin PTX via `FatbinFileHeader::sm_version` (resolves `// TODO: actually sort by SM`) |
| `0006` | **08** (`_ptsz`) + **09** | [`vosen/ZLUDA#716`](https://github.com/vosen/ZLUDA/pull/716) | `cuStreamGetFlags/Priority/Device/Id/Ctx` and `cuStreamQuery_ptsz` with creation-time context tracking + `#[test_cuda]` |

### 3. Next Upstream PR Queue (Cleanly Split & Dependency-Ordered)

Rather than submitting local patch `0007` as a single 930-line multi-subsystem PR, split it into small, cross-platform, reviewable PRs and sequence graph/mempool PRs around `#711`:

| Order | Proposed PR | Source Patch | Dependencies | Scope & Upstream Cleanup Required |
|---|---|---|---|---|
| **Next #1** | `zluda: implement cuLaunchHostFunc and cuMemcpy{2D,3D}Async_v2` | **07** Split A (**staged & RX 7800 XT tested:** `compat/zluda-upstream-master-prs/0007-*`) | **None** (0 conflicts on `e9959ef`) | Cross-platform `HostFnTrampoline` + `hipLaunchHostFunc{,_spt}` + `hipMemcpyParam2DAsync` + `hipDrvMemcpy3DAsync` + `#[test_cuda]` (`launch_host_func_ordered_and_ptsz_zluda` `ok`, `memcpy_2d_and_3d_async_roundtrip_zluda` `ok`) |
| **Next #2** | `zluda: implement cuMipmappedArray and HIP external memory interop` | **07** Split B (**staged & RX 7800 XT tested:** `compat/zluda-upstream-master-prs/0008-*`) | **None** (0 conflicts on `e9959ef`) | `cuMipmappedArray{Create,GetLevel,Destroy}`, `cuImportExternalMemory`, `cuExternalMemoryGetMapped{Buffer,MipmappedArray}`, `cuDestroyExternalMemory`, `HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED` via direct `hip_runtime_sys` + `#[test_cuda]` (`mipmapped_array_create_get_level_copy_and_destroy_zluda` `ok`, `external_memory_attribute_and_validation_zluda` `ok`) |
| **Next #3** | `zluda: implement stream-ordered memory pool APIs` | **04** (staged: `compat/zluda-upstream-master-prs/0003-*`) | Queue after **`#711`** (shared `zluda_common/src/lib.rs`) | Already rebased & RX 7800 XT GPU-tested (`3/3 ok` `#[test_cuda]`): `cuDevice*MemPool`, `cuMemAlloc*Async`, `cuMemFreeAsync`, `cuMemPool*`, `MEMORY_POOLS_SUPPORTED` |
| **Next #4** | `zluda: implement graph mem alloc/free nodes and stream capture dependencies` | **11** | Queue after **`#711`** (`zluda/src/impl/graph.rs`) | `cuGraph{AddMemAllocNode,MemAllocNodeGetParams,AddMemFreeNode,MemFreeNodeGetParams}` + `cuStreamUpdateCaptureDependencies{,_ptsz,_v2,_v2_ptsz}` (uses ROCm 7.2 HIP headers already on `master`) |
| **Next #5** | `zluda: implement HIP external semaphore interop` | **07** (Split C) | Optional after Next #2 | Pure HIP `cu{Import,Signal,Wait,Destroy}ExternalSemaphore*` (Windows + Linux); keep Linux DRM `syncobj` fallback out of the initial PR unless maintainers request it |

### 4. Coordinate / File Upstream Issue First (Do Not Blindly Duplicate)

- **Local `10` (Uninitialized PTX `.reg` → LLVM 21 `noundef`/`poison` UB across 88/96 `__zluda_ptx_impl_*` helpers):**
  - Upstream `master` (`e9959ef`) still emits bare `LLVMZludaBuildAlloca` without initialization in `ptx/src/pass/llvm/emit.rs:604`.
  - A ZLUDA contributor has already acknowledged the root cause and indicated they plan to write an upstream fix (e.g., removing `noundef` / freezing values at `zluda_ptx_impl` boundaries or handling uninitialized registers in the compiler).
  - **Action:** Coordinate first (or file a minimal `test_ptx!` reproducer Issue noting that **88/96** helpers in `zluda_ptx_impl.bc`—including `shfl.sync`, `vote.sync`, `match.any.sync`, `redux.sync`, `bar.red`, `prmt`, `bfe`/`bfi`, `dp2a`, and `mma.sync`—carry `noundef`), and offer our entry-block `compute_entry_definitely_initialized` patch only if desired.
- **Warp / MuJoCo-Warp Full CUDA Graph Replay & Conditional Graphs (Issue only, no patch yet):**
  - File a focused upstream Issue covering (a) full MuJoCo-Warp graph replay fault with in-graph transient mempool allocations (`graph_conditional=False`) and (b) CUDA 12.4 conditional graph nodes (`cuGraphConditionalHandleCreate` / `WHILE`, pending ROCm/HIP support).

### 5. Keep Bridge-Local Only (Do Not Upstream As-Is)

- **Local `06` (`.callprototype` PTX text-level devirtualization in `zluda/src/impl/module.rs`):** Pragmatic PhysX 5 compatibility bridge; proper upstream support belongs in `ptx_parser` + `ptx` LLVM lowering (track as a compiler feature-request Issue rather than a text-rewrite PR).
- **Local `07` bridge-only fallbacks:** Linux DRM `syncobj` timeline semaphore emulation via `hipLaunchHostFunc` and dynamic `dlsym` lookup for PyTorch ROCm 7.1 ABI compatibility stay in `compat/zluda-upstream-patches/0007-*`.

See [`compat/zluda-upstream-master-prs/`](../compat/zluda-upstream-master-prs/) for the staged `master` PR patches and RX 7800 XT `#[test_cuda]` / `test_ptx!` receipts.
