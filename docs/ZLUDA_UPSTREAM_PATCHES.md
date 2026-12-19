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

## Upstream `vosen/ZLUDA` `master` PR Queue

- **PR #1 (merged in `v7-preview.23` / `f483e62`):** [`vosen/ZLUDA#707`](https://github.com/vosen/ZLUDA/pull/707) — `cuMemcpy`, `cuMemHostRegister`, `cuMemHostUnregister` with `#[test_cuda]` tests.
- **PR #5 (merged in `v7-preview.24` / `ddfd719`):** [`vosen/ZLUDA#713`](https://github.com/vosen/ZLUDA/pull/713) — PTX `red` atomic reduction instruction in `ptx_parser` + LLVM `atomicrmw` (`test_ptx!`).
- **PR #2 (submitted):** [`vosen/ZLUDA#711`](https://github.com/vosen/ZLUDA/pull/711) — CUDA Graph inspection, instantiation, and upload driver APIs (`cuGraph*`) with explicit `hipGraphNodeType` → `CUgraphNodeType` mapping and `#[test_cuda]` test.
- **PR #4 (submitted):** [`vosen/ZLUDA#712`](https://github.com/vosen/ZLUDA/pull/712) — Select highest compatible SM version from fatbin PTX via `FatbinFileHeader::sm_version` (resolves `// TODO: actually sort by SM`).
- **PR #6 (submitted):** [`vosen/ZLUDA#716`](https://github.com/vosen/ZLUDA/pull/716) — `cuStreamGetFlags/Priority/Device/Id/Ctx` and `cuStreamQuery_ptsz` with creation-time context tracking and `#[test_cuda]` test.
- **Rebased queue (`v7-preview.24` / `ddfd719`):** Staged and RX 7800 XT GPU-tested under [`compat/zluda-upstream-master-prs/`](../compat/zluda-upstream-master-prs/) (`0003` stream-ordered memory pools is queued after `#711` merges to avoid `zluda_common/src/lib.rs` overlap).
