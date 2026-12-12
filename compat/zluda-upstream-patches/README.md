# Upstream-Ready ZLUDA Patch Series

This directory decomposes [`../zluda-v7-preview.3-physx-sm-selection.patch`](../zluda-v7-preview.3-physx-sm-selection.patch) into **9 atomic `git format-patch` commits** targeting ZLUDA `v7-preview.3` (`af8a3b185660460a6ea1f4c7925bdafd30dcefcd`).

> **For upstream PR submission against latest `vosen/ZLUDA` `master` (`ddfd719` / `v7-preview.24`)**: see [`../zluda-upstream-master-prs/`](../zluda-upstream-master-prs/), which tracks merged PRs [vosen/ZLUDA#707](https://github.com/vosen/ZLUDA/pull/707) and [vosen/ZLUDA#713](https://github.com/vosen/ZLUDA/pull/713) plus open PRs [vosen/ZLUDA#711](https://github.com/vosen/ZLUDA/pull/711), [vosen/ZLUDA#712](https://github.com/vosen/ZLUDA/pull/712), and [vosen/ZLUDA#716](https://github.com/vosen/ZLUDA/pull/716), drops the already-upstreamed `shfl.sync` fix, adds `#[test_cuda]` / `test_ptx!` tests, and replaces the `red.global.add.f32` string rewrite with a proper `ptx_parser` + LLVM `atomicrmw` implementation.

Applying patches `0001`–`0009` in order produces a **byte-for-byte identical** source tree to `compat/zluda-v7-preview.3-physx-sm-selection.patch`.

| Patch | Files Touched | Upstream PR Scope | Verified Live Impact (RX 7800 XT) |
|---|---|---|---|
| [`0001-ptx-mask-shfl.sync-lane-index-to-low-5-bits-and-supp.patch`](0001-ptx-mask-shfl.sync-lane-index-to-low-5-bits-and-supp.patch) | `ptx/src/pass/replace_instructions_with_functions.rs` | Mask `shfl.sync` lane index to `b[4:0]` (`& 0x1f`) per PTX ISA spec and support unpredicated `shfl.sync`. | Fixes multi-warp PhysX radix sort kernels passing `tid.x - offset >= 32`. |
| [`0002-zluda-wire-cuMemcpy-hipMemcpyDefault-and-cuMemHostRe.patch`](0002-zluda-wire-cuMemcpy-hipMemcpyDefault-and-cuMemHostRe.patch) | `zluda/src/impl/memory.rs`, `zluda/src/lib.rs` | Wire `cuMemcpy` (`hipMemcpyDefault`) and `cuMemHostRegister{,_v2}` / `cuMemHostUnregister`. | Reduces `Buffer.h:614` `CUDA error 801` from `24,072` to `0`. |
| [`0003-zluda-wire-15-CUDA-Graph-driver-APIs-to-HIP-graph-pr.patch`](0003-zluda-wire-15-CUDA-Graph-driver-APIs-to-HIP-graph-pr.patch) | `zluda/src/impl/graph.rs`, `zluda/src/lib.rs`, `zluda_common/src/lib.rs` | Wire 15 `cuGraph*` APIs (`Instantiate*`, `GetRootNodes`, `GetEdges*`, `NodeGet*`, `NodeGetType`, `Upload*`, `Launch_ptsz`) to HIP graph APIs. | Enables hardware CUDA Graph capture & replay: Newton 256-env RL **1.78M env-steps/s** (`1.46×` speedup). |
| [`0004-zluda-wire-CUDA-stream-ordered-memory-pool-APIs-to-H.patch`](0004-zluda-wire-CUDA-stream-ordered-memory-pool-APIs-to-H.patch) | `zluda/src/impl/device.rs`, `zluda/src/impl/memory.rs`, `zluda/src/lib.rs`, `zluda_common/src/lib.rs` | Wire `CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED`, `cuDevice{GetDefault,Get,Set}MemPool`, `cuMemAlloc{,FromPool}Async{,_ptsz}`, `cuMemFreeAsync{,_ptsz}`, and `cuMemPool{GetAttribute,SetAttribute,TrimTo}` to HIP mempools. | Enables Warp `mempool enabled`, in-graph transient allocations, and Isaac Lab 4,096-env PPO at **228,370 steps/s**. |
| [`0005-zluda-filter-fatbin-PTX-by-compute-capability-and-lo.patch`](0005-zluda-filter-fatbin-PTX-by-compute-capability-and-lo.patch) | `zluda/src/impl/module.rs` | Filter fatbin PTX entries with `sm_version > compute_capability` and rewrite `red.global.add.f32` to `atom.global.add.f32`. | Selects compatible PhysX fatbin PTX and compiles `red.global.add.f32` reductions. |
| [`0006-zluda-devirtualize-PTX-.callprototype-indirect-funct.patch`](0006-zluda-devirtualize-PTX-.callprototype-indirect-funct.patch) | `zluda/src/impl/module.rs` | Lower PTX `.callprototype` indirect function-pointer calls into signature-matched direct `call` dispatch chains. | Solves final 12/485 PhysX GPU kernels (`convexCore*` & `ps_*` PBD fluid; 485/485 = 100%). |
| [`0007-zluda-wire-Vulkan-external-memory-semaphore-mipmapped.patch`](0007-zluda-wire-Vulkan-external-memory-semaphore-mipmapped.patch) | `zluda/src/impl/{device,driver,memory}.rs`, `zluda/src/lib.rs`, `zluda_common/src/lib.rs` | Wire `cuImportExternalMemory`, `cuExternalMemoryGetMapped{Buffer,MipmappedArray}`, `cuDestroyExternalMemory`, `cuMipmappedArray{Create,GetLevel,Destroy}`, `cu{Import,Signal,Wait,Destroy}ExternalSemaphore*` (HIP + Linux DRM syncobj binary/timeline fallback), `cuLaunchHostFunc*`, `cuMemcpy{2D,3D}Async_v2*`, and `HANDLE_TYPE_POSIX_FILE_DESCRIPTOR` / `TIMELINE_SEMAPHORE_INTEROP` attributes. | Verified live zero-copy Vulkan ↔ ZLUDA buffer/image sharing and binary/timeline semaphore sync on RX 7800 XT. |
| [`0008-zluda-wire-cuStreamQuery-for-PhysX-async-polling.patch`](0008-zluda-wire-cuStreamQuery-for-PhysX-async-polling.patch) | `zluda/src/impl/stream.rs`, `zluda/src/lib.rs` | Wire `cuStreamQuery` and `cuStreamQuery_ptsz` to `hipStreamQuery`. | Completes 49/50 (100% single-GPU) `libPhysXGpu_64.so` CUDA driver symbols and enables async stream polling for `omni.physx.tensors`. |
| [`0009-zluda-implement-cuStreamGetId-Ctx-Device-Flags.patch`](0009-zluda-implement-cuStreamGetId-Ctx-Device-Flags.patch) | `zluda/src/impl/stream.rs`, `zluda/src/lib.rs` | Implement `cuStreamGetId{,_ptsz}`, `cuStreamGetCtx{,_ptsz}`, `cuStreamGetDevice{,_ptsz}`, and `cuStreamGetFlags{,_ptsz}`. | Eliminates Warp 1.17 `get_stream_id` (801) and `radix_sort_pairs_device` (101) warnings in Isaac Lab `Isaac-Lift-Franka` on RX 7800 XT. |

## Applying & Verifying

```bash
# Offline structural check + full git apply equivalence check (if _deps/zluda-src-* is present)
./scripts/verify-zluda-upstream-patch-series.sh

# Apply directly to a clean upstream ZLUDA checkout at af8a3b185660460a6ea1f4c7925bdafd30dcefcd:
git am /path/to/isaac-radeon-bridge/compat/zluda-upstream-patches/*.patch
```
