# Upstream-Ready ZLUDA Patch Series

This directory decomposes [`../zluda-v7-preview.3-physx-sm-selection.patch`](../zluda-v7-preview.3-physx-sm-selection.patch) into **5 atomic, upstream-PR-ready `git format-patch` commits** targeting ZLUDA upstream base commit `af8a3b185660460a6ea1f4c7925bdafd30dcefcd` (`v7-preview.3`).

Applying patches `0001`–`0005` in order produces a **byte-for-byte identical** source tree to `compat/zluda-v7-preview.3-physx-sm-selection.patch`. Patches `0001`–`0004` also apply independently against clean upstream `af8a3b185660460a6ea1f4c7925bdafd30dcefcd` so each can be submitted as a standalone PR to [vosen/ZLUDA](https://github.com/vosen/ZLUDA).

| Patch | Files Touched | Standalone PR Scope | Verified Live Impact (RX 7800 XT) |
|---|---|---|---|
| [`0001-ptx-mask-shfl.sync-lane-index-to-low-5-bits-and-supp.patch`](0001-ptx-mask-shfl.sync-lane-index-to-low-5-bits-and-supp.patch) | `ptx/src/pass/replace_instructions_with_functions.rs` | Mask `shfl.sync` lane index to `b[4:0]` (`& 0x1f`) per PTX ISA spec and support unpredicated `shfl.sync`. | Fixes multi-warp PhysX radix sort kernels passing `tid.x - offset >= 32`. |
| [`0002-zluda-wire-cuMemcpy-hipMemcpyDefault-and-cuMemHostRe.patch`](0002-zluda-wire-cuMemcpy-hipMemcpyDefault-and-cuMemHostRe.patch) | `zluda/src/impl/memory.rs`, `zluda/src/lib.rs` | Wire `cuMemcpy` (`hipMemcpyDefault`) and `cuMemHostRegister{,_v2}` / `cuMemHostUnregister`. | Reduces `Buffer.h:614` `CUDA error 801` from `24,072` to `0`. |
| [`0003-zluda-wire-14-CUDA-Graph-driver-APIs-to-HIP-graph-pr.patch`](0003-zluda-wire-14-CUDA-Graph-driver-APIs-to-HIP-graph-pr.patch) | `zluda/src/impl/graph.rs`, `zluda/src/lib.rs`, `zluda_common/src/lib.rs` | Wire 14 `cuGraph*` APIs (`Instantiate*`, `GetRootNodes`, `GetEdges*`, `NodeGet*`, `Upload*`, `Launch_ptsz`) to HIP graph APIs. | Enables hardware CUDA Graph capture & replay: Newton 256-env RL **1.78M env-steps/s** (`1.46×` speedup). |
| [`0004-zluda-filter-fatbin-PTX-by-compute-capability-and-lo.patch`](0004-zluda-filter-fatbin-PTX-by-compute-capability-and-lo.patch) | `zluda/src/impl/module.rs` | Filter fatbin PTX entries with `sm_version > compute_capability` and rewrite `red.global.add.f32` to `atom.global.add.f32`. | Selects compatible PhysX fatbin PTX and compiles `red.global.add.f32` reductions. |
| [`0005-zluda-devirtualize-PTX-.callprototype-indirect-funct.patch`](0005-zluda-devirtualize-PTX-.callprototype-indirect-funct.patch) | `zluda/src/impl/module.rs` | Lower PTX `.callprototype` indirect function-pointer calls into signature-matched direct `call` dispatch chains. | Solves final 12/485 PhysX GPU kernels (`convexCore*` & `ps_*` PBD fluid; 485/485 = 100%). |

## Applying & Verifying

```bash
# Offline structural check + full git apply equivalence check (if _deps/zluda-src-* is present)
./scripts/verify-zluda-upstream-patch-series.sh

# Apply directly to a clean upstream ZLUDA checkout at af8a3b185660460a6ea1f4c7925bdafd30dcefcd:
git am /path/to/isaac-radeon-bridge/compat/zluda-upstream-patches/*.patch
```
