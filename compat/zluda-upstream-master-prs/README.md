# Upstream ZLUDA `master` PR Patch Series (Verified against `ad4e0ac` / `v7-preview.28`)

This directory contains **11 staged, upstream-ready patches** targeting `vosen/ZLUDA` `master` (`0001`–`0010` confirmed `MERGEABLE` / `git apply --whitespace=error --check` clean with 0 conflicts against `ad4e0ac` / `v7-preview.28`; `0011` freshly authored directly against `ad4e0ac` on 2026-12-28), formatted with `rustfmt --edition 2021`, checked with `git apply --check --whitespace=error`, and **verified live on AMD Radeon RX 7800 XT (`gfx1101`)** with native ZLUDA unit tests (`#[test_cuda]` / `test_ptx!`).

Unlike the `v7-preview.3` backport series in [`../zluda-upstream-patches/`](../zluda-upstream-patches/), this series:
- Drops `shfl.sync` 5-bit masking (already fixed upstream in `vosen/ZLUDA#668`, `ptx/lib/zluda_ptx_impl.cpp:314`).
- Replaces the `red.global.add.f32` string rewrite with a **proper `ptx_parser` + `ptx` AST + LLVM `atomicrmw` compiler implementation** (`0005`, merged in `#713`).
- Properly tracks host-registered, stream-ordered, and mapped external-memory allocations via `add_allocation` / `remove_allocation` so `cuPointerGetAttribute(CU_POINTER_ATTRIBUTE_CONTEXT)` works consistently with `cuMemAlloc_v2` / `cuMemHostAlloc`.
- Explicitly maps `hipGraphNodeType` → `CUgraphNodeType` (`0002`, handling HIP's `MemcpyFromSymbol`/`MemcpyToSymbol` offset before `BatchMemOp`), sorts fatbin PTX entries by `FatbinFileHeader::sm_version` before parsing (`0004`), records creation-time `CUcontext` + program-unique IDs for stream queries (`0006`), bridges `CUhostFn` (`extern "system"`) → `hipHostFn_t` (`extern "C"`) via a cross-platform trampoline and maps NULL `_ptsz` 2D/3D async streams to `hipStreamPerThread` (`0007`), binds `cuMipmappedArray*` + HIP external memory directly to `hip_runtime_sys` (`0008`), wires pure HIP `cu{Import,Signal,Wait,Destroy}ExternalSemaphore*` with `_ptsz` stream normalization (`0009`), and emits explicit HIP Graph `EventRecord` / `EventWait` nodes for `CU_EVENT_RECORD_EXTERNAL` / `CU_EVENT_WAIT_EXTERNAL` during capture (`0011`, compatible with ROCm 6.4.0+ and avoiding ROCm CLR's cross-stream fork/join UAF).
- Excludes `.callprototype` PTX text devirtualization (local `0006`), Linux DRM `syncobj` timeline fallback (local `0007`), and PyTorch ROCm 7.1 `dlsym` shims (kept bridge-local).

## Staged Patch Matrix (`0001`–`0011`)

| # | Patch | Upstream Status (`ad4e0ac` / `v7-preview.28`) | Live RX 7800 XT Test Receipt |
|---|---|---|---|
| **01** | [`0001-zluda-implement-cuMemcpy-cuMemHostRegister-and-cuMem.patch`](0001-zluda-implement-cuMemcpy-cuMemHostRegister-and-cuMem.patch) | **Merged: [vosen/ZLUDA#707](https://github.com/vosen/ZLUDA/pull/707)** (`f483e62` / `v7-preview.23`) | `cargo test -p zluda --lib impl::memory::tests` (`*_zluda`): `2/2 ok` |
| **02** | [`0002-zluda-implement-cuda-graph-driver-apis.patch`](0002-zluda-implement-cuda-graph-driver-apis.patch) | **Open (`MERGEABLE`): [vosen/ZLUDA#711](https://github.com/vosen/ZLUDA/pull/711)** | `impl::graph::tests::graph_capture_inspect_upload_and_launch_zluda`: `ok` (`0.02 s`) |
| **03** | [`0003-zluda-implement-stream-ordered-mempool-apis.patch`](0003-zluda-implement-stream-ordered-mempool-apis.patch) | **Open (`MERGEABLE`): [vosen/ZLUDA#723](https://github.com/vosen/ZLUDA/pull/723)** | `impl::memory::tests` (`*_zluda`): `3/3 ok` (`0.11 s`) |
| **04** | [`0004-zluda-select-highest-compatible-fatbin-sm-version.patch`](0004-zluda-select-highest-compatible-fatbin-sm-version.patch) | **Open (`MERGEABLE`): [vosen/ZLUDA#712](https://github.com/vosen/ZLUDA/pull/712)** (resolves `// TODO: actually sort by SM`) | `impl::module::tests`: `2/2 ok`; `library_loads_without_context_zluda`: `ok` (`0.02 s`) |
| **05** | [`0005-ptx-implement-red-atomic-reduction-instruction.patch`](0005-ptx-implement-red-atomic-reduction-instruction.patch) | **Merged: [vosen/ZLUDA#713](https://github.com/vosen/ZLUDA/pull/713)** (`ddfd719` / `v7-preview.24`) | `test::spirv_run::red_add_float_{amdgpu,llvm}`: `2/2 ok` (`0.11 s`) |
| **06** | [`0006-zluda-implement-stream-info-and-query-apis.patch`](0006-zluda-implement-stream-info-and-query-apis.patch) | **Open (`MERGEABLE`): [vosen/ZLUDA#716](https://github.com/vosen/ZLUDA/pull/716)** (`cuStreamGetFlags/Priority/Device/Id/Ctx` + `Query_ptsz`) | `impl::stream::tests::stream_info_and_query_zluda`: `ok` (`0.02 s`) |
| **07** | [`0007-zluda-implement-launch-host-func-and-async-2d-3d-memcpy.patch`](0007-zluda-implement-launch-host-func-and-async-2d-3d-memcpy.patch) | **Open (`MERGEABLE`): [vosen/ZLUDA#720](https://github.com/vosen/ZLUDA/pull/720)** | `launch_host_func_ordered_and_ptsz_zluda`: `ok` (`0.03 s`); `impl::memory::tests` (`*_zluda`): `3/3 ok` (`0.03 s`) |
| **08** | [`0008-zluda-implement-mipmapped-arrays-and-external-memory-interop.patch`](0008-zluda-implement-mipmapped-arrays-and-external-memory-interop.patch) | **Open (`MERGEABLE`): [vosen/ZLUDA#721](https://github.com/vosen/ZLUDA/pull/721)** | `mipmapped_array_create_get_level_copy_and_destroy_zluda`: `ok` (`0.03 s`); `external_memory_attribute_and_validation_zluda`: `ok` (`0.02 s`) |
| **09** | [`0009-zluda-implement-external-semaphore-interop.patch`](0009-zluda-implement-external-semaphore-interop.patch) | **Open (`MERGEABLE`): [vosen/ZLUDA#724](https://github.com/vosen/ZLUDA/pull/724)** | `impl::driver::tests::external_semaphore_validation_and_zero_count_zluda`: `ok` (`0.07 s`) |
| **10** | [`0010-zluda-implement-graph-mem-alloc-free-and-capture-deps.patch`](0010-zluda-implement-graph-mem-alloc-free-and-capture-deps.patch) | **Open (`MERGEABLE`): [vosen/ZLUDA#725](https://github.com/vosen/ZLUDA/pull/725)** | `impl::graph::tests::graph_mem_alloc_free_capture_deps_and_auto_free_replay_zluda`: `ok` (`0.02 s`) |
| **11** | [`0011-zluda-implement-external-event-graph-capture-nodes.patch`](0011-zluda-implement-external-event-graph-capture-nodes.patch) | **Open (`MERGEABLE`): [vosen/ZLUDA#731](https://github.com/vosen/ZLUDA/pull/731)** (`CU_EVENT_RECORD_EXTERNAL` / `CU_EVENT_WAIT_EXTERNAL` explicit graph nodes) | `impl::event::tests::external_event_graph_capture_fork_join_and_replay_zluda`: `ok` (`0.05 s`) |

## Remaining Upstream Coordination Items

See [`docs/ZLUDA_UPSTREAM_PATCHES.md`](../../docs/ZLUDA_UPSTREAM_PATCHES.md) for the full patch triage. All 11 standalone PR-eligible features (`0001`–`0011`) are staged and RX 7800 XT tested; remaining items are:

1. **Coordinate / Issue only:** `0010` (`noundef`/`poison` UB across 88/96 `__zluda_ptx_impl_*` helpers — coordinate with contributor writing an upstream fix) and CUDA 12.4 conditional graph nodes (`cuGraphConditionalHandleCreate` / `WHILE`, pending ROCm/HIP support).

## Applying Individually to `vosen/ZLUDA` `master`

Patches `0002`–`0004` and `0006`–`0011` are each independent and apply cleanly to `vosen/ZLUDA` `master` (`ad4e0ac`):

```bash
git checkout -b <topic-branch> origin/master
git am /path/to/isaac-radeon-bridge/compat/zluda-upstream-master-prs/00NN-*.patch
rustfmt --edition 2021 --check zluda/src/impl/*.rs
```
