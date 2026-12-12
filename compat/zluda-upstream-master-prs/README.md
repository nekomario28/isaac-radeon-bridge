# Upstream ZLUDA `master` PR Patch Series (`ddfd719` / `v7-preview.24`)

This directory contains **6 clean, upstream-ready patches** targeting `vosen/ZLUDA` `master` (`ddfd719` / `v7-preview.24`), formatted with `cargo fmt`, checked against ZLUDA's whitespace rules, and **verified live on AMD Radeon RX 7800 XT (`gfx1101`)** with native ZLUDA unit tests (`#[test_cuda]` / `test_ptx!`).

Unlike the `v7-preview.3` backport series in [`../zluda-upstream-patches/`](../zluda-upstream-patches/), this series:
- Drops `shfl.sync` 5-bit masking (already fixed upstream in `ptx/lib/zluda_ptx_impl.cpp:314`).
- Replaces the `red.global.add.f32` string rewrite with a **proper `ptx_parser` + `ptx` AST + LLVM `atomicrmw` compiler implementation** (`0005`, merged in `#713`).
- Properly tracks host-registered and stream-ordered allocations via `add_allocation` / `remove_allocation` so `cuPointerGetAttribute(CU_POINTER_ATTRIBUTE_CONTEXT)` works consistently with `cuMemAlloc_v2` / `cuMemHostAlloc`.
- Explicitly maps `hipGraphNodeType` → `CUgraphNodeType` (`0002`, handling HIP's `MemcpyFromSymbol`/`MemcpyToSymbol` offset before `BatchMemOp`), sorts fatbin PTX entries by `FatbinFileHeader::sm_version` before parsing (`0004`), and records creation-time `CUcontext` + program-unique IDs for stream queries (`0006`).
- Excludes `.callprototype` PTX text devirtualization (kept as a local PhysX compatibility patch; better tracked upstream as a compiler Issue/RFC rather than a text-level rewrite).

## Patch Matrix

| # | Patch | Upstream Status | Live RX 7800 XT Test Receipt |
|---|---|---|---|
| **01** | [`0001-zluda-implement-cuMemcpy-cuMemHostRegister-and-cuMem.patch`](0001-zluda-implement-cuMemcpy-cuMemHostRegister-and-cuMem.patch) | **Merged: [vosen/ZLUDA#707](https://github.com/vosen/ZLUDA/pull/707)** (`f483e62` / `v7-preview.23`) | `cargo test -p zluda --lib impl::memory::tests` (`*_zluda`): `2/2 ok` |
| **02** | [`0002-zluda-implement-cuda-graph-driver-apis.patch`](0002-zluda-implement-cuda-graph-driver-apis.patch) | **Submitted: [vosen/ZLUDA#711](https://github.com/vosen/ZLUDA/pull/711)** | `impl::graph::tests::graph_capture_inspect_upload_and_launch_zluda`: `ok` (`0.02 s`) |
| **03** | [`0003-zluda-implement-stream-ordered-mempool-apis.patch`](0003-zluda-implement-stream-ordered-mempool-apis.patch) | Ready (rebased on `f483e62`; queue after #711 merges to avoid `zluda_common/src/lib.rs` conflict) | `impl::memory::tests` (`*_zluda`): `3/3 ok` (`0.11 s`) |
| **04** | [`0004-zluda-select-highest-compatible-fatbin-sm-version.patch`](0004-zluda-select-highest-compatible-fatbin-sm-version.patch) | **Submitted: [vosen/ZLUDA#712](https://github.com/vosen/ZLUDA/pull/712)** (resolves `// TODO: actually sort by SM`) | `impl::module::tests`: `2/2 ok`; `library_loads_without_context_zluda`: `ok` (`0.02 s`) |
| **05** | [`0005-ptx-implement-red-atomic-reduction-instruction.patch`](0005-ptx-implement-red-atomic-reduction-instruction.patch) | **Merged: [vosen/ZLUDA#713](https://github.com/vosen/ZLUDA/pull/713)** (`ddfd719` / `v7-preview.24`) | `test::spirv_run::red_add_float_{amdgpu,llvm}`: `2/2 ok` (`0.11 s`) |
| **06** | [`0006-zluda-implement-stream-info-and-query-apis.patch`](0006-zluda-implement-stream-info-and-query-apis.patch) | **Submitted: [vosen/ZLUDA#716](https://github.com/vosen/ZLUDA/pull/716)** (`cuStreamGetFlags/Priority/Device/Id/Ctx` + `Query_ptsz`) | `impl::stream::tests::stream_info_and_query_zluda`: `ok` (`0.02 s`) |

## Applying Individually to `vosen/ZLUDA` `master`

Patches `0002`–`0004` and `0006` are each independent and apply cleanly to `vosen/ZLUDA` `master` (`ddfd719`):

```bash
git checkout -b <topic-branch> origin/master
git am /path/to/isaac-radeon-bridge/compat/zluda-upstream-master-prs/000N-*.patch
cargo fmt --check
```
