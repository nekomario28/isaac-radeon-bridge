# P22 DMA-BUF + DRM timeline loan Phase 1

Date: 2026-08-21

## Purpose

Phase 0 proved that the exact RX 7800 XT / RADV stack can export/import Vulkan storage as DMA-BUF and can share a Vulkan OPAQUE_FD timeline semaphore with DRM as a whole syncobj. Phase 1 asks the narrower question needed before changing the real P19/P21 allocator:

> Can Linux-native DMA-BUF memory plus a DRM-shared timeline preserve the proven P21 loan/reuse contract under real GPU ownership transfers?

This phase is intentionally production-neutral. P19/P20/P21 runtime sources remain unchanged.

## Reused design

The prototype reuses the semantics already proven in P21 rather than inventing a second lifetime model:

- fixed three-slot pool;
- monotonically increasing sequence and per-slot generation;
- exact `(slot, sequence, generation)` token validation;
- producer release to `VK_QUEUE_FAMILY_EXTERNAL`;
- external consumer acquire/use/release;
- completion before producer reacquire;
- producer-only retirement timeline;
- storage remains unavailable until explicit collect observes retirement;
- backpressure instead of overwrite when all loans are live;
- cancellation performs a real ownership hand-back before completion;
- no wall-clock timeout, FD close, or process return is treated as completion.

Only the transport changes:

- payload memory: Vulkan OPAQUE_FD baseline -> DMA-BUF;
- synchronization bridge: imported Vulkan timeline on a second device -> the producer timeline exported as OPAQUE_FD and imported into DRM as a whole syncobj;
- READY is signaled by Vulkan and observed by DRM;
- after the consumer GPU fence proves its EXTERNAL release, COMPLETE is signaled by DRM on the same timeline;
- producer Vulkan waits that COMPLETE point before reacquiring the buffer.

## Prototype

Files:

- `tools/p22-dmabuf-drm-loans.cpp`
- `scripts/run-p22-dmabuf-drm-loans.sh`
- `scripts/classify-p22-dmabuf-drm-loans.py`
- `tests/test_p22_dmabuf_drm_loans.py`

The producer owns three 1 MiB exportable storage buffers created with the P19/P20 buffer-device-address allocation contract. Each DMA-BUF is imported into a distinct Vulkan logical device. The consumer reads the imported GPU allocation with a transfer operation into a consumer-owned evidence buffer; the producer never maps or reads back the payload.

## First real-hardware result

PR #33 initial runtime head: `f81c56d3edede7bf8771e8c070bb7b0fc28cf69e`.
P22 workflow run: `32489739884`.
Runner: self-hosted RX 7800 XT Linux runner.
GPU: exact `1002:747e`, AMD Radeon RX 7800 XT (RADV NAVI32).

The complete P22 workflow passed on its first Phase 1 execution:

- `PASS_P22_CAPABILITY_EVIDENCE`
- `PASS_P22_DRM_TIMELINE_BRIDGE_EVIDENCE`
- `PASS_P22_DMABUF_DRM_LOAN_CONTRACT`
- Phase 1 decision: `GO_P19_P21_DMABUF_ALLOCATION_OVERLAY`

Measured Phase 1 facts:

- 3 simultaneous distinct loans: PASS;
- 4th submission blocked: PASS;
- out-of-order completion `2 -> 0 -> 1`: PASS;
- imported DMA-BUF payload checksum exact: PASS;
- reuse remained blocked after completion until explicit collect: PASS;
- explicit collect released all three slots: PASS;
- reused slot advanced generation and rejected the old token: PASS;
- cancellation retained the slot until a real consumer EXTERNAL acquire/release, DRM COMPLETE signal, producer reacquire, and explicit collect: PASS;
- peak active loans: 3;
- backpressure events: 2;
- consumed frames: 4;
- cancelled frames: 1;
- DRM READY waits: 5;
- DRM COMPLETE signals: 5;
- producer payload readback: 0 bytes;
- consumer evidence readback: 4 MiB;
- final active loans: 0;
- final pending retirement: 0;
- final retire timeline value: 5;
- allocation set remained stable after initialization;
- no `vkDeviceWaitIdle` or `vkQueueWaitIdle` is present in the prototype.

The initial JSON accidentally left the diagnostic `external_allocation_events` field at its default zero even though the internal stability comparison used the real initialized allocation count. A follow-up changes only that evidence assignment so the emitted metric reports the same count used by `allocation_stable`; it does not alter the GPU ownership or lifetime path.

## Promotion boundary

This result is enough to proceed to the next implementation step, but **not** enough to replace P21.

Next, add a P22-specific allocation/export overlay around the real P19 compact point/meta slots so the actual P19 payload can be exported as DMA-BUF while retaining P21's existing token/generation/retirement authority. Then run the same P21 semantics and compare the imported P19 checksum/count/min-range to the P21 OPAQUE_FD control.

Do not duplicate the P21 state machine if the existing authority can be reused. Prefer changing only allocation/export/import handle plumbing around the proven P19/P21 lifecycle.

Promotion to a user-facing/default backend requires actual P19 payload correctness parity first, and performance/interoperability value only after correctness is GREEN.

## Licensing / provenance

No third-party source is copied. The implementation consumes Vulkan, Linux DMA-BUF semantics, and libdrm's installed ABI. Kernel/libdrm sources remain protocol/reference material; P21/P20 code in this repository is the primary implementation precedent.
