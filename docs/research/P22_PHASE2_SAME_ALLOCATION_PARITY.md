# P22 Phase 2 — same-allocation transport parity

Date: 2026-08-22

## Decision fixed before implementation

Phase 2 must not introduce a second lifetime model, allocator, or frame pool.

The authority remains the already-proven P21 path:

- P19 owns the compact point/meta slot allocations;
- P21 owns external slot admission, `(slot, sequence, generation)` validation,
  per-slot READY/COMPLETE timeline values, producer reacquire, retirement,
  explicit collection, cancellation safety, and bounded backpressure;
- P22 changes transport plumbing only.

## Why same-allocation comparison is now the minimum experiment

The closed, non-merge Phase 2 architecture probe PR #35 ran on the exact
RX 7800 XT / RADV machine and returned:

- workflow run `32501109207`: SUCCESS;
- `PASS_P22_DUAL_HANDLE_EVIDENCE`;
- decision `GO_DUAL_HANDLE_P21_ALLOCATION_REUSE`;
- one 4 MiB BDA storage allocation exported successfully as both
  `OPAQUE_FD` and `DMA_BUF`;
- both exports report the same allocation size and memory type 0.

Therefore Phase 2 does not need a second allocation or a second producer frame.
Using either would add comparison ambiguity and duplicate allocation policy for
no demonstrated value.

## Phase 2 implementation shape

The P22 build compiles the canonical `p21-vulkan-retirement-final.cpp` and adds
only link-time external-memory plumbing plus a transport comparator.

For each real P19 frame:

1. P21 performs the canonical producer release to `VK_QUEUE_FAMILY_EXTERNAL` and
   creates the canonical lease/generation.
2. The exact P19 point/meta `VkDeviceMemory` is exported both ways:
   - existing P21 `OPAQUE_FD` descriptor;
   - P22 `DMA_BUF` handle from the same allocation.
3. A distinct Vulkan consumer imports the OPAQUE_FD view, waits P21 READY,
   copies the complete point and meta buffers into consumer-owned evidence
   storage, releases ownership, and advances the existing P21 per-slot timeline.
4. A distinct Vulkan consumer imports the DMA_BUF view of the same allocation,
   captures the complete point and meta buffers the same way, and advances the
   same P21 per-slot timeline again.
5. The two consumer captures must match byte-for-byte for both point and meta
   buffers. Checksum-only equality is not accepted as the hard parity proof.
6. The existing P21/P20 imported-point summary path is then reused with the
   DMA_BUF view, and its count/min-range/checksum must match the producer-side
   P18/P19 semantic evidence.
7. P21's existing `scheduleProducerReacquire()` remains the only path that
   returns ownership to the producer and creates the retirement record.
8. P21 explicit collection remains the only operation that makes the source
   slot reusable at the Python/public lifecycle level.

The consumer evidence readback is intentional test instrumentation. Producer
raw LiDAR and compact point-cloud payload readback must remain zero.

## Hard Gate

The targeted Phase 2 gate requires all of the following on RX 7800 XT:

- OPAQUE_FD and DMA_BUF capabilities for the real P19 allocation path;
- three simultaneous P21 external loans on distinct slots;
- fourth producer submission blocked;
- completion order `2 -> 0 -> 1`;
- same P19 allocation/frame used for both handle kinds;
- full point-buffer byte equality between OPAQUE_FD and DMA_BUF views;
- full meta-buffer byte equality between OPAQUE_FD and DMA_BUF views;
- DMA_BUF imported summary equals P18/P19 producer count/min-range/checksum;
- producer raw-result readback delta = 0;
- producer compact-point readback delta = 0;
- P18/P19 pool allocation unchanged;
- no measured steady-state `vkDeviceWaitIdle` increase;
- no source-slot reuse before explicit P21 collect;
- final P21 active loans / retirement count / retirement bytes = 0.

The classifier emits `GO_REAL_ROSIDL_BUFFER_BACKEND` only when every condition
above is GREEN. Otherwise the decision is `HOLD_P22_PHASE2_FIX_FIRST_FAILURE`.

## Reuse / non-goals

Deliberately reused:

- `p21-vulkan-retirement-final.cpp` as lifetime authority;
- P19 real compact point/meta storage;
- P20 imported point-summary shader and consumer implementation;
- P21 per-slot external timelines and global retirement timeline;
- P21 cancellation/collection/backpressure behavior.

Deliberately not added:

- P22 retirement state;
- P22 frame pool;
- P22 allocator;
- duplicate generation/token table;
- HIP path;
- sync_file production backend;
- ROS transport before Phase 2 parity is proven.

## Next boundary

Only after `PASS_P22_PHASE2_SAME_ALLOCATION_PARITY`:

1. implement the real ROS `rosidl::BufferBackend` around the proven P21/P22
   descriptor and same-host FD side channel;
2. prove same-host cross-process runtime semantics;
3. benchmark performance/interoperability value;
4. consolidate the P18-P22 historical overlays into one canonical runtime
   architecture while retaining old phases as regression/reference evidence;
5. run long-duration realistic scene/lifecycle stress;
6. run one final exact-head full regression.
