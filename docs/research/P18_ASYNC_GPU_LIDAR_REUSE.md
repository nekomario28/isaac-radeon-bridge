# P18 research — asynchronous GPU-resident LiDAR frames

Date: 2026-08-20

P17 removed almost all steady-state host input upload for LiDAR, but the full ray result array is still read back to the CPU and every dispatch is serialized through a fence wait. P18 therefore targets a producer-owned GPU frame pool with explicit lifetime and timeline-based completion.

## Sources surveyed

### Vulkan / Khronos

- Vulkan timeline semaphore documentation and Khronos samples.
  - Timeline semaphores are monotonic 64-bit progress counters and are core in Vulkan 1.2.
  - They support GPU->GPU and GPU->CPU dependency tracking without one binary semaphore/fence per submission.
- Vulkan external memory/synchronization documentation.
  - Keep memory ownership and synchronization as separate contracts.
  - POSIX fd export is a later interoperability boundary, not required for the first in-process P18 gate.
- Vulkan Buffer Device Address.
  - A device address is a useful in-device pointer, but it is only meaningful within the owning Vulkan device/context contract and is not a cross-process transport by itself.

### Robotics / middleware

- ROS 2 zero-copy / loaned messages.
  - The producer can loan a finite preallocated object and the consumer must return/release it.
  - Holding a loan consumes finite pool capacity and can cause publication to stall/drop; lifetime must therefore be explicit.
- Eclipse iceoryx.
  - True zero-copy is built around producer-owned shared-memory chunks and loan/publish/release ownership rather than repeated allocation/copy.
- Isaac ROS NITROS / type adaptation and negotiation.
  - The useful transferable concept is keeping accelerator-native data in its native representation through a processing graph and adapting only at compatibility boundaries.
  - CUDA/GXF implementation details are not reused in the Radeon path.
- Holoscan/GXF block pools.
  - Preallocate a bounded number of fixed-capacity device blocks and recycle them instead of allocating per frame.

### Networking / kernels / concurrent systems

- DPDK `rte_ring`.
  - Fixed-capacity rings avoid linked allocation and suit bulk producer/consumer traffic.
  - Producer and consumer positions are independent; bounded capacity must have an explicit full policy.
- LMAX Disruptor.
  - Sequence numbers are the primary ownership/progress primitive; preallocated slots and consumer sequences prevent wrap/overwrite.
  - Single-producer sequencing is particularly cheap and matches one LiDAR producer.
- Linux lockless trace ring buffer.
  - Distinguishes reserve from commit and makes overwrite-vs-block policy explicit.
- Linux dma-buf / dma-fence / DRM syncobj timelines.
  - Buffers and completion fences are separate objects. This validates treating a GPU frame's data handle and ready sequence as independent fields.
  - dma-buf/export is deferred until an actual cross-process or cross-API consumer is connected.

### Media / data interchange

- GStreamer buffer pools / DMA-BUF.
  - Negotiate and reuse a finite pool; zero-copy requires compatible allocator/layout ownership, not just passing a pointer.
- Apache Arrow C Device Data Interface.
  - A small stable C ABI can describe device memory plus a synchronization event and release callback without depending on the full framework.
  - Vulkan is an explicitly represented device type in the interface.
- OpenGL Pixel Buffer Objects (older graphics pattern).
  - Asynchronous transfer only helps if the CPU does not immediately map/wait for the buffer. This is directly applicable to P18: a default API that submits and immediately reads the full result would preserve the old stall under a new name.

## Reuse decisions

| Source/pattern | Decision | P18 use |
|---|---|---|
| Vulkan timeline semaphore | **direct API pattern** | one monotonic completion timeline instead of per-dispatch fence wait |
| Vulkan BDA | **direct API pattern** | expose same-device result buffer address in opaque frame metadata |
| ROS 2 loaned message | **API/lifetime pattern** | frame is loaned from finite pool and explicitly released |
| iceoryx chunk ownership | **lifetime pattern** | producer retains allocation ownership; consumer holds a loan token |
| DPDK / Disruptor | **ring/sequence pattern** | fixed preallocated slots, sequence prevents stale-handle/reuse bugs |
| Linux ring buffer | **backpressure pattern** | never silently overwrite a still-loaned frame |
| Arrow C Device Interface | **ABI pattern** | small device-frame descriptor: device, address/size, ready token, release |
| GStreamer buffer pool | **pool pattern** | no per-frame buffer allocation in steady state |
| NITROS/GXF | **graph concept only** | keep LiDAR result accelerator-native until a compatibility boundary |
| dma-buf / DRM syncobj | **defer** | add only when a real cross-process/API consumer exists |
| VulkanMemoryAllocator | **defer** | useful once allocation count/fragmentation justifies replacing local allocator; P18 fixed pool does not need it yet |
| synchronization2 | **defer** | cleaner API, but timeline semaphore works with current Vulkan 1.2 path and avoids introducing another capability requirement |

No external source code is copied by P18. The above projects/specifications inform architecture and tests only, so no new build dependency is introduced by this research.

## P18 design contract

### Frame pool

Default 3 slots, configurable at creation within a small bounded range.

Each slot owns:

- compact host-visible LiDAR control buffer;
- device-local full `RayResult[]` output buffer;
- host-visible compact summary buffer used only for evidence/debug;
- one command buffer and descriptor set pair;
- last signaled timeline value;
- loaned/free state and generation/sequence identity.

Slots are allocated once for a fixed maximum ray capacity and reused.

### Frame descriptor

The C ABI returns an opaque/portable metadata structure conceptually equivalent to:

```text
GpuLidarFrame
  sequence: uint64
  slot: uint32
  ray_count: uint32
  ready_timeline_value: uint64
  result_device_address: uint64   # same Vulkan device only
  result_bytes: uint64
```

The sequence is the authoritative identity. A stale `(slot, sequence)` pair must be rejected after the slot is reused.

### Submission

`submit_lidar()`:

1. claims a free slot;
2. writes only the compact control/header data;
3. records GPU ray-query and GPU summary work against the slot-owned result buffer;
4. submits with the next timeline value;
5. returns immediately without `vkWaitForFences` / `vkWaitSemaphores`.

If every slot is still loaned, submission fails with a distinct pool-full status rather than overwriting unread data.

### Consumption

- `poll(frame)` checks the timeline counter without waiting.
- `wait(frame, timeout)` is explicit and measured separately.
- `summary(frame)` reads only the compact GPU-produced validation summary after completion.
- `readback(frame)` is an explicit compatibility path that performs full result readback and is counted as such.
- `release(frame)` returns the slot to the pool; release does not imply full CPU readback.

### GPU consumer proof

The P18 gate must include a second compute stage that consumes the full LiDAR result buffer on the GPU and emits only a compact summary. This proves that the full result can be consumed without D2H transfer.

### Safety / scene mutation

P18's first gate optimizes steady-state sensor frames on an unchanged persistent scene. Geometry/structural scene mutation must not free acceleration-structure resources while asynchronous frames still reference them. Until queue-ordered AS lifetime retirement is implemented, the P18 Python adapter will drain outstanding frame loans before unsafe structural/geometry recreation. Transform-only optimization can be handled separately once measured.

## Hard gate

The RX 7800 XT / RADV P18 gate should require:

1. exact target device and timeline semaphore support;
2. at least three slot allocations created once and stable across the run;
3. multiple LiDAR frames submitted with **zero implicit host waits**;
4. monotonically increasing timeline sequence values;
5. full ray results stored in device-local buffers and exposed by same-device frame metadata;
6. GPU summary consumer produces the expected hit count/checksum/min distance;
7. no full-result host readback during the no-readback phase;
8. explicit full readback of one selected frame matches the GPU summary / P17-compatible result;
9. stale frame handles are rejected after release/reuse;
10. pool-full behavior is explicit and does not overwrite loaned frames;
11. allocations remain constant during repeated steady-state submissions;
12. P17 synchronous LiDAR path remains available as fallback/regression.

## Expected next boundary after P18

If P18 passes, the next choice should be evidence-driven between:

- in-process GPU consumers using the frame descriptor directly;
- external memory + semaphore fd for cross-process/API consumers;
- ROS 2 type adaptation / loan-style publisher integration;
- queue-ordered scene/AS retirement so moving scenes remain fully asynchronous;
- GPU-side compaction to a point-cloud representation instead of raw ray results.
