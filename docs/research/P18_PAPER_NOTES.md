# P18 paper and historical-systems notes

Date: 2026-08-20

This note complements `P18_ASYNC_GPU_LIDAR_REUSE.md` with papers and older systems that informed the design. No paper/source code is copied into the implementation.

## Papers

### FastFlow: Efficient Parallel Streaming Applications on Multi-core (Aldinucci, Torquati, Meneghin, 2009)

FastFlow builds streaming computation from lock-free queues, emphasizing asynchronous producer/consumer flow and ownership of references rather than copying payloads through each stage.

**P18 implication:** the LiDAR producer should publish a frame token/capability, not materialize/copy a CPU result object on every frame. A bounded single-producer pool is simpler than introducing a general MPMC scheduler.

### On Concurrent Reading and Writing (Lamport, 1977)

Lamport's early work is a useful reminder that concurrent state needs a precise publication/visibility contract even when the shared data representation itself is simple.

**P18 implication:** `slot` alone is not a sufficient handle because a slot is reused. `sequence` is the publication identity and is validated on every operation; a stale `(slot, sequence)` pair is rejected.

### ipc_shared_ptr: A Publish/Subscribe-Aware Smart Pointer for Cross-Process Object Lifetime Management (Ishikawa-Aso et al., 2026)

This work focuses on the difficult part of true zero-copy pub/sub: an owner must not reclaim an object while subscribers still reference it, but the object must eventually be reclaimed. It compares owner-driven and single-writer lifetime-management approaches at Autoware-scale workloads.

**P18 implication:** lifetime is a first-class API property. The first P18 implementation deliberately keeps one LiDAR producer and explicit loan/release rather than adding distributed/general-purpose reference counting. If/when frames cross a process boundary, crash recovery and subscriber lifetime become a separate milestone instead of being hidden inside the current same-device handle.

### Recent ROS 2 communication surveys / zero-copy evaluations

Recent ROS 2 communication evaluations continue to show large-message sensor traffic as a primary use case for shared-memory/zero-copy techniques, while also documenting fixed-pool exhaustion and variable-size-message constraints.

**P18 implication:** pool-full is a first-class status and must be measured. It is not acceptable to silently overwrite a loaned frame or silently drop a frame while reporting success.

### GPU LiDAR simulation research

Recent GPU LiDAR simulation work, including high-throughput ray/splat/mesh pipelines, reinforces that the ray stage is useful only when downstream processing can remain accelerator-resident. Returning every raw ray result to the CPU defeats much of that advantage.

**P18 implication:** the gate includes a second GPU compute consumer over the complete result buffer and permits CPU readback only through an explicit compatibility API.

## Historical / production-system patterns

### LMAX Disruptor

The important transferable mechanism is preallocated ring slots addressed by monotonically progressing sequences. Consumers advance independently and slot wrap must not overwrite data that is still in use.

### DPDK `rte_ring`

A fixed-capacity ring makes capacity/backpressure observable and avoids allocator activity in the hot path. Bulk/stream processing also argues for keeping frame metadata small.

### Linux lockless ring buffers

Reserve/commit and overwrite-vs-backpressure are explicit policy choices rather than accidental behavior. P18 chooses backpressure for still-loaned frames.

### OpenGL Pixel Buffer Objects

A classic failure mode of an "asynchronous" transfer API is immediately mapping/waiting for the buffer after issuing work. The name changes, but the pipeline remains synchronous.

**P18 implication:** `submit_lidar_frame()` never waits. `wait()`, `summary()`, and `readback()` remain separate calls so tests can prove the no-wait phase really has zero implicit waits.

## Design conclusions retained

1. One producer, finite preallocated slots.
2. `sequence` is the frame identity; `slot` is storage location only.
3. Data buffer and readiness token are independent concepts.
4. Release is explicit and is distinct from readiness/readback.
5. Pool-full is observable backpressure, never silent overwrite.
6. Full results stay on the GPU by default.
7. CPU readback is an opt-in compatibility operation and counted separately.
8. Cross-process reference recovery, dma-buf export, and external synchronization are deferred until an actual external consumer exists.
