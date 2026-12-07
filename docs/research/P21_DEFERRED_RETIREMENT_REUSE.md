# P21 deferred-retirement reuse survey

P21 replaces P20's single external export and mutation-time scene drain with a bounded, timeline-driven lifetime ledger. The design deliberately reuses the P18/P19/P20 Vulkan objects and ABI patterns instead of introducing a second allocator or a CUDA/HIP compatibility layer.

## Sources reused

### Vulkan timeline semaphores

Vulkan 1.2 timeline semaphores are monotonic 64-bit counters and are the natural completion clock for deferred lifetime decisions. Khronos' current timeline documentation also warns against treating `vkDeviceWaitIdle()` as the ordinary drain mechanism for out-of-order asynchronous work; timeline waits are the narrower synchronization primitive.

- https://docs.vulkan.org/refpages/latest/refpages/source/VK_KHR_timeline_semaphore.html
- https://docs.vulkan.org/samples/latest/samples/extensions/timeline_semaphore/README.html
- https://docs.vulkan.org/tutorial/latest/Advanced_Vulkan_Compute/08_Asynchronous_Compute/03_timeline_semaphores.html

P21 therefore assigns a monotonically increasing producer `retire_value` and destroys/recycles a record only after `vkGetSemaphoreCounterValue(retire_timeline) >= retire_value`.

### External queue-family ownership

P20 already proved `VK_QUEUE_FAMILY_EXTERNAL` on the RX 7800 XT. Khronos defines it for external queues using the same underlying physical device/device group and driver, which matches P20/P21's second-logical-device consumer.

- https://docs.vulkan.org/refpages/latest/refpages/source/VK_QUEUE_FAMILY_EXTERNAL.html
- https://docs.vulkan.org/tutorial/latest/Advanced_Vulkan_Compute/08_Asynchronous_Compute/02_concurrent_execution.html

P21 keeps the explicit release/acquire handshake:

`producer -> VK_QUEUE_FAMILY_EXTERNAL -> importer -> VK_QUEUE_FAMILY_EXTERNAL -> producer`.

### Deferred destruction implementations

Daxa is useful prior art for tying object reclamation to GPU submit progress rather than wall-clock age. Its public project description explicitly includes automatic resource destruction after GPU execution, and newer releases track deferred destruction from GPU submit progress.

- https://github.com/Ipotrick/Daxa
- https://github.com/Ipotrick/Daxa/releases

P21 copies the *lifetime model*, not Daxa source code. No Daxa dependency is introduced.

## Important design decision: do not share one externally-signaled timeline across independent slots

A timeline counter represents one monotonic order. Independent external consumers can finish out of order. Allowing slot C to signal a higher value before slot A has actually finished would make a single shared external timeline unsafe as a per-lease completion oracle.

P21 therefore uses:

1. one exportable timeline semaphore **per P19 slot** for producer-ready / external-complete handoff;
2. one producer-only global `retire_timeline` for reclamation;
3. external completion is first proven on that slot's own timeline;
4. producer reacquire is then submitted and signals the next global `retire_value`;
5. all object/lease collection uses only the global retire counter.

This preserves out-of-order external completion without allowing one lease to falsely retire another.

## External-loan lifecycle

For each slot generation:

```text
P19 point frame ready
  -> producer release barrier
  -> slot timeline READY value
  -> OPAQUE_FD descriptor
  -> importer waits READY
  -> importer acquire / GPU consume / release
  -> slot timeline COMPLETE value
  -> producer acquire
  -> global retire timeline RETIRE value
  -> collect(completed_retire)
  -> P19 + P18 source loans may be released/reused
```

Cancellation does not infer completion from time. An unconsumed descriptor closes its FDs and schedules producer reacquire after the slot's READY value. Memory is not returned to the P19/P18 slot pool until the resulting global retire value completes.

P21 keeps the P20 ROS rule: descriptor metadata can carry token, generation and timeline values, while raw POSIX FD integers travel only over the Unix `SCM_RIGHTS` side channel.

## BLAS/TLAS retirement

The existing P16/P17 implementation is safe in P18-P20 because Python drains the latest P18 timeline before structural scene mutation. The unsafe points once that drain is removed are the immediate destruction paths in P16/P17 rebuild/removal/TLAS rebuild.

P21 changes only its own ABI path:

- same-topology BLAS refit and same-count TLAS update remain in-place because they are submitted on the same producer queue after earlier ray readers;
- topology-changing BLAS updates build a replacement first and retain the old BLAS/storage;
- TLAS rebuild builds new instance/TLAS/scratch resources first, publishes them for subsequent submissions, then puts the old TLAS plus any superseded BLAS records into the retirement ledger;
- the last P18 submission sequence that could reference the old AS is converted into a global retire-timeline signal submission;
- actual Vulkan destruction happens only in `collect()` after that retire value is complete.

No mutation-time `vkDeviceWaitIdle()` is permitted. Final teardown may still perform a bounded drain.

## Boundedness / backpressure

P21 is deliberately finite:

- external loans are bounded by the existing P18/P19 slot count;
- retirement records and retirement bytes have explicit caps;
- before admitting a new retire record, P21 first collects completed work;
- if the cap would still be exceeded, the mutation/export is rejected rather than growing VRAM without bound;
- wall-clock timeout is never retirement evidence.

## P21 RX 7800 XT hard gate

The hardware gate must prove all of the following before merge:

- at least three simultaneous external point-cloud loans on distinct slots;
- fourth producer frame is blocked while those slots remain externally owned;
- external consume completion can occur in order `2 -> 0 -> 1` without stale/early reuse;
- cancellation holds the source slot until producer reacquire retirement completes;
- stale generation/token is rejected after slot reuse;
- repeated topology-changing BLAS + TLAS replacement runs without the P18 scene-drain wait;
- `vkDeviceWaitIdle` delta is zero during the measured steady/mutation path;
- delayed collection stays below configured retirement record/byte caps;
- after catch-up, pending retire count/bytes and active external loans return to zero;
- P18 raw result readback remains zero;
- P19 compact-point payload readback remains zero;
- P18/P19 pool allocation is unchanged after warm-up;
- diagnostics include peak retirement count/bytes, oldest retire lag, reclaimed records/bytes and forced-drain count.

## Deferred work

P22 owns long soak, repeated reload/teardown, fragmentation pressure, and broader PointInstancer/nested-instancing/query-semantic stress. P21 is only the lifetime mechanism and its bounded hardware proof.
