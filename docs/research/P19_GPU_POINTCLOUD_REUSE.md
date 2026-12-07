# P19 research — same-device GPU LiDAR point-cloud consumer

Date: 2026-08-21

P18 proved that full LiDAR `RayResult[]` can remain device-local and be consumed by a second Vulkan compute stage without mandatory full host readback. P19 moves the production-facing representation one step further: raw ray hits are converted and compacted on the same Vulkan device into a point-cloud buffer that downstream GPU work can consume directly.

## Reuse survey carried forward from P18

P19 intentionally reuses the research already recorded for P18 rather than introducing a new runtime framework dependency.

- **Vulkan timeline semaphores** — preserve separate producer and consumer completion sequences. P19 waits on the P18 producer timeline in `vkQueueSubmit` and signals a P19 consumer timeline after compaction.
- **Vulkan buffer device address** — expose the compact point buffer and valid-mask addresses only under the same-device lifetime contract. Device addresses are not treated as cross-process handles.
- **ROS 2 loaned-message ownership** — the raw P18 source loan remains held while P19 consumes it; releasing the P19 point frame returns both consumer and producer loans in order.
- **NITROS/GXF accelerator-native graph concept** — keep data in GPU-native form between producer and consumer and adapt only at an explicit compatibility boundary. CUDA/GXF implementation details are not reused.
- **Arrow C Device Interface ABI concept** — keep the device frame descriptor small: representation metadata, device address/size, completion token, and explicit release.
- **GStreamer/iceoryx bounded-pool lifetime pattern** — preallocate a fixed set of point buffers matching the P18 producer slots; do not allocate per scan.
- **stream compaction / prefix allocation pattern** — hits reserve compact output indices with a GPU atomic counter. This first P19 gate favors a simple correctness-first single-pass implementation over a multi-pass scan dependency.

## Decisions

| Topic | P19 decision |
|---|---|
| Vulkan device | Reuse the exact P18 `VkDevice`, queue, and source slot buffers |
| Producer/consumer sync | GPU-side wait on P18 timeline; signal a distinct P19 timeline |
| Raw results | Never read `RayResult[]` to host on normal P19 submit/consume path |
| Point storage | One preallocated device-local compact point buffer per P18 slot |
| Validity | One preallocated device-local bit mask per slot |
| Count/meta | Tiny host-visible metadata buffer; reading it is explicit and separately accounted |
| Point ABI | 32-byte record: XYZ, range, instance id, source ray index, intensity, flags |
| Intensity | Neutral `1.0` placeholder until a material/return model exists; ABI field is reserved now to avoid later stride changes |
| Frame timing | `frame_index`, simulation timestamp, and sensor pose are snapshotted by the caller at submit and attached immutably to the loaned Python frame |
| Backpressure | P18 source slot remains loaned for the full P19 consumer lifetime; no overwrite/reuse while compaction is in flight |
| Release | P19 native release rejects a frame that has not reached its consumer timeline value |
| Debug compatibility | Compact-point readback is explicit; raw P18 readback remains unused by the P19 gate |
| Cross-process export | Deferred to P20, where external memory and external semaphore fd have a real consumer |
| Multi-pass scan/subgroup compaction | Deferred until profiling shows the simple atomic compactor is a bottleneck |

## Point representation

```text
PointRecord (32 bytes)
  float x
  float y
  float z
  float range
  uint32 instance_id
  uint32 source_ray_index
  float intensity
  uint32 flags      # bit0 = valid hit
```

The point shader reconstructs the original LiDAR beam direction from the same compact P18 control buffer used by the ray-query shader. For each valid hit it computes:

```text
world_point = sensor_origin + beam_direction * hit_range
```

and atomically reserves one compact output index. A separate validity bit mask retains source-ray membership without expanding misses into point records.

## P19 hard gate

The RX 7800 XT / RADV gate requires:

1. exact Radeon device selection and the existing P18 producer path;
2. three preallocated P19 point slots with stable allocation;
3. three chained P18->P19 submissions with no CPU wait between producer submit and consumer submit;
4. P19 device addresses are non-zero/distinct and the public point-frame metadata does not expose the raw P18 result address;
5. pool-full backpressure remains explicit while all producer/consumer loans are held;
6. GPU compact hit count exactly matches the P18 GPU summary hit count;
7. explicit compact-point readback matches P18 summary count/min-range/checksum and reconstructs XYZ within tolerance;
8. P18 raw full-result readback remains exactly zero for the whole P19 gate;
9. stale P19 `(slot, sequence)` handles are rejected after slot reuse;
10. >=64 steady-state point frames add no P18/P19 pool allocations and perform no point/raw readback;
11. frame index, simulation timestamp, and sensor pose survive the loan unchanged;
12. P18 synchronous/async APIs remain available for regression.

No external source code is copied by P19 and no new third-party runtime dependency is introduced.
