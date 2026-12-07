# P20 zero-copy interop: reuse-first design

P20 starts from the merged P19 compact Vulkan point-cloud frame and adds a transportable same-host GPU-memory contract. The goal is not a generic CUDA/NITROS clone. The goal is the smallest Radeon/Vulkan path that proves the point payload can remain in GPU memory while a distinct Vulkan logical device consumes it, then maps that contract onto ROS 2's new pluggable buffer-backend model.

## Reused contracts

### Vulkan external memory

Use `VK_KHR_external_memory_fd` with `VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT` as the required P20 memory handle. A Vulkan-exported opaque FD can be transported through `dup`/`SCM_RIGHTS`; importing it creates another `VkDeviceMemory` object referring to the same underlying allocation. For Vulkan-originated OPAQUE_FD imports, allocation size and memory-type index must match the exporting allocation, so P20 records those values in the descriptor instead of trying to call `vkGetMemoryFdPropertiesKHR` (that query explicitly excludes OPAQUE_FD).

`VK_EXT_external_memory_dma_buf` / `VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT` is capability-probed and kept as the future Linux-native interchange path. It is not required for the first P20 gate because OPAQUE_FD already proves cross-logical-device zero-copy and has simpler Vulkan-to-Vulkan ownership rules.

### Vulkan external semaphore

Use `VK_KHR_external_semaphore_fd` with `VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT`. P19 completion is a timeline semaphore, and OPAQUE_FD supports permanent import while preserving the timeline semaphore type. `SYNC_FD` is intentionally not the P20 timeline transport: sync-fd has copy/temporary payload semantics and is aimed at binary synchronization rather than directly carrying a timeline semaphore contract.

The importer queue waits on the imported P19 timeline value before reading the imported point buffer. There is no CPU wait between P19 point generation and the P20 consumer dispatch.

### ROS 2 `rosidl::Buffer`

ROS 2 Lyrical/Rolling introduced pluggable `rosidl::BufferBackend` support for `uint8[]` payloads. The upstream CUDA backend is the closest reusable architecture: a ROS descriptor carries a small attachment/reference while the large payload stays in accelerator memory, and subscriber endpoint policy can fall back to CPU serialization when an accelerated backend is unavailable.

P20 follows that contract rather than inventing a new ROS message transport:

- backend name: `vulkan-radeon`;
- ROS descriptor carries token, payload bytes, point stride/count, slot generation/timeline value and physical-device identity;
- POSIX FDs are **not** serialized as integers through DDS;
- same-host endpoints transfer memory/semaphore FDs through a Unix-domain side channel using `SCM_RIGHTS`, keyed by the descriptor token;
- remote or incompatible endpoints return `nullptr` from the backend descriptor hook so normal CPU serialization remains available.

This is compatible with the `rosidl::BufferBackend` maximum descriptor size (4096 bytes) and endpoint-aware negotiation model.

### NITROS / GXF

NITROS is useful prior art for type negotiation and accelerator-resident graphs, but its documented zero-copy assumptions are NVIDIA/CUDA-oriented and historically favor same-process accelerated chains. P20 reuses the negotiation idea, not GXF or CUDA implementation code. ROS `rosidl::Buffer` is a better upstream integration point for a Radeon/Vulkan backend in 2026.

## Implementation boundaries

P20 builds a dedicated translation unit that includes the proven P19 implementation. Compile-time Vulkan-call shims alter only the P20 build:

1. producer `VkDevice` creation enables external-memory-fd and external-semaphore-fd;
2. P19 point/mask buffers created by the P20 build are exportable OPAQUE_FD allocations;
3. P19 timeline semaphores created by the P20 build are exportable OPAQUE_FD semaphores;
4. ordinary P19 builds are unchanged.

The P20 importer creates a second Vulkan logical device on the same RX 7800 XT physical device, imports the point allocation and P19 timeline, waits on the imported timeline in `vkQueueSubmit`, dispatches a compute checksum/min-range consumer directly over the imported point buffer, and reads back only a 16-byte summary.

## Hard gate

P20 is GREEN only if RX 7800 XT hardware shows all of the following:

- external OPAQUE_FD memory exportable + importable for the point-buffer usage;
- external OPAQUE_FD semaphore exportable + importable for timeline semaphore use;
- a P19 compact frame is produced without raw P18 readback;
- point-memory FD and timeline-semaphore FD are exported successfully;
- a second logical Vulkan device imports both handles;
- importer queue waits on the exported P19 timeline value and consumes the imported point allocation;
- imported hit count / minimum range / checksum match the P18/P19 producer summary;
- producer P18 raw-result readback remains zero;
- no point payload bytes are copied through host memory in the interop path;
- stale/released frame descriptors are rejected;
- repeated export/import does not grow producer point-pool allocation.

## Deferred to later P20/P21 work

- cross-process Unix-domain `SCM_RIGHTS` rendezvous service and ROS plugin runtime test;
- DMA_BUF mandatory gate (kept optional until capability/equivalence evidence justifies it);
- cross-process lifetime reclamation/lease expiry;
- deferred GPU object destruction tied to consumer timeline retirement (P21);
- remote-machine transport, which necessarily needs a non-zero-copy fallback or a different fabric.