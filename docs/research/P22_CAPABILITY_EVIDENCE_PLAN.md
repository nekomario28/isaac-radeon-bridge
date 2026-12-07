# P22 capability evidence plan

Date: 2026-08-21

## Purpose

P20/P21 already prove Vulkan `OPAQUE_FD` zero-copy memory and explicit timeline-driven lifetime retirement on the RX 7800 XT. P22 does **not** replace that backend speculatively. Phase 0 asks whether Linux-native DMA-BUF / explicit-sync transports are actually usable on the exact self-hosted RX 7800 XT stack.

This phase is evidence-only. A missing capability is a valid result, not a reason to add a compatibility shim.

## Prior art surveyed

### Linux dma-buf / sync_file

Kernel documentation explicitly supports the cross-API pattern:

1. export current dma-buf fences with `DMA_BUF_IOCTL_EXPORT_SYNC_FILE`;
2. make explicit GPU work wait on that fence and produce a completion fence;
3. import the completion fence with `DMA_BUF_IOCTL_IMPORT_SYNC_FILE`.

The kernel documentation also warns that the multi-step sequence is not atomic and that application-level ordering remains the caller's responsibility.

References:

- https://www.kernel.org/doc/html/latest/driver-api/dma-buf.html
- https://www.kernel.org/doc/html/latest/driver-api/sync_file.html

**Adopt:** DMA-BUF memory and sync_file as a Linux-native candidate transport.

**Do not infer:** FD close, process return, or elapsed time are not completion proofs. P21 token/generation/explicit-collect rules remain necessary.

### DRM syncobj timeline

libdrm exposes `drmSyncobjTimelineSignal` and `drmSyncobjTimelineWait`, backed by DRM timeline syncobj ioctls. This is semantically closer to P21 per-slot timelines than a stream of one-shot fence FDs.

References:

- libdrm `xf86drm.h` / `xf86drm.c`
- Linux UAPI `include/uapi/drm/drm.h`
- Wayland `linux-drm-syncobj-v1`

**Adopt as comparison candidate:** if the exact RX 7800 XT render node can create, signal, and wait a timeline syncobj.

### ROS 2 / iceoryx

Loaned-message/shared-memory systems reinforce the finite-pool rule: storage cannot be recycled while a borrower still owns it; long-lived loans create backpressure.

References:

- https://github.com/ros2/design/blob/gh-pages/articles/zero_copy.md
- https://github.com/eclipse-iceoryx/iceoryx
- https://github.com/eclipse-iceoryx/iceoryx2

**Adopt semantics only:** bounded loans, explicit return/collect, compact control metadata separated from payload storage.

### HIP / Vulkan

AMD HIP documentation is contradictory on Linux external semaphores: external-interoperability examples show OPAQUE_FD use while API reference material has stated external semaphore APIs are unsupported on Linux. RX 7800 XT hardware support alone does not resolve the API question.

**Decision:** HIP remains optional capability evidence after Linux-native DMA-BUF evidence. It is not a P22 dependency.

## Phase 0 probe

`tools/p22-linux-native-caps.cpp` is intentionally independent of the P20/P21 production ABI. It measures:

1. exact Vulkan device identity `1002:747e`;
2. `VK_KHR_external_memory_fd` and `VK_EXT_external_memory_dma_buf`;
3. `vkGetPhysicalDeviceExternalBufferProperties` for the P19/P20 point-buffer usage (`STORAGE_BUFFER | TRANSFER_SRC | SHADER_DEVICE_ADDRESS`);
4. buffer-device-address feature plus `VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT`, matching the P19/P20 export allocation contract;
5. real 4 MiB exportable DMA-BUF allocation;
5. `vkGetMemoryFdKHR(... DMA_BUF ...)`;
6. FD size/identity evidence plus `vkGetMemoryFdPropertiesKHR` memory-type constraints;
7. import and bind into a second Vulkan logical device;
8. `DMA_BUF_IOCTL_EXPORT_SYNC_FILE` / `DMA_BUF_IOCTL_IMPORT_SYNC_FILE` on the exported FD;
9. exact RX 7800 XT DRM render-node discovery from sysfs;
10. libdrm syncobj timeline create / signal / wait.

No payload is copied to host for the compatibility check, no Kit/Isaac runtime is started, and no P20/P21 backend source is modified.

## Classification semantics

The Gate classification is `PASS_P22_CAPABILITY_EVIDENCE` when the exact-hardware measurement itself is trustworthy. Capability absence remains visible in the payload and yields a no-go decision rather than a false CI failure.

Candidate decisions:

- `GO_DMA_BUF_SYNC_FILE`
- `GO_DRM_SYNCOBJ_TIMELINE`
- both, if both are proven
- `KEEP_VULKAN_OPAQUE_FD_TIMELINE_ONLY` if neither Linux-native candidate is viable

A probe/build/device-identity failure is a real BLOCK because it means the evidence itself is not trustworthy.

## Production promotion rule

Do not build the P22 data path merely because an extension string exists. Promotion requires actual export/import plus usable completion transport on the target stack, then the full P21-equivalent correctness contract:

- >=3 distinct concurrent loans;
- bounded capacity/backpressure;
- out-of-order completion including `2 -> 0 -> 1`;
- no reuse before explicit collect;
- stale token/generation rejection;
- cancellation/abandonment cannot cause premature reuse;
- zero producer payload readback;
- stable pool allocation after warm-up;
- no steady-state global device idle;
- exact payload/checksum equivalence to P21 control.

Benchmark only after correctness parity. Keep the existing P21 `VULKAN_OPAQUE_FD_TIMELINE` backend as the control until a Linux-native backend gives measurable interoperability or performance value.

## Licensing / reuse

- No third-party implementation code is copied into the probe.
- Linux kernel implementation sources are GPL-2.0-only and are protocol/reference material here; userspace UAPI headers/ioctls are consumed through the installed system interfaces.
- ROS 2 / iceoryx concepts are used as design patterns, not copied implementation.
- libdrm is called through its installed shared-library ABI for capability testing.
- Any later source reuse must pin an exact revision and re-check its license first.
