# `vulkan-radeon` rosidl::Buffer backend prototype

This directory freezes the ROS-facing contract for P20. The hardware gate does not depend on a ROS installation; it proves Vulkan external-memory/semaphore interoperability directly on the RX 7800 XT. This prototype is the next adapter layer for ROS 2 Lyrical/Rolling `rosidl::BufferBackend`.

## Why this uses `rosidl::Buffer`

ROS 2's 2026 buffer backend API already solves the transport negotiation problem for accelerator memory. A backend can provide a small endpoint-aware descriptor for `uint8[]` fields, and return `nullptr` when the peer cannot use it so the RMW falls back to ordinary CPU serialization. Reusing that upstream abstraction is preferable to creating a Radeon-only ROS message transport or copying NVIDIA NITROS/GXF internals.

Backend type: `vulkan-radeon`.

## Descriptor vs. FD transport

`VulkanBufferDescriptor.msg` is deliberately serializable and never contains raw POSIX FD integers. An FD number has meaning only in one process and cannot be made valid in another process by putting the integer in DDS.

For same-host compatible endpoints:

1. publisher registers the P20 `VulkanPointCloudExport` under a random token;
2. the ROS descriptor carries that token plus size/stride/generation/timeline metadata;
3. subscriber resolves the token over a Unix-domain rendezvous socket;
4. publisher transfers point-memory FD, meta-memory FD, and timeline-semaphore FD with `sendmsg(..., SCM_RIGHTS, ...)`;
5. subscriber imports the FDs into its Vulkan logical device;
6. subscriber waits on the imported timeline value in its Vulkan queue and consumes the GPU allocation without copying the point payload through host memory.

For remote-host peers, incompatible GPUs/drivers, or endpoints that do not advertise `vulkan-radeon`, `create_descriptor_with_endpoint()` returns `nullptr` and ROS uses the CPU path.

## Lifetime

P20 keeps the P19 frame loan alive while an export descriptor exists. P21 will turn this into timeline-driven deferred retirement suitable for asynchronous cross-process consumers. Until P21, the publisher-side rendezvous must not allow the P19 slot to be recycled before all registered consumers acknowledge or drop the export lease.

## Split ROS 2 Colcon packages (`ros2/packages/`)

The prototype contract in this directory is now split into buildable ROS 2 Lyrical/Rolling Colcon packages under [`ros2/packages/`](../packages/):

- [`ros2/packages/vulkan_buffer_backend_msgs`](../packages/vulkan_buffer_backend_msgs/package.xml): `VulkanBufferDescriptor.msg` (zero raw FD integers in DDS).
- [`ros2/packages/vulkan_buffer`](../packages/vulkan_buffer/package.xml): `AF_UNIX` `SCM_RIGHTS` + `SO_PEERCRED` FD rendezvous server/client (`rendezvous.hpp` / `rendezvous.cpp`) + P21 loan retirement + endpoint compatibility matcher (builds both under `colcon`/`ament_cmake` and standalone `cmake`).
- [`ros2/packages/vulkan_buffer_backend`](../packages/vulkan_buffer_backend/package.xml): `rosidl::BufferBackend` `pluginlib` plugin (`VulkanBufferBackend` + `VulkanBufferImpl<T>`) returning `nullptr` for remote/mismatched peers so RMW falls back to CPU DDS.

The upstream `ros2/rosidl_buffer_backends` CUDA backend is the structural reference. No CUDA source is copied.

## Live Two-Process RX 7800 XT Verification

[`scripts/run-p22-two-process-ipc.sh`](../../scripts/run-p22-two-process-ipc.sh) (`tools/p22-two-process-vulkan-ros-ipc.cpp`) compiles directly against `ros2/packages/vulkan_buffer/src/rendezvous.cpp` and `libvulkan.so.1`, forks two distinct OS processes with independent `VkDevice` instances on the RX 7800 XT, and proves:

- `dma-buf` zero-copy sharing of 65,536 bytes (`4,096 / 4,096` bit-exact float32 `xyzi` points + metadata checksum) with only `117` bytes of serialized descriptor over the wire and `0` payload bytes copied;
- Cross-process GPU queue timeline semaphore roundtrip (`1 -> 2`);
- Endpoint metadata matcher accepting same-host matching GPU UUID and rejecting remote hosts (e.g. Jetson Orin HITL) or mismatched GPUs for CPU DDS fallback;
- P21 `retire_loan()` rejecting stale token lookups after consumer completion.
