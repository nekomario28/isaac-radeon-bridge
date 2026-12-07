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

## Intended package split

When a ROS Rolling/Lyrical build workspace is available, split this prototype into:

- `vulkan_buffer_backend_msgs`: descriptor message;
- `vulkan_buffer`: Vulkan allocation/import + Unix FD rendezvous library;
- `vulkan_buffer_backend`: `rosidl::BufferBackend` pluginlib plugin;
- optional point-cloud/tensor conversion helpers.

The upstream `ros2/rosidl_buffer_backends` CUDA backend is the structural reference. No CUDA source is copied.

## Gate boundary

P20 hardware GREEN requires the native Vulkan FD import/export test. Full ROS inter-process publish/subscribe is not silently counted as done until this prototype is built against a current ROS 2 workspace and an RMW buffer-aware pub/sub test passes.
