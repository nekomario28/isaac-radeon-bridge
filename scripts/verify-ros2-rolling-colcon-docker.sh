#!/usr/bin/env bash
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
# Builds all 3 Phase 3 ROS 2 Colcon packages inside an official ros:rolling-ros-base
# container and verifies pluginlib discovery, endpoint negotiation, remote-peer CPU
# fallback (nullptr), and same-host SCM_RIGHTS descriptor roundtrip.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${ROS2_ROLLING_IMAGE:-ros:rolling-ros-base}"

command -v docker >/dev/null 2>&1 || {
  echo "docker not found on host" >&2
  exit 2
}

docker run --rm -v "$ROOT/ros2/packages:/ws/src/packages:ro" "$IMAGE" bash -lc '
set -e
apt-get update -qq
apt-get install -y -qq \
  python3-colcon-common-extensions \
  ros-rolling-pluginlib \
  ros-rolling-rosidl-buffer \
  ros-rolling-rosidl-buffer-backend \
  ros-rolling-rosidl-buffer-backend-registry >/dev/null
source /opt/ros/rolling/setup.bash
cd /ws
colcon build --event-handlers console_direct+
source /ws/install/setup.bash

cat > /tmp/verify_plugin.cpp <<EOF
#include <cassert>
#include <iostream>
#include <sys/mman.h>
#include <unistd.h>
#include "pluginlib/class_loader.hpp"
#include "rosidl_buffer_backend/buffer_backend.hpp"
#include "vulkan_buffer_backend/vulkan_buffer_backend.hpp"

int main() {
  pluginlib::ClassLoader<rosidl::BufferBackend> loader("rosidl_buffer_backend", "rosidl::BufferBackend");
  auto classes = loader.getDeclaredClasses();
  bool found = false;
  for (const auto & c : classes) {
    std::cout << "DISCOVERED_PLUGIN=" << c << "\n";
    if (c == "vulkan_buffer_backend::VulkanBufferBackend") found = true;
  }
  assert(found);

  auto backend = loader.createSharedInstance("vulkan_buffer_backend::VulkanBufferBackend");
  assert(backend != nullptr);
  assert(backend->get_backend_type() == "vulkan-radeon");
  assert(backend->get_descriptor_type_support() != nullptr);
  assert(backend->create_empty_descriptor() != nullptr);

  rmw_topic_endpoint_info_t local_peer{};
  local_peer.endpoint_gid[0] = 0xAA;
  rmw_topic_endpoint_info_t remote_peer{};
  remote_peer.endpoint_gid[0] = 0xBB;

  std::unordered_map<std::string, std::string> local_backends{
    {"vulkan-radeon", backend->get_backend_metadata()}};
  std::unordered_map<std::string, std::string> remote_backends{
    {"vulkan-radeon", "transport=scm-rights;memory=dma-buf;sync=opaque-fd-timeline;host=remote-jetson-orin;uuid=deadbeef;version=1"}};

  auto [local_ok, g1] = backend->on_discovering_endpoint(local_peer, {}, local_backends);
  auto [remote_ok, g2] = backend->on_discovering_endpoint(remote_peer, {}, remote_backends);
  (void)g1;
  (void)g2;
  assert(local_ok == true);
  assert(remote_ok == false);

  isaac_radeon::ros2::VulkanAttachment att;
  att.fds.point_fd = ::memfd_create("pt", MFD_CLOEXEC);
  att.fds.meta_fd = ::memfd_create("meta", MFD_CLOEXEC);
  att.fds.semaphore_fd = ::memfd_create("sem", MFD_CLOEXEC);
  att.bytes = 4096;
  att.point_stride = 16;
  att.ray_count = 256;
  att.generation = 1;
  att.timeline_value = 1;
  isaac_radeon::ros2::VulkanBufferImpl<uint8_t> impl(std::move(att));

  // Remote peer MUST return nullptr so RMW falls back to CPU DDS.
  auto remote_desc = backend->create_descriptor_with_endpoint(&impl, remote_peer);
  assert(remote_desc == nullptr);

  // Local compatible peer MUST return a descriptor and roundtrip over SCM_RIGHTS.
  auto local_desc = backend->create_descriptor_with_endpoint(&impl, local_peer);
  assert(local_desc != nullptr);
  auto imported = backend->from_descriptor_with_endpoint(local_desc.get(), local_peer);
  assert(imported != nullptr);

  std::cout << "BACKEND_TYPE=" << backend->get_backend_type() << "\n";
  std::cout << "BACKEND_METADATA=" << backend->get_backend_metadata() << "\n";
  std::cout << "ROS2_ROLLING_COLCON_PLUGINLIB_ROUNDTRIP=PASS\n";
  return 0;
}
EOF

g++ -std=c++20 /tmp/verify_plugin.cpp \
  -I/opt/ros/rolling/include/pluginlib \
  -I/opt/ros/rolling/include/class_loader \
  -I/opt/ros/rolling/include/rcpputils \
  -I/opt/ros/rolling/include/rcutils \
  -I/opt/ros/rolling/include/ament_index_cpp \
  -I/opt/ros/rolling/include/rosidl_buffer \
  -I/opt/ros/rolling/include/rosidl_buffer_backend \
  -I/opt/ros/rolling/include/rosidl_runtime_c \
  -I/opt/ros/rolling/include/rosidl_typesupport_interface \
  -I/opt/ros/rolling/include/rmw \
  -I/ws/install/vulkan_buffer/include \
  -I/ws/install/vulkan_buffer_backend/include \
  -L/opt/ros/rolling/lib -L/ws/install/vulkan_buffer_backend/lib \
  -Wl,-rpath,/opt/ros/rolling/lib:/ws/install/vulkan_buffer_backend/lib \
  -lvulkan_buffer_backend -lclass_loader -lament_index_cpp -lrcpputils -lrcutils -ltinyxml2 -lconsole_bridge \
  -o /tmp/verify_plugin
/tmp/verify_plugin
'
