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

docker run --rm -i -v "$ROOT/ros2/packages:/ws/src/packages:ro" "$IMAGE" bash -s <<'DOCKER_EOF'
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
#include <cstdint>
#include <cstring>
#include <iostream>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>
#include "pluginlib/class_loader.hpp"
#include "rosidl_buffer_backend/buffer_backend.hpp"
#include "vulkan_buffer_backend/vulkan_buffer_backend.hpp"
#include "vulkan_buffer_backend_msgs/msg/vulkan_buffer_descriptor.hpp"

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

  constexpr std::size_t kPayloadBytes = 4096;
  std::vector<std::uint8_t> expected(kPayloadBytes);
  for (std::size_t i = 0; i < kPayloadBytes; ++i) {
    expected[i] = static_cast<std::uint8_t>((i * 37u + 0xA5u) & 0xFFu);
  }

  isaac_radeon::ros2::VulkanAttachment att;
  att.fds.point_fd = ::memfd_create("pt", MFD_CLOEXEC);
  att.fds.meta_fd = ::memfd_create("meta", MFD_CLOEXEC);
  att.fds.semaphore_fd = ::memfd_create("sem", MFD_CLOEXEC);
  assert(att.fds.point_fd >= 0 && att.fds.meta_fd >= 0 && att.fds.semaphore_fd >= 0);
  assert(::write(att.fds.point_fd, expected.data(), expected.size()) == static_cast<ssize_t>(expected.size()));
  att.bytes = kPayloadBytes;
  att.point_stride = 16;
  att.ray_count = 256;
  att.generation = 7;
  att.timeline_value = 3;
  isaac_radeon::ros2::VulkanBufferImpl<uint8_t> impl(std::move(att));

  // Remote peer MUST return nullptr so RMW falls back to CPU DDS.
  auto remote_desc = backend->create_descriptor_with_endpoint(&impl, remote_peer);
  assert(remote_desc == nullptr);

  // Local compatible peer MUST return a descriptor and roundtrip over SCM_RIGHTS.
  auto local_desc = backend->create_descriptor_with_endpoint(&impl, local_peer);
  assert(local_desc != nullptr);
  const auto * desc_msg =
    static_cast<const vulkan_buffer_backend_msgs::msg::VulkanBufferDescriptor *>(local_desc.get());
  assert(!desc_msg->token.empty());
  assert(!desc_msg->socket_namespace.empty());

  auto imported = backend->from_descriptor_with_endpoint(local_desc.get(), local_peer);
  assert(imported != nullptr);

  // True two-process fork() verification: child loads pluginlib backend independently,
  // resolves descriptor over AF_UNIX SCM_RIGHTS + SO_PEERCRED, and verifies byte-exact payload.
  int pipe_fd[2]{-1, -1};
  assert(::pipe(pipe_fd) == 0);
  pid_t pid = ::fork();
  assert(pid >= 0);
  if (pid == 0) {
    ::close(pipe_fd[1]);
    char buf[1024]{};
    ssize_t n = ::read(pipe_fd[0], buf, sizeof(buf) - 1);
    ::close(pipe_fd[0]);
    if (n <= 0) _exit(2);
    std::string line(buf, static_cast<std::size_t>(n));
    auto sep1 = line.find("|");
    auto sep2 = line.find("|", sep1 + 1);
    if (sep1 == std::string::npos || sep2 == std::string::npos) _exit(3);

    pluginlib::ClassLoader<rosidl::BufferBackend> child_loader("rosidl_buffer_backend", "rosidl::BufferBackend");
    auto child_backend = child_loader.createSharedInstance("vulkan_buffer_backend::VulkanBufferBackend");
    if (!child_backend) _exit(4);

    vulkan_buffer_backend_msgs::msg::VulkanBufferDescriptor rx{};
    rx.token = line.substr(0, sep1);
    rx.socket_namespace = line.substr(sep1 + 1, sep2 - sep1 - 1);
    rx.physical_device_uuid = line.substr(sep2 + 1);
    rx.bytes = kPayloadBytes;
    rx.point_stride = 16;
    rx.ray_count = 256;
    rx.generation = 7;
    rx.timeline_value = 3;

    auto child_imp = child_backend->from_descriptor_with_endpoint(&rx, local_peer);
    if (!child_imp) _exit(5);
    const auto * child_vk =
      static_cast<const isaac_radeon::ros2::VulkanBufferImpl<uint8_t> *>(child_imp.get());
    if (child_vk->attachment().fds.point_fd < 0 || child_vk->size() != kPayloadBytes) _exit(6);

    std::vector<std::uint8_t> actual(kPayloadBytes, 0);
    if (::pread(child_vk->attachment().fds.point_fd, actual.data(), actual.size(), 0) !=
        static_cast<ssize_t>(actual.size())) {
      _exit(7);
    }
    if (actual != expected) _exit(8);
    _exit(0);
  }
  ::close(pipe_fd[0]);
  std::string wire = desc_msg->token + "|" + desc_msg->socket_namespace + "|" + desc_msg->physical_device_uuid;
  assert(::write(pipe_fd[1], wire.data(), wire.size()) == static_cast<ssize_t>(wire.size()));
  ::close(pipe_fd[1]);
  int status = 0;
  assert(::waitpid(pid, &status, 0) == pid);
  assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
  std::cout << "ROS2_ROLLING_TWO_PROCESS_BUFFER_BACKEND_ROUNDTRIP=PASS\n";

  // P21 deferred retirement authority: retired loan token MUST be rejected.
  auto * concrete = dynamic_cast<isaac_radeon::ros2::VulkanBufferBackend *>(backend.get());
  assert(concrete != nullptr);
  assert(concrete->retire_loan(desc_msg->token) == true);
  assert(concrete->retire_loan(desc_msg->token) == false);
  auto stale = backend->from_descriptor_with_endpoint(local_desc.get(), local_peer);
  assert(stale == nullptr);
  std::cout << "ROS2_ROLLING_P21_RETIRE_LOAN_REJECTION=PASS\n";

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
  -I/opt/ros/rolling/include/rosidl_runtime_cpp \
  -I/opt/ros/rolling/include/rosidl_typesupport_interface \
  -I/opt/ros/rolling/include/rmw \
  -I/ws/install/vulkan_buffer_backend_msgs/include/vulkan_buffer_backend_msgs \
  -I/ws/install/vulkan_buffer/include \
  -I/ws/install/vulkan_buffer_backend/include \
  -L/opt/ros/rolling/lib -L/ws/install/vulkan_buffer_backend/lib \
  -Wl,-rpath,/opt/ros/rolling/lib:/ws/install/vulkan_buffer_backend/lib \
  -lvulkan_buffer_backend -lclass_loader -lament_index_cpp -lrcpputils -lrcutils -ltinyxml2 -lconsole_bridge \
  -o /tmp/verify_plugin
/tmp/verify_plugin
DOCKER_EOF
