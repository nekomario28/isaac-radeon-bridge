#!/usr/bin/env bash
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
# Runs a live two-process ROS 2 Rolling rclcpp + pluginlib + AMD Radeon Vulkan
# dma-buf zero-copy PointCloud2 E2E benchmark vs standard CPU DDS PointCloud2
# on physical AMD Radeon hardware inside ros:rolling-ros-base Docker.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${ROS2_ROLLING_IMAGE:-ros:rolling-ros-base}"

command -v docker >/dev/null 2>&1 || {
  echo "docker not found on host" >&2
  exit 2
}
[[ -d /dev/dri ]] || {
  echo "/dev/dri not present; live Radeon GPU required for E2E zero-copy benchmark" >&2
  exit 2
}

docker run --rm \
  --device=/dev/dri \
  -e DEBIAN_FRONTEND=noninteractive \
  -e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-78}" \
  -v "$ROOT/ros2/packages:/ws/src/packages:ro" \
  -v "$ROOT/ros2/tools/ros2_rolling_zerocopy_bench.cpp:/tmp/ros2_rolling_zerocopy_bench.cpp:ro" \
  "$IMAGE" bash -lc '
set -e
apt-get update -qq
apt-get install -y -qq \
  libvulkan-dev \
  mesa-vulkan-drivers \
  python3-colcon-common-extensions \
  ros-rolling-pluginlib \
  ros-rolling-rclcpp \
  ros-rolling-rosidl-buffer \
  ros-rolling-rosidl-buffer-backend \
  ros-rolling-rosidl-buffer-backend-registry \
  ros-rolling-sensor-msgs \
  ros-rolling-std-msgs >/dev/null

source /opt/ros/rolling/setup.bash
cd /ws
colcon build --event-handlers status+ >/dev/null
source /ws/install/setup.bash

mkdir -p /tmp/bench_build
cat > /tmp/bench_build/CMakeLists.txt <<EOF
cmake_minimum_required(VERSION 3.16)
project(ros2_rolling_zerocopy_bench LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(rclcpp REQUIRED)
find_package(pluginlib REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(rosidl_buffer REQUIRED)
find_package(rosidl_buffer_backend REQUIRED)
find_package(vulkan_buffer REQUIRED)
find_package(vulkan_buffer_backend REQUIRED)
find_package(vulkan_buffer_backend_msgs REQUIRED)
find_package(Vulkan REQUIRED)
add_executable(ros2_rolling_zerocopy_bench /tmp/ros2_rolling_zerocopy_bench.cpp)
target_link_libraries(ros2_rolling_zerocopy_bench
  rclcpp::rclcpp
  pluginlib::pluginlib
  sensor_msgs::sensor_msgs__rosidl_typesupport_cpp
  std_msgs::std_msgs__rosidl_typesupport_cpp
  rosidl_buffer::rosidl_buffer
  rosidl_buffer_backend::rosidl_buffer_backend
  vulkan_buffer::vulkan_buffer
  vulkan_buffer_backend::vulkan_buffer_backend
  vulkan_buffer_backend_msgs::vulkan_buffer_backend_msgs__rosidl_typesupport_cpp
  Vulkan::Vulkan
)
EOF

cmake -S /tmp/bench_build -B /tmp/bench_build/out >/dev/null
cmake --build /tmp/bench_build/out -j"$(nproc)" >/dev/null
/tmp/bench_build/out/ros2_rolling_zerocopy_bench
'
