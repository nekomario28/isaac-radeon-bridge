"""Tests for Phase 3 Vulkan zero-copy ROS 2 packages, Nav2/MoveIt2 presets, and MCAP v0 writer."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET


REPO = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_phase3_colcon_packages_structure_and_xml() -> None:
    pkgs = {
        "vulkan_buffer_backend_msgs": ["package.xml", "CMakeLists.txt", "msg/VulkanBufferDescriptor.msg"],
        "vulkan_buffer": [
            "package.xml",
            "CMakeLists.txt",
            "include/vulkan_buffer/rendezvous.hpp",
            "src/rendezvous.cpp",
        ],
        "vulkan_buffer_backend": [
            "package.xml",
            "CMakeLists.txt",
            "vulkan_buffer_backend_plugins.xml",
            "include/vulkan_buffer_backend/vulkan_buffer_backend.hpp",
            "src/vulkan_buffer_backend.cpp",
        ],
    }
    for pkg, rels in pkgs.items():
        pkg_dir = REPO / "ros2" / "packages" / pkg
        for rel in rels:
            assert (pkg_dir / rel).is_file(), f"Missing {pkg}/{rel}"
        tree = ET.parse(pkg_dir / "package.xml")
        root = tree.getroot()
        assert root.findtext("name") == pkg
        assert root.findtext("license") == "Apache-2.0"

    plugin_tree = ET.parse(REPO / "ros2" / "packages" / "vulkan_buffer_backend" / "vulkan_buffer_backend_plugins.xml")
    cls_elem = plugin_tree.getroot().find(".//class")
    assert cls_elem is not None
    assert cls_elem.attrib["type"] == "isaac_radeon::ros2::VulkanBufferBackend"
    assert cls_elem.attrib["base_class_type"] == "rosidl::BufferBackend"

    msg_text = (
        REPO / "ros2" / "packages" / "vulkan_buffer_backend_msgs" / "msg" / "VulkanBufferDescriptor.msg"
    ).read_text(encoding="utf-8")
    assert "string token" in msg_text
    assert "string socket_namespace" in msg_text
    assert "string physical_device_uuid" in msg_text
    assert "int32 fd" not in msg_text


def test_vulkan_buffer_rendezvous_cpp_roundtrip(tmp_path: Path) -> None:
    harness = tmp_path / "test_rendezvous.cpp"
    binary = tmp_path / "test_rendezvous"
    harness.write_text(
        r"""
#define _GNU_SOURCE
#include <cassert>
#include <cstring>
#include <string>
#include <unistd.h>
#include <sys/mman.h>
#include "vulkan_buffer/rendezvous.hpp"

int main() {
  using namespace isaac_radeon::vulkan_buffer;
  const std::string host = local_machine_host_id();
  const std::string uuid = "00000000030000000000000000000000";
  const std::string local_meta = format_backend_metadata(uuid, host, "dma-buf");
  assert(endpoint_metadata_compatible(uuid, host, local_meta));
  assert(!endpoint_metadata_compatible(uuid, host, format_backend_metadata(uuid, "other-host", "dma-buf")));
  assert(!endpoint_metadata_compatible(uuid, host, format_backend_metadata("deadbeef", host, "dma-buf")));

  int fd1 = ::memfd_create("pt", MFD_CLOEXEC);
  int fd2 = ::memfd_create("meta", MFD_CLOEXEC);
  int fd3 = ::memfd_create("sem", MFD_CLOEXEC);
  assert(fd1 >= 0 && fd2 >= 0 && fd3 >= 0);
  const char * payload = "RADEON_ZERO_COPY_OK";
  assert(::write(fd1, payload, std::strlen(payload)) == static_cast<ssize_t>(std::strlen(payload)));

  const std::string sock = "@isaac_radeon_unit_test_" + std::to_string(::getpid());
  RendezvousServer srv(sock);
  assert(srv.start());
  auto desc = srv.register_loan({fd1, fd2, fd3}, 65536, 16, 4096, 0, 7, 1, uuid);
  assert(desc.has_value());

  ExportedFds got{};
  std::string err;
  assert(resolve_loan_fds(desc->socket_namespace, desc->token, got, &err));
  assert(got.point_fd >= 0 && got.meta_fd >= 0 && got.semaphore_fd >= 0);

  char buf[64]{};
  assert(::pread(got.point_fd, buf, sizeof(buf) - 1, 0) == static_cast<ssize_t>(std::strlen(payload)));
  assert(std::strcmp(buf, payload) == 0);
  close_fds(got);

  assert(srv.retire_loan(desc->token));
  ExportedFds stale{};
  assert(!resolve_loan_fds(desc->socket_namespace, desc->token, stale, &err));
  srv.stop();

  ::close(fd1);
  ::close(fd2);
  ::close(fd3);
  return 0;
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            f"-I{REPO / 'ros2/packages/vulkan_buffer/include'}",
            str(harness),
            str(REPO / "ros2/packages/vulkan_buffer/src/rendezvous.cpp"),
            "-lpthread",
            "-o",
            str(binary),
        ],
        check=True,
    )
    subprocess.run([str(binary)], check=True)


def test_nav2_and_moveit2_launch_presets() -> None:
    nav2_mod = _load_module("nav2_launch_mod", REPO / "ros2/launch/nav2_radeon_bridge.launch.py")
    nav2_plan = nav2_mod.describe_launch_plan()
    assert nav2_plan["use_sim_time_default"] is True
    assert Path(nav2_plan["bridge_config"]).is_file()
    assert Path(nav2_plan["perception_node"]).is_file()
    assert "/scan" in nav2_plan["expected_topics"]
    assert "/detections_2d" in nav2_plan["expected_topics"]

    moveit_mod = _load_module("moveit2_launch_mod", REPO / "ros2/launch/moveit2_radeon_bridge.launch.py")
    moveit_plan = moveit_mod.describe_launch_plan()
    assert moveit_plan["use_sim_time_default"] is True
    assert Path(moveit_plan["bridge_script"]).is_file()
    assert moveit_plan["default_action_name"] == "/arm_controller/follow_joint_trajectory"
    assert "/joint_states" in moveit_plan["expected_topics"]


def test_follow_joint_trajectory_executor() -> None:
    mod = _load_module("fjt_bridge_mod", REPO / "ros2/nodes/follow_joint_trajectory_bridge.py")
    ex = mod.TrajectoryExecutor(default_tolerance_rad=0.05)
    wps = [
        mod.TrajectoryWaypoint(0.0, (0.0, 0.0)),
        mod.TrajectoryWaypoint(2.0, (1.0, -2.0)),
    ]
    ex.start(["j1", "j2"], wps, now_s=10.0)

    mid = ex.sample(now_s=11.0, actual_positions={"j1": 0.49, "j2": -0.99})
    assert mid is not None
    assert abs(mid["desired_positions"][0] - 0.5) < 1e-6
    assert abs(mid["desired_positions"][1] - (-1.0)) < 1e-6
    assert mid["done"] is False

    end = ex.sample(now_s=12.0, actual_positions={"j1": 1.0, "j2": -2.0})
    assert end is not None
    assert end["done"] is True
    assert end["within_tolerance"] is True
    assert ex.sample(now_s=12.5) is None

    # Cancellation stops active trajectory cleanly.
    ex.start(["j1", "j2"], wps, now_s=20.0)
    ex.cancel()
    assert ex.sample(now_s=20.5) is None


def test_native_mcap_v0_writer_in_dataset_recorder(tmp_path: Path) -> None:
    mod = _load_module("recorder_mcap_mod", REPO / "ros2/tools/radeon_dataset_recorder.py")
    writer = mod.EpisodeDatasetWriter(tmp_path / "ds", task_name="mcap_test", fps=20.0, write_mcap=True)
    for i in range(6):
        writer.add_step(
            timestamp_s=1.0 + 0.05 * i,
            observation_state=[0.1 * i, 0.0, 0.25, 0.0, 0.0, 0.0, 1.0, 0.5, 0.0],
            action=[0.5, 0.0, 0.1],
            imu_accel_gyro=[0.0, 0.0, 9.81, 0.0, 0.0, 0.1],
        )
    ep_meta = writer.finish_episode()
    assert ep_meta["mcap_file"] == "mcap/episode_000000.mcap"
    mcap_path = tmp_path / "ds" / ep_meta["mcap_file"]
    assert mcap_path.is_file()

    summary = mod.inspect_mcap_file(mcap_path)
    assert summary["valid_magic"] is True
    assert summary["has_data_end"] is True
    assert summary["has_statistics"] is True
    assert summary["has_footer"] is True
    assert summary["topics"] == ["/cmd_vel", "/imu/data", "/odom"]
    assert summary["message_count"] == 18  # 6 steps * 3 channels
