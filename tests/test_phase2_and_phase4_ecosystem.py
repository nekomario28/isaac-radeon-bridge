from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import struct
import sys
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_phase2_stereo_camera_info_and_hitl_configs() -> None:
    p1 = _load("phase1_bridge_p2", "extensions/isaac.radeon.ros2.cpu/isaac_radeon_ros2_cpu/phase1_bridge.py")
    cfg = p1.load_bridge_config(ROOT / "ros2" / "configs" / "isaac_ros_hitl_bridge.yaml", environ={})
    assert cfg.stereo_width == 320
    assert cfg.stereo_height == 180
    assert abs(cfg.stereo_baseline_m - 0.12) < 1e-9
    assert cfg.topic("stereo_left_image") == "/left/image_raw"
    assert cfg.topic("stereo_right_image") == "/right/image_raw"

    left, right = p1.stereo_camera_info_pair(320, 180, 90.0, 0.12)
    fx = left["k"][0]
    assert abs(fx - 160.0) < 1e-6
    assert abs(left["p"][3]) < 1e-9
    assert abs(right["p"][3] - (-fx * 0.12)) < 1e-6

    # Validate DDS XML templates parse cleanly.
    for xml_rel in ("ros2/dds/fastdds_hitl_unicast.xml", "ros2/dds/cyclonedds_hitl.xml"):
        ET.parse(ROOT / xml_rel)


def test_phase2_radeon_perception_clustering_and_projection() -> None:
    perc = _load("radeon_perception_node_test", "ros2/nodes/radeon_perception_node.py")
    # Build two distinct 3D obstacle point clusters in front of sensor (+X forward).
    raw = bytearray()
    pts = []
    for dx in (-0.1, 0.0, 0.1):
        for dy in (-0.1, 0.0, 0.1):
            for dz in (0.0, 0.3):
                pts.append((3.0 + dx, 0.8 + dy, 0.2 + dz))
                pts.append((5.0 + dx, -1.2 + dy, 0.4 + dz))
    for x, y, z in pts:
        raw.extend(struct.pack("<ffff", x, y, z, 1.0))

    unpacked = perc.unpack_pointcloud2_xyz(bytes(raw), point_step=16, width=len(pts))
    assert len(unpacked) == len(pts)

    boxes = perc.cluster_pointcloud_obstacles(unpacked, voxel_size_m=0.5, min_points_per_cluster=8)
    assert len(boxes) == 2
    for b in boxes:
        proj = perc.project_obstacle_to_2d_bbox(b, width=320, height=180, hfov_deg=90.0)
        assert proj is not None
        u, v, w_px, h_px = proj
        assert 0.0 <= u <= 320.0 and 0.0 <= v <= 180.0
        assert w_px >= 4.0 and h_px >= 4.0


def test_phase4_lerobot_dataset_writer_and_foxglove_layout(tmp_path: Path) -> None:
    rec = _load("radeon_dataset_recorder_test", "ros2/tools/radeon_dataset_recorder.py")
    writer = rec.EpisodeDatasetWriter(tmp_path / "ds", task_name="nav_demo", fps=20.0)
    rgb_bytes = bytes([120] * (8 * 6 * 3))
    for i in range(5):
        writer.add_step(
            timestamp_s=i * 0.05,
            observation_state=[float(i) * 0.1, 0.0, 0.3, 0.0, 0.0, 0.0, 1.0, 0.5, 0.0],
            action=[0.5, 0.0, 0.0],
            imu_accel_gyro=[0.0, 0.0, 9.81, 0.0, 0.0, 0.0],
            image_hwc=(6, 8, 3, rgb_bytes),
        )
    meta = writer.finish_episode()
    assert meta["episode_index"] == 0
    assert meta["length"] == 5
    assert meta["rgb_frame_count"] == 5

    info = json.loads((tmp_path / "ds" / "meta" / "info.json").read_text(encoding="utf-8"))
    assert info["total_episodes"] == 1
    assert info["total_frames"] == 5
    npz = np.load(tmp_path / "ds" / "data" / "episode_000000.npz")
    assert npz["observation_state"].shape == (5, 9)
    assert npz["action"].shape == (5, 3)
    assert npz["observation_imu"].shape == (5, 6)
    assert (tmp_path / "ds" / "frames" / "episode_000000" / "rgb_000000.png").is_file()

    # Validate Foxglove Studio layout JSON references our Phase 1/2 topics.
    layout = json.loads((ROOT / "ros2" / "foxglove" / "isaac_radeon_bridge_layout.json").read_text(encoding="utf-8"))
    cfg_by_id = layout["configById"]
    assert "/points" in cfg_by_id["3D!isaac_radeon_scene"]["topics"]
    assert "/scan" in cfg_by_id["3D!isaac_radeon_scene"]["topics"]
    assert cfg_by_id["Image!stereo_left"]["imageMode"]["imageTopic"] == "/left/image_raw"
