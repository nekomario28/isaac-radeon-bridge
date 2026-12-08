"""Unit tests for v0.4.0 seamless USD routing, CLI, ROS 2 sidecar, and user desktop/fish install."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from typing import Any


REPO = Path(__file__).resolve().parents[1]


def _load_usd_router() -> Any:
    spec = importlib.util.spec_from_file_location(
        "usd_rtx_router_test", REPO / "compat/python/usd_rtx_router.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["usd_rtx_router_test"] = mod
    spec.loader.exec_module(mod)
    return mod


class _FakeAttr:
    def __init__(self, val: Any) -> None:
        self._val = val

    def Get(self) -> Any:
        return self._val


class _FakeRel:
    def __init__(self, targets: list[str]) -> None:
        self._targets = targets

    def GetTargets(self) -> list[str]:
        return list(self._targets)


class _FakePrim:
    def __init__(
        self,
        path: str,
        type_name: str = "Xform",
        attrs: dict[str, Any] | None = None,
        rels: dict[str, list[str]] | None = None,
        schemas: list[str] | None = None,
        active: bool = True,
    ) -> None:
        self._path = path
        self._type_name = type_name
        self._attrs = attrs or {}
        self._rels = rels or {}
        self._schemas = schemas or []
        self._active = active

    def IsActive(self) -> bool:
        return self._active

    def IsValid(self) -> bool:
        return True

    def SetActive(self, val: bool) -> None:
        self._active = bool(val)

    def GetPath(self) -> str:
        return self._path

    def GetName(self) -> str:
        return self._path.rsplit("/", 1)[-1]

    def GetTypeName(self) -> str:
        return self._type_name

    def GetAppliedSchemas(self) -> list[str]:
        return list(self._schemas)

    def HasAttribute(self, name: str) -> bool:
        return name in self._attrs

    def GetAttribute(self, name: str) -> _FakeAttr:
        return _FakeAttr(self._attrs[name])

    def HasRelationship(self, name: str) -> bool:
        return name in self._rels

    def GetRelationship(self, name: str) -> _FakeRel:
        return _FakeRel(self._rels[name])


class _FakeStage:
    def __init__(self, prims: list[_FakePrim]) -> None:
        self._prims = prims
        self._by_path = {p.GetPath(): p for p in prims}

    def Traverse(self) -> list[_FakePrim]:
        return list(self._prims)

    def GetPrimAtPath(self, path: str) -> _FakePrim | None:
        return self._by_path.get(path)


def test_classify_og_node_type() -> None:
    mod = _load_usd_router()
    assert mod.classify_og_node_type("isaacsim.ros2.bridge.ROS2RtxLidarHelper") == ("rtx", "rtx_lidar")
    assert mod.classify_og_node_type("isaacsim.ros2.bridge.ROS2CameraHelper") == ("rtx", "rtx_camera")
    assert mod.classify_og_node_type("isaacsim.core.nodes.IsaacCreateRenderProduct") == (
        "rtx",
        "rtx_render_product",
    )
    assert mod.classify_og_node_type("isaacsim.ros2.bridge.ROS2PublishClock") == ("native_ros2", "native")
    assert mod.classify_og_node_type("isaacsim.ros2.bridge.ROS2SubscribeTwist") == ("native_ros2", "native")
    assert mod.classify_og_node_type("omni.graph.action.OnPlaybackTick") == ("other", "other")


def test_usd_router_inspect_yaml_and_route_in_place() -> None:
    mod = _load_usd_router()
    stage = _FakeStage(
        [
            _FakePrim("/World/Robot", "Xform", schemas=["PhysicsArticulationRootAPI"]),
            _FakePrim("/World/Robot/wheel_left_joint", "PhysicsRevoluteJoint"),
            _FakePrim("/World/Robot/base_scan", "Xform"),
            _FakePrim("/World/Robot/rgb_cam", "Camera"),
            _FakePrim("/World/SunLight", "DistantLight"),
            _FakePrim(
                "/World/Graph/Clock",
                "OmniGraphNode",
                attrs={"node:type": "isaacsim.ros2.bridge.ROS2PublishClock"},
            ),
            _FakePrim(
                "/World/Graph/Twist",
                "OmniGraphNode",
                attrs={"node:type": "isaacsim.ros2.bridge.ROS2SubscribeTwist"},
            ),
            _FakePrim(
                "/World/Graph/RenderProduct",
                "OmniGraphNode",
                attrs={"node:type": "isaacsim.core.nodes.IsaacCreateRenderProduct"},
            ),
            _FakePrim(
                "/World/Graph/Lidar",
                "OmniGraphNode",
                attrs={
                    "node:type": "isaacsim.ros2.bridge.ROS2RtxLidarHelper",
                    "inputs:topicName": "scan",
                    "inputs:frameId": "lidar_frame",
                    "inputs:type": "laser_scan",
                },
            ),
            _FakePrim(
                "/World/Graph/RgbCam",
                "OmniGraphNode",
                attrs={
                    "node:type": "isaacsim.ros2.bridge.ROS2CameraHelper",
                    "inputs:topicName": "/camera/color/image_raw",
                    "inputs:frameId": "camera_optical_frame",
                    "inputs:type": "rgb",
                },
            ),
        ]
    )

    report = mod.inspect_stage(stage, source_path="/tmp/demo.usd")
    data = report.to_dict()
    assert data["needs_rtx_routing"] is True
    assert data["articulation_roots"] == ["/World/Robot"]
    assert data["joint_count"] == 1
    assert data["cameras"] == ["/World/Robot/rgb_cam"]
    assert len(data["native_ros2_nodes"]) == 2
    assert len(data["rtx_nodes"]) == 3
    assert data["recommended_base_prim"] == "/World/Robot"
    assert data["recommended_lidar_prim"] == "/World/Robot/base_scan"
    assert data["recommended_topics"]["scan"] == "/scan"
    assert data["recommended_topics"]["camera_rgb"] == "/camera/color/image_raw"
    assert data["recommended_frames"]["lidar_frame"] == "lidar_frame"

    yaml_text = mod.build_bridge_config_yaml(report)
    assert 'base_prim: "/World/Robot"' in yaml_text
    assert 'lidar_prim: "/World/Robot/base_scan"' in yaml_text
    assert 'scan: "/scan"' in yaml_text
    assert 'camera_rgb: "/camera/color/image_raw"' in yaml_text

    routed = mod.route_stage_in_place(stage, disable_rtx_nodes=True, enable_shadows=False)
    assert len(routed["disabled_rtx_nodes"]) == 3
    assert stage.GetPrimAtPath("/World/Graph/Clock").IsActive() is True
    assert stage.GetPrimAtPath("/World/Graph/Twist").IsActive() is True
    assert stage.GetPrimAtPath("/World/Graph/Lidar").IsActive() is False
    assert stage.GetPrimAtPath("/World/Graph/RgbCam").IsActive() is False
    assert stage.GetPrimAtPath("/World/Graph/RenderProduct").IsActive() is False


def test_isaac_sim_sh_seamless_open_urdf_and_sensor_compat_flags(tmp_path: Path) -> None:
    fake_isaac = tmp_path / "isaacsim"
    (fake_isaac / "kit").mkdir(parents=True)
    fake_kit = fake_isaac / "kit" / "kit"
    fake_kit.write_text(
        "#!/usr/bin/env bash\n"
        "echo ENV_OPEN=$ISAAC_RADEON_OPEN_USD\n"
        "echo ENV_URDF=$ISAAC_RADEON_IMPORT_URDF\n"
        "echo ENV_ROS2=$ISAAC_RADEON_SEAMLESS_ROS2\n"
        "echo ENV_SENSOR=$ISAAC_RADEON_SENSOR_COMPAT\n"
        "printf 'ARG:%s\\n' \"$@\"\n",
        encoding="utf-8",
    )
    fake_kit.chmod(0o755)

    env = os.environ.copy()
    env["ISAAC_ROOT"] = str(fake_isaac)
    env["ISAAC_RADEON_DISABLE_ZLUDA"] = "1"
    env["ISAAC_RADEON_DISABLE_STORM_SHADOWS"] = "1"
    env["MESA_VK_DEVICE_SELECT"] = "1002:747e!"

    res_open = subprocess.run(
        [
            str(REPO / "isaac-sim.sh"),
            "--no-ros-env",
            "--open",
            "/tmp/scene.usd",
            "--ros2-bridge",
            "--sensor-compat",
            "--headless",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    out_open = res_open.stdout
    assert "ENV_OPEN=/tmp/scene.usd" in out_open
    assert "ENV_ROS2=1" in out_open
    assert "ENV_SENSOR=1" in out_open
    assert f"ARG:{REPO / 'scripts/isaac-sim-seamless-open.py'}" in out_open
    assert "ARG:--no-window" in out_open
    # Bridge extension must be enabled by seamless script AFTER setting ISAAC_RADEON_ROS2_CONFIG.
    assert "ARG:isaac.radeon.ros2.cpu" not in out_open

    res_urdf = subprocess.run(
        [str(REPO / "isaac-sim.sh"), "--no-ros-env", "--urdf", "/tmp/bot.urdf"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ENV_URDF=/tmp/bot.urdf" in res_urdf.stdout


def test_run_ros2_sidecar_dry_run(tmp_path: Path) -> None:
    ws = tmp_path / "ros_ws"
    ws.mkdir()
    res = subprocess.run(
        [
            str(REPO / "scripts/run-ros2-sidecar.sh"),
            "--distro",
            "humble",
            "--domain",
            "31",
            "--ws",
            str(ws),
            "--build",
            "--no-gui",
            "--dry-run",
            "--",
            "ros2",
            "topic",
            "list",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    line = res.stdout.strip()
    assert line.startswith("ROS2_SIDECAR_DRY_RUN=docker run --rm --network host --ipc host")
    assert "ROS_DISTRO=humble" in line
    assert "ROS_DOMAIN_ID=31" in line
    assert "osrf/ros:humble-desktop" in line
    assert "colcon" in line
    assert "/dev/dri" not in line


def test_isaac_radeon_cli_version_and_help() -> None:
    ver = (REPO / "VERSION").read_text(encoding="utf-8").strip()
    res_ver = subprocess.run(
        [str(REPO / "scripts/isaac-radeon-cli.sh"), "version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert res_ver.stdout.strip() == ver

    res_help = subprocess.run(
        [str(REPO / "scripts/isaac-radeon-cli.sh"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    for subcmd in ("open", "urdf", "inspect-usd", "route-usd", "ros2-sidecar", "lab", "doctor"):
        assert subcmd in res_help.stdout


def test_install_all_user_desktop_and_fish_roundtrip(tmp_path: Path) -> None:
    fake_isaac = tmp_path / "isaacsim"
    (fake_isaac / "kit").mkdir(parents=True)
    fake_kit = fake_isaac / "kit" / "kit"
    fake_kit.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    fake_kit.chmod(0o755)

    fake_bin = tmp_path / "bin"
    fake_data = tmp_path / "share"
    fake_cfg = tmp_path / "config"
    env = os.environ.copy()
    env["XDG_BIN_HOME"] = str(fake_bin)
    env["XDG_DATA_HOME"] = str(fake_data)
    env["XDG_CONFIG_HOME"] = str(fake_cfg)

    installer = str(REPO / "scripts/install-official-compat.sh")
    subprocess.run(
        [installer, "--install-all-user", "--isaac-root", str(fake_isaac)],
        env=env,
        check=True,
    )

    assert (fake_bin / "isaac-radeon").is_symlink()
    assert (fake_bin / "isaac-sim").is_symlink()
    assert (fake_bin / "isaac-python").is_symlink()
    desktop = fake_data / "applications" / "isaac-sim-radeon.desktop"
    assert desktop.is_file()
    assert "Desktop Action newton" in desktop.read_text(encoding="utf-8")
    fish = fake_cfg / "fish" / "completions" / "isaac-radeon.fish"
    assert fish.is_file()
    assert "complete -c isaac-radeon" in fish.read_text(encoding="utf-8")

    subprocess.run(
        [installer, "--uninstall", "--isaac-root", str(fake_isaac)],
        env=env,
        check=True,
    )
    assert not (fake_bin / "isaac-radeon").exists()
    assert not (fake_bin / "isaac-sim").exists()
    assert not desktop.exists()
    assert not fish.exists()
