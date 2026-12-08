"""Unit tests for zero-config official Isaac Sim content & automatic stage routing."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tomllib
from typing import Any


REPO = Path(__file__).resolve().parents[1]


def _load_usd_router() -> Any:
    spec = importlib.util.spec_from_file_location(
        "usd_rtx_router_unit", REPO / "compat/python/usd_rtx_router.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["usd_rtx_router_unit"] = mod
    spec.loader.exec_module(mod)
    return mod


class _FakeAttr:
    def __init__(self, val: Any) -> None:
        self._val = val

    def Get(self) -> Any:
        return self._val


class _FakePrim:
    def __init__(
        self,
        path: str,
        type_name: str = "Xform",
        attrs: dict[str, Any] | None = None,
        schemas: list[str] | None = None,
        active: bool = True,
    ) -> None:
        self._path = path
        self._type_name = type_name
        self._attrs = attrs or {}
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

    def HasRelationship(self, _name: str) -> bool:
        return False


class _FakeStage:
    def __init__(self, prims: list[_FakePrim]) -> None:
        self._prims = prims
        self._by_path = {p.GetPath(): p for p in prims}

    def Traverse(self) -> list[_FakePrim]:
        return list(self._prims)

    def GetPrimAtPath(self, path: str) -> _FakePrim | None:
        return self._by_path.get(path)


def test_official_content_browsers_and_autoroute_wired_in_kits() -> None:
    base = tomllib.loads((REPO / "compat/apps/isaac.radeon.compat.base.kit").read_text(encoding="utf-8"))
    assert "isaac.radeon.stage.autoroute" in base["dependencies"]

    full = tomllib.loads((REPO / "compat/apps/isaacsim.exp.full.kit").read_text(encoding="utf-8"))
    full_deps = full["dependencies"]
    for ext in (
        "isaacsim.examples.browser",
        "omni.kit.browser.asset",
        "omni.kit.browser.material",
        "omni.simready.explorer",
        "omni.kit.asset_converter",
        "omni.kit.tool.asset_importer",
        "omni.graph.window.action",
        "omni.graph.window.generic",
    ):
        assert ext in full_deps, f"Missing official content extension: {ext}"

    ext_toml = tomllib.loads(
        (REPO / "extensions/isaac.radeon.stage.autoroute/config/extension.toml").read_text(encoding="utf-8")
    )
    assert ext_toml["package"]["version"] == "0.1.0"
    assert "omni.usd" in ext_toml["dependencies"]


def test_autoroute_classifies_rtx_preserves_native_and_discovered_topics() -> None:
    mod = _load_usd_router()
    stage = _FakeStage(
        [
            _FakePrim("/World/Carter", "Xform", schemas=["PhysicsArticulationRootAPI"]),
            _FakePrim("/World/Carter/base_scan", "Xform"),
            _FakePrim("/World/Warehouse/DistantLight", "DistantLight"),
            _FakePrim("/World/Warehouse/CeilingLamp1", "RectLight"),
            _FakePrim("/World/Warehouse/CeilingLamp2", "RectLight"),
            _FakePrim(
                "/World/Graph/Clock",
                "OmniGraphNode",
                attrs={"node:type": "isaacsim.ros2.bridge.ROS2PublishClock"},
            ),
            _FakePrim(
                "/World/Graph/RunOnce",
                "OmniGraphNode",
                attrs={"node:type": "isaacsim.core.nodes.OgnIsaacRunOneSimulationFrame"},
            ),
            _FakePrim(
                "/World/Graph/Lidar",
                "OmniGraphNode",
                attrs={
                    "node:type": "isaacsim.ros2.bridge.ROS2RtxLidarHelper",
                    "inputs:topicName": "/front_2d_lidar/scan",
                    "inputs:frameId": "front_2d_lidar",
                    "inputs:type": "laser_scan",
                },
            ),
            _FakePrim(
                "/World/Graph/CamNamed",
                "OmniGraphNode",
                attrs={
                    "node:type": "isaacsim.ros2.bridge.ROS2CameraHelper",
                    "inputs:topicName": "/left/image_raw",
                    "inputs:type": "rgb",
                },
            ),
            _FakePrim(
                "/World/Graph/CamUnnamed",
                "OmniGraphNode",
                attrs={
                    "node:type": "isaacsim.ros2.bridge.ROS2CameraHelper",
                    "inputs:topicName": "",
                    "inputs:type": "rgb",
                },
            ),
        ]
    )

    routed = mod.route_stage_in_place(stage, disable_rtx_nodes=True, enable_shadows=False)
    rep = routed["report"]
    assert rep["recommended_topics"]["scan"] == "/front_2d_lidar/scan"
    # Unnamed fallback camera helper must not clobber explicit /left/image_raw topic.
    assert rep["recommended_topics"]["camera_rgb"] == "/left/image_raw"
    assert stage.GetPrimAtPath("/World/Graph/Clock").IsActive() is True
    assert stage.GetPrimAtPath("/World/Graph/RunOnce").IsActive() is True
    assert stage.GetPrimAtPath("/World/Graph/Lidar").IsActive() is False
    assert stage.GetPrimAtPath("/World/Graph/CamNamed").IsActive() is False


def test_sensor_compat_enabled_by_default_with_opt_out(tmp_path: Path) -> None:
    fake_isaac = tmp_path / "isaacsim"
    (fake_isaac / "kit").mkdir(parents=True)
    fake_kit = fake_isaac / "kit" / "kit"
    fake_kit.write_text("#!/usr/bin/env bash\necho SENSOR_COMPAT=$ISAAC_RADEON_SENSOR_COMPAT\n", encoding="utf-8")
    fake_kit.chmod(0o755)

    env = os.environ.copy()
    env.pop("ISAAC_RADEON_SENSOR_COMPAT", None)
    env["ISAAC_ROOT"] = str(fake_isaac)
    env["ISAAC_RADEON_DISABLE_ZLUDA"] = "1"
    env["ISAAC_RADEON_DISABLE_STORM_SHADOWS"] = "1"
    env["MESA_VK_DEVICE_SELECT"] = "1002:747e!"

    res_default = subprocess.run(
        [str(REPO / "isaac-sim.sh"), "--no-ros-env"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "SENSOR_COMPAT=1" in res_default.stdout

    env_off = env.copy()
    env_off["ISAAC_RADEON_SENSOR_COMPAT"] = "0"
    res_off = subprocess.run(
        [str(REPO / "isaac-sim.sh"), "--no-ros-env"],
        env=env_off,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "SENSOR_COMPAT=0" in res_off.stdout
