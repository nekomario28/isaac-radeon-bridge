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


def test_experimental_rtx_lidar_alias_and_docker_overlay() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO / "compat/python")
    env["ISAAC_RADEON_SENSOR_COMPAT"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    code = (
        "import types, sys; "
        "pkg = types.ModuleType('isaacsim'); pkg.__path__ = []; sys.modules['isaacsim'] = pkg; "
        "spkg = types.ModuleType('isaacsim.sensors'); spkg.__path__ = []; sys.modules['isaacsim.sensors'] = spkg; "
        "epkg = types.ModuleType('isaacsim.sensors.experimental'); epkg.__path__ = []; sys.modules['isaacsim.sensors.experimental'] = epkg; "
        "from isaacsim.sensors.experimental.rtx import Lidar; "
        "lid = Lidar.create('/World/Robot/lds', config='RPLIDAR_S2E', tick_rate=5.0); "
        "assert lid.paths == ['/World/Robot/lds']; "
        "print('EXP_LIDAR_OK')"
    )
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert "EXP_LIDAR_OK" in res.stdout

    overlay = (REPO / "docker/Dockerfile.isaac-radeon-overlay").read_text(encoding="utf-8")
    assert "ARG BASE_IMAGE=ubuntu:24.04" in overlay
    assert "mesa-vulkan-drivers" in overlay
    assert "hip-runtime-amd" in overlay
    assert "install-official-compat.sh --install-in-isaac --isaac-root /isaac-sim" in overlay

    compose = (REPO / "docker/compose.yml").read_text(encoding="utf-8")
    assert "isaac-radeon-overlay:" in compose
    assert "/dev/kfd:/dev/kfd" in compose
    assert "/dev/dri:/dev/dri" in compose


def test_pip_isaacsim_auto_detection_and_prebuilt_dry_run(tmp_path: Path) -> None:
    # Simulate a `pip install isaacsim` virtualenv layout with no standalone ~/isaacsim.
    fake_venv = tmp_path / "venv"
    site_pkg = fake_venv / "lib" / "python3.12" / "site-packages" / "isaacsim"
    (site_pkg / "exts").mkdir(parents=True)
    (site_pkg / "extscache").mkdir(parents=True)
    (site_pkg / "__init__.py").write_text("", encoding="utf-8")

    fake_py = fake_venv / "bin" / "python"
    fake_py.parent.mkdir(parents=True)
    fake_py.write_text(
        f"#!/usr/bin/env bash\n"
        f"PYTHONPATH='{fake_venv / 'lib/python3.12/site-packages'}' exec '{sys.executable}' \"$@\"\n",
        encoding="utf-8",
    )
    fake_py.chmod(0o755)

    env = os.environ.copy()
    env.pop("ISAAC_ROOT", None)
    env.pop("ISAAC", None)
    env.pop("ISAAC_PATH", None)
    env.pop("PYTHONEXE", None)
    env["VIRTUAL_ENV"] = str(fake_venv)
    env["HOME"] = str(tmp_path / "empty_home")
    (tmp_path / "empty_home").mkdir()

    res = subprocess.run(
        [
            "bash",
            "-c",
            f'source "{REPO}/scripts/radeon-compat-env.sh" && '
            f'r="$(isaac_radeon_detect_pip_isaac_root)" && '
            f'printf "ROOT=%s\\n" "$r"',
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert f"ROOT={site_pkg.resolve()}" in res.stdout

    # Verify prebuilt downloader dry-run succeeds cleanly with a custom URL.
    res_pre = subprocess.run(
        [
            str(REPO / "scripts/install-prebuilt-bundle.sh"),
            "--dry-run",
            "--url",
            "https://example.invalid/isaac-radeon-prebuilt.tar.gz",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "PREBUILT_URL=https://example.invalid/isaac-radeon-prebuilt.tar.gz" in res_pre.stdout
