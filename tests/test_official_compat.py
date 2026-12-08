"""Unit tests for 100% official Isaac Sim CLI & experience compatibility on AMD Radeon."""

from __future__ import annotations

import os
from pathlib import Path
import stat
import subprocess
import tomllib


REPO = Path(__file__).resolve().parents[1]

COMPAT_KITS = [
    "compat/apps/isaac.radeon.compat.base.kit",
    "compat/apps/isaacsim.exp.base.kit",
    "compat/apps/isaacsim.exp.base.python.kit",
    "compat/apps/omni.isaac.sim.python.kit",
    "compat/apps/isaacsim.exp.full.kit",
    "compat/apps/isaacsim.exp.full.newton.kit",
    "compat/apps/isaacsim.exp.base.newton.python.kit",
    "compat/apps/isaacsim.exp.full.fabric.kit",
    "compat/apps/isaacsim.exp.full.streaming.kit",
]

OFFICIAL_SCRIPTS = [
    "isaac-sim.sh",
    "isaac-sim.newton.sh",
    "isaac-sim.fabric.sh",
    "isaac-sim.streaming.sh",
    "isaac-sim.compatibility_check.sh",
    "jupyter_notebook.sh",
    "warmup.sh",
    "clear_caches.sh",
    "python.sh",
    "setup_python_env.sh",
    "setup_ros_env.sh",
    "scripts/radeon-compat-env.sh",
    "scripts/install-official-compat.sh",
    "scripts/probe-official-compat-suite.sh",
    "scripts/verify-ros2-rolling-colcon-docker.sh",
]


def test_compat_kit_files_valid_toml_and_no_rtx_hydra() -> None:
    for rel in COMPAT_KITS:
        path = REPO / rel
        assert path.is_file(), f"Missing compat kit: {rel}"
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        deps = data.get("dependencies", {})
        assert "omni.hydra.rtx" not in deps, f"{rel} must not depend on omni.hydra.rtx"
        assert "omni.rtx.settings.core" not in deps, f"{rel} must not depend on omni.rtx.settings.core"
        if rel != "compat/apps/isaac.radeon.compat.base.kit":
            assert "isaac.radeon.compat.base" in deps, f"{rel} must delegate to non-colliding isaac.radeon.compat.base"

    base = tomllib.loads((REPO / "compat/apps/isaac.radeon.compat.base.kit").read_text(encoding="utf-8"))
    settings = base["settings"]
    assert settings["renderer"]["enabled"] == "pxr"
    assert settings["pxr"]["rendermode"] == "HdStormRendererPlugin"
    assert settings["app"]["settings"]["fabricDefaultStageFrameHistoryCount"] == 3


def test_official_scripts_executable_and_bash_syntax() -> None:
    for rel in OFFICIAL_SCRIPTS:
        path = REPO / rel
        assert path.is_file(), f"Missing script: {rel}"
        assert path.stat().st_mode & stat.S_IXUSR, f"Script not executable: {rel}"
        subprocess.run(["bash", "-n", str(path)], check=True)


def test_install_official_compat_reversible_roundtrip(tmp_path: Path) -> None:
    fake_isaac = tmp_path / "isaacsim"
    (fake_isaac / "kit").mkdir(parents=True)
    fake_kit = fake_isaac / "kit" / "kit"
    fake_kit.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    fake_kit.chmod(0o755)

    managed = [
        "isaac-sim.sh",
        "isaac-sim.newton.sh",
        "isaac-sim.compatibility_check.sh",
        "python.sh",
        "setup_python_env.sh",
        "setup_ros_env.sh",
    ]
    for name in managed:
        p = fake_isaac / name
        p.write_text(f"#!/usr/bin/env bash\n# original {name}\n", encoding="utf-8")
        p.chmod(0o755)

    fake_bin = tmp_path / "user-bin"
    env = os.environ.copy()
    env["XDG_BIN_HOME"] = str(fake_bin)

    installer = str(REPO / "scripts/install-official-compat.sh")

    # 1) Install into fake ISAAC_ROOT and user bin.
    subprocess.run([installer, "--install-in-isaac", "--isaac-root", str(fake_isaac)], env=env, check=True)
    subprocess.run([installer, "--install-user-bin", "--isaac-root", str(fake_isaac)], env=env, check=True)

    for name in managed:
        dst = fake_isaac / name
        bak = fake_isaac / f"{name}.nvidia-orig"
        assert dst.is_symlink()
        assert Path(os.readlink(dst)) == REPO / name
        assert bak.is_file()
        assert f"# original {name}" in bak.read_text(encoding="utf-8")

    assert (fake_bin / "isaac-sim.sh").is_symlink()
    assert (fake_bin / "isaacsim-python.sh").is_symlink()

    # 2) Uninstall restores originals cleanly and removes user-bin symlinks.
    subprocess.run([installer, "--uninstall", "--isaac-root", str(fake_isaac)], env=env, check=True)

    for name in managed:
        dst = fake_isaac / name
        bak = fake_isaac / f"{name}.nvidia-orig"
        assert not dst.is_symlink()
        assert dst.is_file()
        assert f"# original {name}" in dst.read_text(encoding="utf-8")
        assert not bak.exists()

    assert not (fake_bin / "isaac-sim.sh").exists()
    assert not (fake_bin / "isaacsim-python.sh").exists()


def test_isaac_sim_sh_forwards_flags_and_headless(tmp_path: Path) -> None:
    fake_isaac = tmp_path / "isaacsim"
    (fake_isaac / "kit").mkdir(parents=True)
    fake_kit = fake_isaac / "kit" / "kit"
    fake_kit.write_text("#!/usr/bin/env bash\nprintf '%s\\n' \"$@\"\n", encoding="utf-8")
    fake_kit.chmod(0o755)

    env = os.environ.copy()
    env["ISAAC_ROOT"] = str(fake_isaac)
    env["ISAAC_RADEON_DISABLE_ZLUDA"] = "1"
    env["ISAAC_RADEON_DISABLE_STORM_SHADOWS"] = "1"
    env["MESA_VK_DEVICE_SELECT"] = "1002:747e!"

    res = subprocess.run(
        [str(REPO / "isaac-sim.sh"), "--no-ros-env", "--headless", "--/app/quitAfter=3"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    lines = res.stdout.splitlines()
    assert str(REPO / "compat/apps/isaacsim.exp.full.kit") in lines
    assert "--no-window" in lines
    assert "--/app/quitAfter=3" in lines

    res_newton = subprocess.run(
        [str(REPO / "isaac-sim.newton.sh"), "--no-ros-env", "--headless"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert str(REPO / "compat/apps/isaacsim.exp.full.newton.kit") in res_newton.stdout.splitlines()


def test_version_semver_changelog_and_zluda_v060_patch() -> None:
    import re

    ver = (REPO / "VERSION").read_text(encoding="utf-8").strip()
    assert re.match(r"^\d+\.\d+\.\d+(-[A-Za-z0-9.]+)?$", ver)
    changelog = (REPO / "CHANGELOG.md").read_text(encoding="utf-8")
    assert f"## [{ver}]" in changelog

    patch = (REPO / "compat/zluda-v7-preview.3-physx-sm-selection.patch").read_text(encoding="utf-8")
    for needle in [
        "devirtualize_callprototypes",
        "hipGraphInstantiateWithParams",
        "hipHostRegister",
        "hipMemcpyDefault",
    ]:
        assert needle in patch, f"Missing {needle} in ZLUDA patch"


def test_radeon_camera_and_lidar_dropin_adapters() -> None:
    import importlib.util
    import sys
    import numpy as np

    spec = importlib.util.spec_from_file_location(
        "isaac_radeon_sensors_test", REPO / "compat/python/isaac_radeon_sensors.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["isaac_radeon_sensors_test"] = mod
    spec.loader.exec_module(mod)

    # Create a 2x2m vertical wall at x = 2.0m (facing -X)
    v0 = np.array([[2.0, -1.0, -1.0], [2.0, -1.0, -1.0]], dtype=np.float32)
    v1 = np.array([[2.0, 1.0, -1.0], [2.0, 1.0, 1.0]], dtype=np.float32)
    v2 = np.array([[2.0, 1.0, 1.0], [2.0, -1.0, 1.0]], dtype=np.float32)

    cam = mod.RadeonCamera("/World/Cam", resolution=(32, 24), position=[0.0, 0.0, 0.0], orientation=[0.5, 0.5, -0.5, -0.5])
    cam._override_triangles = (v0, v1, v2)
    cam.add_distance_to_image_plane_to_frame()
    frame = cam.get_current_frame()
    assert frame["rgba"].shape == (24, 32, 4)
    assert frame["backend"] == "radeon-storm-rayquery"
    depth = frame["distance_to_image_plane"]
    finite = depth[np.isfinite(depth)]
    assert finite.size > 0
    assert abs(float(finite.min()) - 2.0) < 0.05

    lidar = mod.RadeonLidar("/World/Lidar", position=[0.0, 0.0, 0.0], horizontal_samples=72, vertical_channels=4)
    lidar._override_triangles = (v0, v1, v2)
    lframe = lidar.get_current_frame()
    assert lframe["num_points"] > 0
    assert lframe["data"].shape == (lframe["num_points"], 3)
    assert lframe["backend"] == "radeon-vulkan-rayquery-compat"

