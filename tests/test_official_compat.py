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
    "scripts/benchmark-ros2-rolling-zerocopy-e2e.sh",
    "scripts/run-isaaclab-radeon.sh",
    "scripts/run-radeon-regression-suite.sh",
    "scripts/verify-zluda-upstream-patch-series.sh",
    "scripts/package-prebuilt-bundle.sh",
    "scripts/install-prebuilt-bundle.sh",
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
        [str(REPO / "isaac-sim.newton.sh"), "--no-ros-env", "--headless", "--storm"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    newton_lines = res_newton.stdout.splitlines()
    assert str(REPO / "compat/apps/isaacsim.exp.full.newton.kit") in newton_lines
    assert "--/pxr/rendermode=HdStormRendererPlugin" in newton_lines

    env_pt = env.copy()
    env_pt["ISAAC_RADEON_PATHTRACER_PLUGIN_DIR"] = str(tmp_path)
    res_newton_pt = subprocess.run(
        [str(REPO / "isaac-sim.newton.sh"), "--no-ros-env", "--headless", "--radeon-pathtracer"],
        env=env_pt,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--/pxr/rendermode=HdRadeonRendererPlugin" in res_newton_pt.stdout.splitlines()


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
    cam._override_prim_ids = np.array([1, 1], dtype=np.int32)
    cam._override_prim_paths = ["/World/TestWall"]
    cam._override_semantic_labels = {"/World/TestWall": "wall"}
    cam.add_distance_to_image_plane_to_frame()
    cam.add_distance_to_camera_to_frame()
    cam.add_normals_to_frame()
    cam.add_prim_id_to_frame()
    cam.add_instance_id_segmentation_to_frame()
    cam.add_semantic_segmentation_to_frame()
    cam.add_bounding_box_2d_tight_to_frame()
    cam.add_pointcloud_to_frame()
    frame = cam.get_current_frame()
    assert frame["rgba"].shape == (24, 32, 4)
    assert frame["backend"] == "radeon-cpu-raycast"
    assert frame["depth_backend"] == "radeon-cpu-raycast"
    depth = frame["distance_to_image_plane"]
    finite = depth[np.isfinite(depth)]
    assert finite.size > 0
    assert abs(float(finite.min()) - 2.0) < 0.05
    assert frame["distance_to_camera"].shape == (24, 32)
    assert frame["normals"].shape == (24, 32, 3)
    hit_normals = frame["normals"][frame["prim_id"] > 0]
    assert hit_normals.shape[0] > 0
    assert float(np.median(hit_normals[:, 0])) < -0.95  # Wall faces -X toward camera
    assert frame["instance_id_segmentation"]["info"]["idToLabels"]["1"] == "/World/TestWall"
    assert frame["semantic_segmentation"]["info"]["idToLabels"]["1"]["class"] == "wall"
    bbox = frame["bounding_box_2d_tight"]
    assert len(bbox["data"]) == 1
    assert int(bbox["data"][0]["x_max"]) > int(bbox["data"][0]["x_min"])
    assert int(bbox["data"][0]["y_max"]) > int(bbox["data"][0]["y_min"])
    assert bbox["info"]["primPaths"] == ["/World/TestWall"]
    assert frame["pointcloud"]["data"].shape == (int(finite.size), 3)

    # RadeonReplicatorAnnotator attach/get_data parity across key AOVs
    for aname in ("rgb", "distance_to_image_plane", "normals", "semantic_segmentation", "bounding_box_2d_tight", "pointcloud"):
        annot = mod.create_radeon_annotator(aname)
        annot.attach([cam])
        out = annot.get_data()
        assert (isinstance(out, dict) and "data" in out) or (isinstance(out, np.ndarray) and out.size > 0)
        annot.detach()

    # Injected Hydra Storm RGBA reports storm+raycast honestly and resizes to camera resolution.
    cam.set_storm_rgba(np.full((12, 16, 4), 180, dtype=np.uint8))
    storm_frame = cam.get_current_frame()
    assert storm_frame["backend"] == "radeon-storm-viewport+cpu-raycast"
    assert storm_frame["rgba"].shape == (24, 32, 4)
    assert int(storm_frame["rgba"][0, 0, 0]) == 180

    lidar = mod.RadeonLidar("/World/Lidar", position=[0.0, 0.0, 0.0], horizontal_samples=72, vertical_channels=4)
    lidar._override_triangles = (v0, v1, v2)
    lframe = lidar.get_current_frame()
    assert lframe["num_points"] > 0
    assert lframe["data"].shape == (lframe["num_points"], 3)
    assert lframe["backend"] == "radeon-cpu-raycast"


def test_sitecustomize_opt_in_sensor_compat_hook() -> None:
    import sys

    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO / "compat/python")
    env["ISAAC_RADEON_SENSOR_COMPAT"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    code = (
        "import types, sys; "
        "pkg = types.ModuleType('isaacsim'); pkg.__path__ = []; sys.modules['isaacsim'] = pkg; "
        "spkg = types.ModuleType('isaacsim.sensors'); spkg.__path__ = []; sys.modules['isaacsim.sensors'] = spkg; "
        "from isaacsim.sensors.camera import Camera; "
        "from isaacsim.sensors.rtx import LidarRtx; "
        "assert Camera.__name__ == 'RadeonCamera'; "
        "assert LidarRtx.__name__ == 'RadeonLidar'; "
        "print('HOOK_OK')"
    )
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert "HOOK_OK" in res.stdout


def test_sitecustomize_single_gpu_default_hook(tmp_path: Path) -> None:
    import sys

    pkg_dir = tmp_path / "isaacsim" / "simulation_app"
    pkg_dir.mkdir(parents=True)
    (tmp_path / "isaacsim" / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "simulation_app.py").write_text(
        "class SimulationApp:\n    DEFAULT_LAUNCHER_CONFIG = {'multi_gpu': True, 'headless': True}\n",
        encoding="utf-8",
    )

    base_env = os.environ.copy()
    base_env["PYTHONPATH"] = f"{REPO / 'compat/python'}:{tmp_path}"
    base_env["PYTHONDONTWRITEBYTECODE"] = "1"
    base_env.pop("ISAAC_RADEON_ALLOW_MULTI_GPU", None)
    base_env.pop("ISAAC_RADEON_SINGLE_GPU_DEFAULT", None)

    check_code = (
        "from isaacsim.simulation_app.simulation_app import SimulationApp; "
        "print(SimulationApp.DEFAULT_LAUNCHER_CONFIG['multi_gpu'])"
    )

    # 1. With ISAAC_RADEON_SINGLE_GPU_DEFAULT=1 -> False
    env_on = base_env.copy()
    env_on["ISAAC_RADEON_SINGLE_GPU_DEFAULT"] = "1"
    res_on = subprocess.run([sys.executable, "-c", check_code], env=env_on, capture_output=True, text=True, check=True)
    assert res_on.stdout.strip() == "False"

    # 2. With ISAAC_RADEON_ALLOW_MULTI_GPU=1 -> stays True
    env_optout = env_on.copy()
    env_optout["ISAAC_RADEON_ALLOW_MULTI_GPU"] = "1"
    res_optout = subprocess.run(
        [sys.executable, "-c", check_code], env=env_optout, capture_output=True, text=True, check=True
    )
    assert res_optout.stdout.strip() == "True"

    # 3. Without opt-in -> untouched (stays True)
    res_off = subprocess.run(
        [sys.executable, "-c", check_code], env=base_env, capture_output=True, text=True, check=True
    )
    assert res_off.stdout.strip() == "True"


def test_sitecustomize_rocm_torch_overlay_hook(tmp_path: Path) -> None:
    import sys

    # Competing bundled CUDA-only torch stub on sys.path
    cuda_bundle = tmp_path / "ml_archive"
    (cuda_bundle / "torch").mkdir(parents=True)
    (cuda_bundle / "torch" / "__init__.py").write_text("FLAVOR = 'cuda_sass_only'\n", encoding="utf-8")

    # Native ROCm torch overlay
    rocm_overlay = tmp_path / "rocm_torch"
    (rocm_overlay / "torch").mkdir(parents=True)
    (rocm_overlay / "torch" / "__init__.py").write_text("FLAVOR = 'native_rocm'\n", encoding="utf-8")

    # Fake SimulationApp that checks whether torch is already preloaded before Kit startup
    pkg_dir = tmp_path / "isaacsim" / "simulation_app"
    pkg_dir.mkdir(parents=True)
    (tmp_path / "isaacsim" / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "simulation_app.py").write_text(
        "import sys\n"
        "class SimulationApp:\n"
        "    DEFAULT_LAUNCHER_CONFIG = {'multi_gpu': True}\n"
        "    def __init__(self, cfg=None):\n"
        "        t = sys.modules.get('torch')\n"
        "        self.preloaded_flavor = getattr(t, 'FLAVOR', None)\n",
        encoding="utf-8",
    )

    base_env = os.environ.copy()
    base_env["PYTHONPATH"] = f"{REPO / 'compat/python'}:{cuda_bundle}:{tmp_path}"
    base_env["PYTHONDONTWRITEBYTECODE"] = "1"
    base_env["ISAAC_RADEON_ROCM_TORCH_DIR"] = str(rocm_overlay)
    base_env.pop("ISAAC_RADEON_DISABLE_ROCM_TORCH", None)

    # 1. Direct `import torch` resolves native ROCm overlay ahead of ml_archive
    res_direct = subprocess.run(
        [sys.executable, "-c", "import torch; print(torch.FLAVOR)"],
        env=base_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert res_direct.stdout.strip() == "native_rocm"

    # 2. `SimulationApp()` first preloads native ROCm torch before Kit startup
    res_simapp = subprocess.run(
        [
            sys.executable,
            "-c",
            "from isaacsim.simulation_app.simulation_app import SimulationApp; "
            "app = SimulationApp({}); import torch; "
            "print(app.preloaded_flavor, torch.FLAVOR)",
        ],
        env=base_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert res_simapp.stdout.strip() == "native_rocm native_rocm"

    # 3. Opt-out via ISAAC_RADEON_DISABLE_ROCM_TORCH=1 leaves default sys.path untouched
    env_off = base_env.copy()
    env_off["ISAAC_RADEON_DISABLE_ROCM_TORCH"] = "1"
    res_off = subprocess.run(
        [
            sys.executable,
            "-c",
            "from isaacsim.simulation_app.simulation_app import SimulationApp; "
            "app = SimulationApp({}); import torch; "
            "print(app.preloaded_flavor, torch.FLAVOR)",
        ],
        env=env_off,
        capture_output=True,
        text=True,
        check=True,
    )
    assert res_off.stdout.strip() == "None cuda_sass_only"


def test_zluda_upstream_patch_series_verifier() -> None:
    res = subprocess.run(
        ["bash", str(REPO / "scripts/verify-zluda-upstream-patch-series.sh")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ZLUDA_PATCH_SERIES_" in res.stdout and "=PASS" in res.stdout


def test_one_command_install_sh_dry_run_and_custom_isaac_root_autodetect(tmp_path: Path) -> None:
    fake_isaac = tmp_path / "custom-isaac-601"
    (fake_isaac / "kit").mkdir(parents=True)
    kit_bin = fake_isaac / "kit" / "kit"
    kit_bin.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    kit_bin.chmod(0o755)
    (fake_isaac / "isaac-sim.sh").write_text("#!/usr/bin/env bash\necho orig\n", encoding="utf-8")
    (fake_isaac / "isaac-sim.sh").chmod(0o755)

    user_bin = tmp_path / "user-bin"
    xdg_cfg = tmp_path / "xdg-cfg"
    env = os.environ.copy()
    env["XDG_BIN_HOME"] = str(user_bin)
    env["XDG_CONFIG_HOME"] = str(xdg_cfg)
    env.pop("ISAAC_ROOT", None)
    env.pop("ISAAC", None)
    env.pop("ISAAC_PATH", None)

    # 1. ./install.sh --dry-run plans bootstrap, user-bin, and in-isaac drop-in wiring
    dry = subprocess.run(
        ["bash", str(REPO / "install.sh"), "--dry-run", "--skip-deps", "--isaac-root", str(fake_isaac)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--bootstrap --with-pathtracer" in dry.stdout
    assert "--install-user-bin" in dry.stdout
    assert f"--install-in-isaac --isaac-root {fake_isaac}" in dry.stdout

    # 2. --install-in-isaac + --install-user-bin installs official `isaacsim` CLI, saves config,
    #    and allows calling `fake_isaac/isaac-sim.compatibility_check.sh` WITHOUT ISAAC_ROOT set!
    subprocess.run(
        ["bash", str(REPO / "scripts/install-official-compat.sh"), "--install-user-bin", "--isaac-root", str(fake_isaac)],
        env=env,
        check=True,
    )
    subprocess.run(
        ["bash", str(REPO / "scripts/install-official-compat.sh"), "--install-in-isaac", "--isaac-root", str(fake_isaac)],
        env=env,
        check=True,
    )
    assert (user_bin / "isaacsim").is_symlink()
    assert (fake_isaac / "isaac-sim.sh.nvidia-orig").exists()
    assert (xdg_cfg / "isaac-radeon-bridge" / "isaac_root").read_text(encoding="utf-8").strip() == str(fake_isaac)

    # Verify symlinked script inside custom dir auto-detects custom ISAAC_ROOT even with cleared config
    env_no_cfg = env.copy()
    env_no_cfg["XDG_CONFIG_HOME"] = str(tmp_path / "empty-cfg")
    probe = subprocess.run(
        ["bash", str(fake_isaac / "isaac-sim.compatibility_check.sh"), "--json"],
        env=env_no_cfg,
        capture_output=True,
        text=True,
        check=True,
    )
    assert f'"isaac_root": "{fake_isaac}"' in probe.stdout

    # 3. ./install.sh --uninstall cleanly restores *.nvidia-orig and removes user-bin & config
    subprocess.run(
        ["bash", str(REPO / "install.sh"), "--uninstall", "--isaac-root", str(fake_isaac)],
        env=env,
        check=True,
    )
    assert not (user_bin / "isaacsim").exists()
    assert not (fake_isaac / "isaac-sim.sh").is_symlink()
    assert not (fake_isaac / "isaac-sim.sh.nvidia-orig").exists()
    assert not (xdg_cfg / "isaac-radeon-bridge" / "isaac_root").exists()


def test_docker_isaac_wrapper_dry_run(tmp_path: Path) -> None:
    fake_isaac = tmp_path / "isaacsim"
    fake_isaac.mkdir()
    env = os.environ.copy()
    env["DISPLAY"] = ":0"
    res = subprocess.run(
        [
            "bash",
            str(REPO / "scripts/docker-isaac.sh"),
            "--dry-run",
            "--image",
            "ghcr.io/nekomario28/isaac-radeon-bridge:latest",
            "--isaac-root",
            str(fake_isaac),
            "isaac-sim.sh",
            "--headless",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    out = res.stdout
    assert "--device=/dev/dri" in out
    assert f"{fake_isaac}:/isaac-sim:ro" in out
    assert "ISAAC_ROOT=/isaac-sim" in out
    assert "DISPLAY=:0" in out
    assert "ghcr.io/nekomario28/isaac-radeon-bridge:latest isaac-sim.sh --headless" in out


def test_compatibility_check_report_and_json_output() -> None:
    import json

    rep = subprocess.run(
        ["bash", str(REPO / "isaac-sim.compatibility_check.sh"), "--report"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "### Hardware Compatibility Report" in rep.stdout
    assert "#### Detected AMD GPUs" in rep.stdout
    assert "#### Component Readiness" in rep.stdout
    assert "Kitless `libradeon_pathtracer_engine.so`:" in rep.stdout
    assert "#### Active Environment Overrides" in rep.stdout

    js = subprocess.run(
        ["bash", str(REPO / "isaac-sim.compatibility_check.sh"), "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(js.stdout)
    for key in (
        "bridge_version",
        "bridge_sha",
        "kernel",
        "mesa_version",
        "rocm_version",
        "kitless_pathtracer_engine_built",
        "hd_radeon_pathtracer_built",
        "gpus",
    ):
        assert key in data, f"Missing key in --json doctor output: {key}"

    tmpl = (REPO / ".github/ISSUE_TEMPLATE/hardware_report.yml").read_text(encoding="utf-8")
    assert "./isaac-sim.compatibility_check.sh --report" in tmpl
    assert "id: doctor_report" in tmpl


def test_integrated_regression_suite_cli_and_receipt(tmp_path: Path) -> None:
    import json

    runner = str(REPO / "scripts/run-radeon-regression-suite.sh")

    listed = subprocess.run(["bash", runner, "--list"], capture_output=True, text=True, check=True)
    for gate in (
        "static-audit",
        "pytest",
        "zluda-patches",
        "doctor-json",
        "kitless-pathtracer",
        "isaaclab-cuda-graph",
        "physx-mesh-collisions",
        "physx-gpu-cpu-parity",
        "pathtracer-v72",
        "official-compat",
        "storm-visual-fidelity",
        "pathtracer-v73-adversarial",
    ):
        assert gate in listed.stdout

    plan_offline = subprocess.run(
        ["bash", runner, "--offline", "--dry-run"], capture_output=True, text=True, check=True
    )
    assert "RADEON_REGRESSION_SUITE_PLAN=OK count=4" in plan_offline.stdout

    plan_quick = subprocess.run(
        ["bash", runner, "--quick", "--dry-run"], capture_output=True, text=True, check=True
    )
    assert "RADEON_REGRESSION_SUITE_PLAN=OK count=11" in plan_quick.stdout

    plan_full = subprocess.run(
        ["bash", runner, "--full", "--dry-run"], capture_output=True, text=True, check=True
    )
    assert "RADEON_REGRESSION_SUITE_PLAN=OK count=17" in plan_full.stdout

    bad = subprocess.run(["bash", runner, "--only", "nonexistent-gate"], capture_output=True, text=True)
    assert bad.returncode == 2

    summary_path = tmp_path / "receipt.json"
    run_one = subprocess.run(
        [
            "bash",
            runner,
            "--only",
            "doctor-json",
            "--log-dir",
            str(tmp_path / "logs"),
            "--json-summary",
            str(summary_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "RADEON_REGRESSION_SUITE=PASS" in run_one.stdout
    receipt = json.loads(summary_path.read_text(encoding="utf-8"))
    assert receipt["overall"] == "PASS"
    assert receipt["passed"] == 1
    assert receipt["failed"] == 0
    assert len(receipt["gates"]) == 1
    assert receipt["gates"][0]["name"] == "doctor-json"
    assert receipt["gates"][0]["marker_matched"] is True
    assert len(receipt["git_sha"]) >= 7



