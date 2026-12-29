"""Regression tests covering every installation, prebuilt, shell-env, Docker, and Isaac Lab path."""

from __future__ import annotations

import hashlib
import io
import os
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _make_prebuilt_tarball(dest_dir: Path, *, include_traversal: bool = False, bad_sha: bool = False, write_sha: bool = True) -> tuple[Path, Path]:
    stage = dest_dir / "stage"
    zluda = stage / "_deps" / "zluda-v7-preview.3" / "zluda"
    pt_plugin = stage / "build" / "hd-radeon-pathtracer" / "plugin"
    p17_shaders = stage / "build" / "p17" / "shaders"
    storm_dir = stage / "build" / "pxr-storm-shadow-shim"
    uuid_dir = stage / "build" / "zluda-radv-uuid-shim"
    for d in (zluda, pt_plugin, p17_shaders, storm_dir, uuid_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Give every archived binary an OLD mtime (year 2020) so we prove tar -m updates
    # mtimes to NOW and prevents false source-newer-than-binary rebuilds after git clone.
    old_mtime = 1577836800.0
    files = [
        zluda / "libnvcuda.so",
        zluda / "libcuda.so.1",
        storm_dir / "libisaac-pxr-storm-shadow-shim.so",
        uuid_dir / "libisaac-radv-uuid-shim.so",
        stage / "build" / "p17" / "libisaac_radeon_vulkan_ray.so",
        p17_shaders / "ray-query.comp.spv",
        pt_plugin / "libhdRadeonPathTracer.so",
        pt_plugin / "libradeon_pathtracer_engine.so",
        pt_plugin / "plugInfo.json",
        pt_plugin / "radeon-pathtracer.comp.spv",
        pt_plugin / "radeon-pathtracer-denoise.comp.spv",
        pt_plugin / "radeon-pathtracer-aa.comp.spv",
        pt_plugin / "radeon-pathtracer-restir-gi.comp.spv",
        pt_plugin / "radeon-pathtracer-restir-spec.comp.spv",
        pt_plugin / "radeon-pathtracer-rc-resolve.comp.spv",
        pt_plugin / "radeon-pathtracer-post.comp.spv",
        pt_plugin / "radeon-pathtracer-taau.comp.spv",
        pt_plugin / "radeon-pathtracer-neural-wmma.comp.spv",
        pt_plugin / "radeon-pathtracer-neural-alu.comp.spv",
        pt_plugin / "radeon-pathtracer-wf-raygen.comp.spv",
        pt_plugin / "radeon-pathtracer-wf-intersect.comp.spv",
        pt_plugin / "radeon-pathtracer-wf-sort.comp.spv",
        pt_plugin / "radeon-pathtracer-wf-shade.comp.spv",
        pt_plugin / "radeon-pathtracer-wf-shadow.comp.spv",
        pt_plugin / "radeon-pathtracer-wf-resolve.comp.spv",
        pt_plugin / "radeon-pathtracer-gs-project.comp.spv",
        pt_plugin / "radeon-pathtracer-gs-prefix.comp.spv",
        pt_plugin / "radeon-pathtracer-gs-bin.comp.spv",
        pt_plugin / "radeon-pathtracer-gs-raster.comp.spv",
        stage / "PREBUILT_MANIFEST.txt",
    ]
    for f in files:
        f.write_bytes(b"fake-prebuilt-artifact\n")
        os.utime(f, (old_mtime, old_mtime))

    tar_path = dest_dir / "bundle.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for item in ("_deps", "build", "PREBUILT_MANIFEST.txt"):
            tf.add(stage / item, arcname=item)
        if include_traversal:
            info = tarfile.TarInfo(name="../escaped.txt")
            data = b"bad"
            info.size = len(data)
            tf.addfile(info, fileobj=io.BytesIO(data))

    sha_path = dest_dir / "bundle.tar.gz.sha256"
    if write_sha:
        digest = "0" * 64 if bad_sha else hashlib.sha256(tar_path.read_bytes()).hexdigest()
        sha_path.write_text(f"{digest}  {tar_path.name}\n", encoding="utf-8")
    return tar_path, sha_path


def _copy_minimal_bridge_tree(dst: Path) -> None:
    """Create a minimal copy of repo scripts/sources with fresh (NOW) mtimes."""
    for rel in (
        "VERSION",
        ".gitignore",
        "install.sh",
        "isaac-sim.sh",
        "isaac-sim.newton.sh",
        "isaac-sim.fabric.sh",
        "isaac-sim.streaming.sh",
        "isaac-sim.compatibility_check.sh",
        "python.sh",
        "jupyter_notebook.sh",
        "warmup.sh",
        "clear_caches.sh",
        "setup_python_env.sh",
        "setup_ros_env.sh",
        "scripts/common-env.sh",
        "scripts/rocm-version.sh",
        "scripts/radeon-compat-env.sh",
        "scripts/setup-radeon-env.sh",
        "scripts/install-prebuilt-bundle.sh",
        "scripts/install-official-compat.sh",
        "scripts/ensure-pxr-storm-shadow-shim.sh",
        "scripts/ensure-zluda-radv-uuid-shim.sh",
        "scripts/ensure-p17-ray-backend.sh",
        "scripts/ensure-hd-radeon-pathtracer.sh",
        "compat/pxr-storm-shadow-shim.cpp",
        "compat/zluda-radv-uuid-shim.c",
        "compat/radeon_trace.h",
        "compat/radeon_env.hpp",
        "shaders/p17-ray-query.comp",
        "shaders/radeon-pathtracer.comp",
        "shaders/radeon-pathtracer-denoise.comp",
        "shaders/radeon-pathtracer-aa.comp",
        "shaders/radeon-pathtracer-restir-gi.comp",
        "shaders/radeon-pathtracer-restir-spec.comp",
        "shaders/radeon-pathtracer-rc-resolve.comp",
        "shaders/radeon-pathtracer-post.comp",
        "shaders/radeon-pathtracer-taau.comp",
        "shaders/radeon-pathtracer-neural-wmma.comp",
        "shaders/radeon-pathtracer-neural-alu.comp",
        "shaders/radeon-pathtracer-wf-raygen.comp",
        "shaders/radeon-pathtracer-wf-intersect.comp",
        "shaders/radeon-pathtracer-wf-sort.comp",
        "shaders/radeon-pathtracer-wf-shade.comp",
        "shaders/radeon-pathtracer-wf-shadow.comp",
        "shaders/radeon-pathtracer-wf-resolve.comp",
        "shaders/radeon-pathtracer-gs-project.comp",
        "shaders/radeon-pathtracer-gs-prefix.comp",
        "shaders/radeon-pathtracer-gs-bin.comp",
        "shaders/radeon-pathtracer-gs-raster.comp",
        "shaders/include/color_math.glsl",
        "shaders/include/common_structs.glsl",
        "shaders/include/gaussian_splat.glsl",
        "shaders/include/pbr_ggx.glsl",
        "shaders/include/radiance_cache.glsl",
        "tools/p15-vulkan-ray-backend.cpp",
        "tools/p16-vulkan-ray-backend.cpp",
        "tools/p17-vulkan-ray-backend.cpp",
        "tools/p17-vulkan-ray-backend-entry.cpp",
        "plugins/hdRadeonPathTracer/CMakeLists.txt",
        "plugins/hdRadeonPathTracer/hydra_usd_pch.hpp",
        "plugins/hdRadeonPathTracer/hydra_internal.hpp",
        "plugins/hdRadeonPathTracer/hydra_mdl_materialx.cpp",
        "plugins/hdRadeonPathTracer/hydra_prims.cpp",
        "plugins/hdRadeonPathTracer/hdRadeonPathTracer.cpp",
        "plugins/hdRadeonPathTracer/radeon_pathtracer_capi.h",
        "plugins/hdRadeonPathTracer/radeon_pathtracer_capi.cpp",
        "plugins/hdRadeonPathTracer/pt_types.hpp",
        "plugins/hdRadeonPathTracer/radeon_pathtracer_vk.hpp",
        "plugins/hdRadeonPathTracer/pt_device_init.cpp",
        "plugins/hdRadeonPathTracer/pt_gaussian_splat.cpp",
        "plugins/hdRadeonPathTracer/pt_scene_bvh.cpp",
        "plugins/hdRadeonPathTracer/pt_pipelines.cpp",
        "plugins/hdRadeonPathTracer/pt_render_pass.cpp",
        "plugins/hdRadeonPathTracer/neural_denoise_weights.hpp",
        "plugins/hdRadeonPathTracer/oidn_denoiser.hpp",
        "plugins/hdRadeonPathTracer/plugInfo.json",
    ):
        src = REPO / rel
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, out)
        # Touch to simulate freshly cloned source timestamps
        os.utime(out, None)


def test_prebuilt_bundle_fail_closed_sha256_and_path_traversal(tmp_path: Path) -> None:
    bridge = tmp_path / "bridge"
    _copy_minimal_bridge_tree(bridge)
    installer = bridge / "scripts" / "install-prebuilt-bundle.sh"

    # 1. Missing .sha256 sidecar must fail closed (rc=3)
    d_nosha = tmp_path / "nosha"
    d_nosha.mkdir()
    tar_nosha, _ = _make_prebuilt_tarball(d_nosha, write_sha=False)
    res_nosha = subprocess.run(
        ["bash", str(installer), "--url", tar_nosha.as_uri()],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_nosha.returncode == 3
    assert "SHA-256 sidecar missing" in res_nosha.stderr

    # 2. Mismatched SHA-256 must fail closed (rc=3)
    d_badsha = tmp_path / "badsha"
    d_badsha.mkdir()
    tar_badsha, _ = _make_prebuilt_tarball(d_badsha, bad_sha=True)
    res_badsha = subprocess.run(
        ["bash", str(installer), "--url", tar_badsha.as_uri()],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_badsha.returncode == 3
    assert "SHA-256 mismatch" in res_badsha.stderr

    # 3. Path traversal archive member must be rejected (rc=4)
    d_trav = tmp_path / "trav"
    d_trav.mkdir()
    tar_trav, _ = _make_prebuilt_tarball(d_trav, include_traversal=True)
    res_trav = subprocess.run(
        ["bash", str(installer), "--url", tar_trav.as_uri()],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_trav.returncode == 4
    assert "unsafe prebuilt archive member" in res_trav.stderr


def test_prebuilt_fresh_clone_zero_compiler_fast_path(tmp_path: Path) -> None:
    """A freshly cloned repo extracting an older-mtime prebuilt tarball needs zero compilers."""
    bridge = tmp_path / "bridge"
    _copy_minimal_bridge_tree(bridge)
    # Wait 1.1s so `tar -m` extraction timestamp is strictly newer than cloned source files
    # even on coarse-grained filesystems.
    time.sleep(1.1)

    d_good = tmp_path / "good"
    d_good.mkdir()
    tar_good, _ = _make_prebuilt_tarball(d_good)

    # Minimal PATH intentionally excluding g++, gcc, cc, cmake, ninja, glslangValidator, cargo
    minimal_bin = tmp_path / "minimal-bin"
    minimal_bin.mkdir()
    for tool in (
        "bash",
        "sh",
        "env",
        "dirname",
        "basename",
        "readlink",
        "mkdir",
        "rm",
        "cp",
        "mv",
        "ln",
        "ls",
        "cat",
        "head",
        "tail",
        "awk",
        "sed",
        "grep",
        "cut",
        "tr",
        "sort",
        "find",
        "wc",
        "chmod",
        "touch",
        "mktemp",
        "tar",
        "gzip",
        "curl",
        "sha256sum",
        "uname",
        "nproc",
    ):
        found = shutil.which(tool)
        if found:
            (minimal_bin / tool).symlink_to(found)

    env = {
        "HOME": str(tmp_path / "home"),
        "PATH": str(minimal_bin),
        "ISAAC_RADEON_PREBUILT_URL": tar_good.as_uri(),
        "ISAAC_RADEON_SKIP_PREBUILT_ABI_CHECK": "1",
    }
    res = subprocess.run(
        ["bash", str(bridge / "scripts/setup-radeon-env.sh"), "--bootstrap", "--with-pathtracer"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "PREBUILT_INSTALLED=" in res.stdout
    assert "STORM_SHADOW_SHIM=" in res.stdout
    assert "ZLUDA_UUID_SHIM=" in res.stdout
    assert "P17_RAY_BACKEND=OK" in res.stdout
    assert "HD_RADEON_PATHTRACER=" in res.stdout
    assert "BOOTSTRAP_READY=1" in res.stdout
    # Prebuilt .spv must have been reused into build/hd-radeon-pathtracer/ without glslangValidator
    assert (bridge / "build/hd-radeon-pathtracer/radeon-pathtracer.comp.spv").is_file()
    assert (bridge / "build/hd-radeon-pathtracer/radeon-pathtracer-restir-gi.comp.spv").is_file()


def test_setup_python_env_preserves_shell_options_and_avoids_self_recursion(tmp_path: Path) -> None:
    fake_isaac = tmp_path / "pip-isaac"
    (fake_isaac / "kit").mkdir(parents=True)
    kit = fake_isaac / "kit" / "kit"
    kit.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    kit.chmod(0o755)

    # Symlink setup_python_env.sh into fake_isaac WITHOUT a .nvidia-orig backup (pip layout)
    (fake_isaac / "setup_python_env.sh").symlink_to(REPO / "setup_python_env.sh")

    env = os.environ.copy()
    env["ISAAC_ROOT"] = str(fake_isaac)
    env["ISAAC_RADEON_DISABLE_ZLUDA"] = "1"
    env["ISAAC_RADEON_DISABLE_STORM_SHADOWS"] = "1"
    env["MESA_VK_DEVICE_SELECT"] = "1002:747e!"

    script = (
        'before="$-|$(shopt -po pipefail)"\n'
        f'source "{fake_isaac}/setup_python_env.sh"\n'
        'after="$-|$(shopt -po pipefail)"\n'
        'printf "BEFORE=%s\\nAFTER=%s\\nEXP_PATH=%s\\n" "$before" "$after" "$EXP_PATH"\n'
        '[[ "$before" == "$after" ]]\n'
    )
    res = subprocess.run(
        ["bash", "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=5,
        check=True,
    )
    assert f"EXP_PATH={REPO / 'compat/apps'}" in res.stdout


def test_python_sh_newton_cleans_up_temp_experience_dir(tmp_path: Path) -> None:
    fake_isaac = tmp_path / "isaacsim"
    (fake_isaac / "kit" / "python" / "bin").mkdir(parents=True)
    kit = fake_isaac / "kit" / "kit"
    kit.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    kit.chmod(0o755)
    py_wrapper = fake_isaac / "kit" / "python" / "bin" / "python3"
    py_wrapper.write_text("#!/usr/bin/env bash\nprintf 'EXP=%s\\n' \"$EXP_PATH\"\n", encoding="utf-8")
    py_wrapper.chmod(0o755)

    isolated_tmp = tmp_path / "tmpdir"
    isolated_tmp.mkdir()

    env = os.environ.copy()
    env["ISAAC_ROOT"] = str(fake_isaac)
    env["TMPDIR"] = str(isolated_tmp)
    env["ISAAC_RADEON_DISABLE_ZLUDA"] = "1"
    env["ISAAC_RADEON_DISABLE_STORM_SHADOWS"] = "1"
    env["MESA_VK_DEVICE_SELECT"] = "1002:747e!"

    res = subprocess.run(
        ["bash", str(REPO / "python.sh"), "--newton", "--no-ros-env", "-c", "pass"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "isaac-radeon-newton-exp." in res.stdout
    assert list(isolated_tmp.glob("isaac-radeon-newton-exp.*")) == []


def test_kitless_allow_no_isaac_and_rocm64_torch_pinning(tmp_path: Path) -> None:
    # 1. ISAAC_RADEON_ALLOW_NO_ISAAC=1 succeeds even when detect_isaac_root returns empty
    env = os.environ.copy()
    env["ISAAC_RADEON_ALLOW_NO_ISAAC"] = "1"
    env["ISAAC_RADEON_DISABLE_ZLUDA"] = "1"
    env["ISAAC_RADEON_DISABLE_STORM_SHADOWS"] = "1"
    env["MESA_VK_DEVICE_SELECT"] = "1002:747e!"
    for k in ("ISAAC_ROOT", "ISAAC", "ISAAC_PATH"):
        env.pop(k, None)

    script = (
        "set -euo pipefail\n"
        f'source "{REPO}/scripts/radeon-compat-env.sh"\n'
        "isaac_radeon_detect_isaac_root() { return 1; }\n"
        f'isaac_radeon_configure_runtime_env "{REPO}"\n'
        'printf "BRIDGE=%s ISAAC=%s\\n" "$ISAAC_RADEON_BRIDGE_ROOT" "${ISAAC_ROOT:-<none>}"\n'
    )
    res = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, check=True)
    assert f"BRIDGE={REPO} ISAAC=<none>" in res.stdout

    # 2. ROCm 6.4 torch wheel specs must point to a real wheel (torch==2.9.1+rocm6.4),
    #    never nonexistent torch==2.11.0+rocm6.4, and Isaac Lab must pin via --constraint.
    setup_src = (REPO / "scripts/setup-radeon-env.sh").read_text(encoding="utf-8")
    isaaclab_src = (REPO / "scripts/run-isaaclab-radeon.sh").read_text(encoding="utf-8")
    assert "torch==2.11.0+rocm6.4" not in setup_src
    assert "torch==2.11.0+rocm6.4" not in isaaclab_src
    assert "torch==2.9.1+rocm6.4" in setup_src
    assert "torch==2.9.1+rocm6.4" in isaaclab_src
    assert "--constraint" in isaaclab_src
    assert "ISAAC_RADEON_ALLOW_NO_ISAAC=1" in isaaclab_src

    # 3. Relative --isaac-root in docker-isaac.sh is canonicalized to an absolute bind mount path
    rel_dir = tmp_path / "rel-isaac"
    rel_dir.mkdir()
    dk = subprocess.run(
        ["bash", str(REPO / "scripts/docker-isaac.sh"), "--dry-run", "--isaac-root", "./rel-isaac", "isaac-sim.sh"],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=True,
    )
    assert f"{rel_dir.resolve()}:/isaac-sim:ro" in dk.stdout

    # 4. .gitignore ignores PREBUILT_MANIFEST.txt, and compose.yml avoids unexpanded tilde
    assert "PREBUILT_MANIFEST.txt" in (REPO / ".gitignore").read_text(encoding="utf-8")
    compose_text = (REPO / "docker/compose.yml").read_text(encoding="utf-8")
    assert ":-~/isaacsim" not in compose_text
    assert "${ISAAC_ROOT:-${HOME}/isaacsim}" in compose_text


def _rocm_helper(expr: str, **extra_env: str) -> str:
    env = os.environ.copy()
    for k in ("ISAAC_RADEON_ROCM_VERSION", "ISAAC_RADEON_GPU_GFX", "ROCM_PATH"):
        env.pop(k, None)
    env.update(extra_env)
    script = f'set -euo pipefail\nsource "{REPO}/scripts/rocm-version.sh"\n{expr}\n'
    return subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, check=True).stdout.strip()


def test_rocm_version_helper_maps_host_rocm_to_torch_wheel(tmp_path: Path) -> None:
    # ROCm 10 keeps libamdhip64.so.7, so the wheel must be chosen from the ROCm release, not the SONAME.
    assert _rocm_helper("isaac_radeon_rocm_generation", ISAAC_RADEON_ROCM_VERSION="10.2.0") == "rocm10"
    assert _rocm_helper("isaac_radeon_default_rocm_torch", ISAAC_RADEON_ROCM_VERSION="10.2.0") == (
        "https://download.pytorch.org/whl/rocm10.2|torch==2.16.0+rocm10.2"
    )
    assert _rocm_helper("isaac_radeon_default_rocm_torch", ISAAC_RADEON_ROCM_VERSION="10.0.1") == (
        "https://download.pytorch.org/whl/rocm10.0|torch==2.15.0+rocm10.0"
    )
    # ROCm 7: rocm7.1 by default, rocm7.2 on gfx115x APUs (the 7.1 wheel's HIP runtime crashes there).
    assert _rocm_helper(
        "isaac_radeon_default_rocm_torch", ISAAC_RADEON_ROCM_VERSION="7.1.1", ISAAC_RADEON_GPU_GFX="gfx1101"
    ) == "https://download.pytorch.org/whl/rocm7.1|torch==2.11.0+rocm7.1"
    assert _rocm_helper(
        "isaac_radeon_default_rocm_torch", ISAAC_RADEON_ROCM_VERSION="7.2.0", ISAAC_RADEON_GPU_GFX="gfx1151"
    ) == "https://download.pytorch.org/whl/rocm7.2|torch==2.11.0+rocm7.2"
    assert _rocm_helper(
        "isaac_radeon_default_rocm_torch", ISAAC_RADEON_ROCM_VERSION="6.4.3", ISAAC_RADEON_GPU_GFX="gfx1101"
    ) == "https://download.pytorch.org/whl/rocm6.4|torch==2.9.1+rocm6.4"

    # ROCm 10 layout: <prefix>/.info/version holds the release, with an optional "-build" suffix.
    prefix = tmp_path / "core-10.2"
    (prefix / ".info").mkdir(parents=True)
    (prefix / ".info" / "version").write_text("10.2.0-77\n", encoding="utf-8")
    assert _rocm_helper("isaac_radeon_rocm_version", ROCM_PATH=str(prefix)) == "10.2.0"

    # All three consumers share the helper instead of guessing from the SONAME.
    for rel in ("scripts/setup-radeon-env.sh", "scripts/run-isaaclab-radeon.sh", "scripts/install-prebuilt-bundle.sh"):
        assert 'source "$ROOT/scripts/rocm-version.sh"' in (REPO / rel).read_text(encoding="utf-8")
