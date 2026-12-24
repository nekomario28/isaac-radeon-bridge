"""Offline tests for the release detection in scripts/common-env.sh and for the tools in scripts/port/.

Nothing here needs Isaac Sim or a GPU: the Isaac Sim trees are a VERSION file and a few empty folders.
"""

from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
COMMON_ENV = REPO / "scripts" / "common-env.sh"
COMPAT_ENV = REPO / "scripts" / "radeon-compat-env.sh"
PORT = REPO / "scripts" / "port"


# --------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------
def _tree(tmp_path: Path, version: str, warp: tuple[str, ...] = ()) -> Path:
    """A stand-in Isaac Sim tree: VERSION and one extscache/omni.warp.core-<v>+<build> folder per version."""
    root = tmp_path / f"isaac-{version}"
    (root / "extscache").mkdir(parents=True)
    (root / "exts").mkdir()
    (root / "VERSION").write_text(f"{version}-rc.1+release.1.abcdef.gl\n")
    for v in warp:
        (root / "extscache" / f"omni.warp.core-{v}+lx64").mkdir()
    return root


def _bash(script: str, env: dict[str, str] | None = None) -> str:
    """Run a bash snippet with a clean Warp state plus `env`; return its stdout."""
    full = {k: v for k, v in os.environ.items() if not k.startswith("ISAAC_RADEON_WARP")}
    full.update(env or {})
    proc = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=full, timeout=60)
    assert proc.returncode == 0, proc.stderr[-2000:]
    return proc.stdout


def _launch_warp(isaac: Path, env: dict[str, str] | None = None, prefix: str = "") -> str:
    """The omni.warp.core version the bridge's own launch arguments enable for this tree."""
    out = _bash(
        f'{prefix}source "{COMMON_ENV}"; isaac_radeon_add_ext_folders "{isaac}"; '
        'printf "%s\\n" "${ISAAC_RADEON_EXT_ARGS[@]}"',
        env,
    )
    found = re.findall(r"^omni\.warp\.core-(.+)$", out, flags=re.M)
    assert len(found) == 1, out
    return found[0]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"port_{name}", PORT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------------------------------
# scripts/common-env.sh: release and Warp detection
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "text, expected",
    [
        ("6.2.0-rc.14+release.1.abc.gl", "6.2"),
        ("6.0.1", "6.0"),
        ("10.11.3-alpha", "10.11"),
        ("not a version", ""),
    ],
)
def test_minor_version_from_version_file(tmp_path, text, expected):
    (tmp_path / "VERSION").write_text(text + "\n")
    out = _bash(f'source "{COMMON_ENV}"; isaac_radeon_isaac_minor_version "{tmp_path}"')
    assert out.strip() == expected


def test_minor_version_is_empty_without_a_version_file(tmp_path):
    assert _bash(f'source "{COMMON_ENV}"; isaac_radeon_isaac_minor_version "{tmp_path}"').strip() == ""


@pytest.mark.parametrize(
    "shipped, expected",
    [
        ((), ""),
        (("1.17.0",), "1.17.0"),
        (("1.12.0", "1.13.0"), "1.13.0"),
        (("1.9.0", "1.17.0", "1.10.2"), "1.17.0"),  # version order, not text order
    ],
)
def test_shipped_warp_version_takes_the_highest(tmp_path, shipped, expected):
    isaac = _tree(tmp_path, "6.2.0", shipped)
    out = _bash(f'source "{COMMON_ENV}"; isaac_radeon_shipped_warp_version "{isaac}"')
    assert out.strip() == expected


def test_default_warp_follows_the_release(tmp_path):
    assert _launch_warp(_tree(tmp_path, "6.0.1", ("1.13.0",))) == "1.12.0"  # the validated pin for 6.0.x
    assert _launch_warp(_tree(tmp_path, "6.2.0", ("1.17.0",))) == "1.17.0"  # what the tree ships
    assert _launch_warp(_tree(tmp_path, "6.3.0", ())) == "1.12.0"  # nothing shipped: the fallback


def test_explicit_warp_version_is_kept_on_every_release(tmp_path):
    env = {"ISAAC_RADEON_WARP_VERSION": "1.12.0"}
    assert _launch_warp(_tree(tmp_path, "6.2.0", ("1.17.0",)), env) == "1.12.0"
    assert _launch_warp(_tree(tmp_path, "6.0.1", ("1.13.0",)), {"ISAAC_RADEON_WARP_VERSION": "1.13.0"}) == "1.13.0"


def test_explicit_warp_version_beats_an_inherited_defaulted_flag(tmp_path):
    """A parent shell that defaulted must not make a child's explicit pin look like a default."""
    isaac = _tree(tmp_path, "6.2.0", ("1.17.0",))
    env = {"ISAAC_RADEON_WARP_VERSION": "1.12.0", "ISAAC_RADEON_WARP_VERSION_DEFAULTED": "1"}
    assert _launch_warp(isaac, env) == "1.12.0"


def test_a_default_is_not_inherited_by_child_processes(tmp_path):
    """Parent sources common-env.sh with no pin; the child must see neither the default nor the flag."""
    out = _bash(
        f'source "{COMMON_ENV}"; echo "parent=$ISAAC_RADEON_WARP_VERSION/$ISAAC_RADEON_WARP_VERSION_DEFAULTED"; '
        'bash -c \'echo "child=${ISAAC_RADEON_WARP_VERSION-unset}/${ISAAC_RADEON_WARP_VERSION_DEFAULTED-unset}"\''
    )
    assert "parent=1.12.0/1" in out
    assert "child=unset/unset" in out


def test_a_default_is_not_inherited_after_the_launch_arguments_resolved_it(tmp_path):
    isaac = _tree(tmp_path, "6.2.0", ("1.17.0",))
    out = _bash(
        f'source "{COMMON_ENV}"; isaac_radeon_add_ext_folders "{isaac}"; echo "parent=$ISAAC_RADEON_WARP_VERSION"; '
        'bash -c \'echo "child=${ISAAC_RADEON_WARP_VERSION-unset}"\''
    )
    assert "parent=1.17.0" in out
    assert "child=unset" in out


def test_child_of_a_defaulting_parent_can_pin_and_can_default(tmp_path):
    """The review's case, end to end: parent defaulted, one child pins 1.12.0, another sets nothing."""
    isaac = _tree(tmp_path, "6.2.0", ("1.17.0",))
    child = (
        f'source "{COMMON_ENV}"; isaac_radeon_add_ext_folders "{isaac}"; '
        'printf "%s\\n" "${ISAAC_RADEON_EXT_ARGS[@]}" | grep "^omni.warp.core-"'
    )
    out = _bash(
        f'source "{COMMON_ENV}"; export CHILD=\'{child}\'; '
        'echo "pinned=$(ISAAC_RADEON_WARP_VERSION=1.12.0 bash -c "$CHILD")"; echo "plain=$(bash -c "$CHILD")"'
    )
    assert "pinned=omni.warp.core-1.12.0" in out
    assert "plain=omni.warp.core-1.17.0" in out


def test_an_explicit_pin_reaches_child_processes(tmp_path):
    out = _bash(
        f'source "{COMMON_ENV}"; echo "flag=$ISAAC_RADEON_WARP_VERSION_DEFAULTED"; '
        'bash -c \'echo "child=${ISAAC_RADEON_WARP_VERSION-unset}"\'',
        {"ISAAC_RADEON_WARP_VERSION": "1.15.0"},
    )
    assert "flag=0" in out
    assert "child=1.15.0" in out


def test_registry_follows_the_release(tmp_path):
    for version, line in (("6.0.1", "6.0"), ("6.2.0", "6.2")):
        isaac = _tree(tmp_path, version, ("1.17.0",))
        out = _bash(
            f'source "{COMMON_ENV}"; isaac_radeon_add_ext_folders "{isaac}"; printf "%s\\n" "${{ISAAC_RADEON_EXT_ARGS[@]}}"'
        )
        names = re.findall(r"registries/\d+/name=isaacsim/prod/(\S+)", out)
        assert names == [line], out


# --------------------------------------------------------------------------------------------------
# scripts/radeon-compat-env.sh: the caller's Warp state survives, flag included
# --------------------------------------------------------------------------------------------------
_WARP_STATE = (
    'echo "state=${ISAAC_RADEON_WARP_VERSION-unset}/${ISAAC_RADEON_WARP_VERSION_DEFAULTED-unset}/'
    '$([[ "$(declare -p ISAAC_RADEON_WARP_VERSION 2>/dev/null)" == "declare -x"* ]] && echo exported || echo local)"'
)


def _after_configure(prefix: str, env: dict[str, str] | None = None) -> str:
    """The Warp state after what isaac_radeon_configure_runtime_env does around common-env.sh."""
    script = (
        f'{prefix}source "{COMPAT_ENV}"; isaac_radeon_warp_state_save; source "{COMMON_ENV}"; set +eu; '
        f"isaac_radeon_warp_state_restore; {_WARP_STATE}"
    )
    out = _bash(script, env)
    return re.search(r"^state=(.*)$", out, flags=re.M).group(1)


def test_compat_env_leaves_no_warp_state_when_the_caller_had_none():
    assert _after_configure("") == "unset/unset/local"


def test_compat_env_keeps_an_explicit_pin_explicit():
    assert _after_configure("", {"ISAAC_RADEON_WARP_VERSION": "1.15.0"}) == "1.15.0/0/exported"


def test_compat_env_ignores_a_stale_inherited_flag_on_an_explicit_pin():
    env = {"ISAAC_RADEON_WARP_VERSION": "1.15.0", "ISAAC_RADEON_WARP_VERSION_DEFAULTED": "1"}
    assert _after_configure("", env) == "1.15.0/0/exported"


def test_compat_env_keeps_a_default_a_default():
    """The caller sourced common-env.sh first: its value is a default and must stay one (not exported)."""
    assert _after_configure(f'source "{COMMON_ENV}"; set +eu; ') == "1.12.0/1/local"


def test_compat_env_configure_uses_the_save_and_restore_pair():
    body = COMPAT_ENV.read_text().split("isaac_radeon_configure_runtime_env() {", 1)[1]
    save, source, restore = (body.index(x) for x in ("isaac_radeon_warp_state_save", "scripts/common-env.sh\"", "isaac_radeon_warp_state_restore"))
    assert save < source < restore


# --------------------------------------------------------------------------------------------------
# scripts/port/sync_app_files.py
# --------------------------------------------------------------------------------------------------
def _audit_nvidia_prefixes() -> tuple[str, ...]:
    text = (REPO / "scripts" / "static-audit.sh").read_text()
    block = re.search(r"nvidia_prefixes = \((.*?)\n\)", text, flags=re.S).group(1)
    return tuple(re.findall(r'"([^"]+)"', block))


def test_sync_excludes_everything_the_audit_forbids():
    sync = _load("sync_app_files")
    audit = _audit_nvidia_prefixes()
    assert audit, "nvidia_prefixes not found in static-audit.sh"
    assert set(audit) <= set(sync.NVIDIA_ONLY_PREFIXES)
    assert "omni.kit.viewport.rtx" in sync.NVIDIA_ONLY_PREFIXES
    for name in (
        "omni.rtx.spg", "omni.hydra.rtx", "omni.kit.viewport.rtx", "omni.sensors.nv.lidar", "omni.replicator.nv",
        "isaacsim.sensors.rtx", "isaacsim.sensors.experimental.rtx.ui",
        "isaacsim.robot_motion.cumotion", "isaacsim.robot_motion.cumotion.examples",
    ):
        assert sync.is_nvidia_only(name), name
    for name in ("omni.hydra.pxr", "omni.physx", "isaacsim.robot_motion.controllers", "isaacsim.robot_motion.examples", "omni.usd"):
        assert not sync.is_nvidia_only(name), name


def test_no_compat_app_file_names_an_nvidia_only_extension_the_sync_would_refuse_to_add():
    assert "isaacsim.robot_motion.cumotion.examples" not in (REPO / "compat/apps/isaacsim.exp.full.kit").read_text()
    for kit in sorted((REPO / "compat" / "apps").glob("*.kit")):
        names = [n for n in re.findall(r'^"([^"]+)"\s*=', kit.read_text(), flags=re.M)]
        assert not [n for n in names if n.startswith("isaacsim.robot_motion.cumotion")], kit.name


def test_sync_deps_reads_every_dependency_table(tmp_path):
    sync = _load("sync_app_files")
    kit = tmp_path / "a.kit"
    kit.write_text(
        '[package]\ntitle = "x"\n\n[dependencies]\n"omni.usd" = {}\n"omni.physx" = { version = "=1.0.0" } # pinned\n'
        '# "omni.commented" = {}\n\n[dependencies."filter:platform"."linux-x86_64"]\n"omni.linux.only" = {}\n\n'
        '[settings]\n"not.a.dependency" = 1\n'
    )
    found = sync.deps(str(kit))
    assert set(found) == {"omni.usd", "omni.physx", "omni.linux.only"}
    assert found["omni.usd"][0] == "dependencies"
    assert found["omni.linux.only"][0].startswith("dependencies.")


def test_sync_plan_adds_removes_and_skips():
    sync = _load("sync_app_files")
    dep = lambda *names: {n: ("dependencies", f'"{n}" = {{}}') for n in names}
    d_old = dep("omni.usd", "isaacsim.cortex.behaviors")
    d_new = dep("omni.usd", "isaacsim.common", "omni.rtx.spg", "isaacsim.robot_motion.cumotion.examples", "omni.not.shipped")
    d_br = dep("omni.usd", "isaacsim.cortex.behaviors", "omni.gone", "isaac.radeon.own")
    have = {"omni.usd", "isaacsim.common", "omni.rtx.spg", "isaacsim.robot_motion.cumotion.examples", "isaac.radeon.own"}
    removed, gone, added, skipped = sync.plan(d_old, d_new, d_br, have)
    assert removed == ["isaacsim.cortex.behaviors"]
    assert gone == ["omni.gone"]
    assert added == ["isaacsim.common"]
    assert skipped == ["omni.rtx.spg", "isaacsim.robot_motion.cumotion.examples"]


def test_sync_rewrite_appends_before_the_next_table():
    sync = _load("sync_app_files")
    text = '[dependencies]\n"omni.usd" = {}\n"omni.old" = {}\n\n[settings]\nx = 1\n'
    out = sync.rewrite(text, {"omni.old"}, ['"omni.new" = {}'])
    assert out == '[dependencies]\n"omni.usd" = {}\n"omni.new" = {}\n\n[settings]\nx = 1\n'
    assert set(tomllib.loads(out)["dependencies"]) == {"omni.usd", "omni.new"}


@pytest.mark.parametrize("ending", ["", "\n", "\n\n"])
def test_sync_rewrite_keeps_additions_when_dependencies_is_the_last_table(ending):
    sync = _load("sync_app_files")
    text = '[package]\ntitle = "x"\n\n[dependencies]\n"omni.usd" = {}\n"omni.old" = {}' + ending
    out = sync.rewrite(text, {"omni.old"}, ['"omni.new" = {}', '"omni.newer" = {}'])
    assert set(tomllib.loads(out)["dependencies"]) == {"omni.usd", "omni.new", "omni.newer"}
    assert out.endswith('"omni.newer" = {}' + ending)


def test_sync_rewrite_only_drops_inside_dependency_tables():
    sync = _load("sync_app_files")
    text = '[dependencies]\n"omni.old" = {}\n\n[settings]\n"omni.old" = 1\n'
    out = sync.rewrite(text, {"omni.old"}, [])
    assert tomllib.loads(out) == {"dependencies": {}, "settings": {"omni.old": 1}}


def test_sync_dry_run_end_to_end(tmp_path, capsys):
    sync = _load("sync_app_files")
    old, new, bridge = tmp_path / "old", tmp_path / "new", tmp_path / "bridge"
    for root, version in ((old, "6.0.1"), (new, "6.2.0")):
        (root / "apps").mkdir(parents=True)
        (root / "exts").mkdir()
        (root / "VERSION").write_text(f"{version}-rc.1\n")
    for ext in ("omni.usd", "isaacsim.common", "isaacsim.robot_motion.cumotion.examples"):
        (new / "exts" / ext).mkdir()
    (old / "apps" / "isaacsim.exp.base.kit").write_text('[dependencies]\n"omni.usd" = {}\n"isaacsim.cortex.behaviors" = {}\n')
    (new / "apps" / "isaacsim.exp.base.kit").write_text(
        '[dependencies]\n"omni.usd" = {}\n"isaacsim.common" = {}\n"isaacsim.robot_motion.cumotion.examples" = {}\n'
    )
    (bridge / "compat" / "apps").mkdir(parents=True)
    target = bridge / "compat" / "apps" / "isaac.radeon.compat.base.kit"
    original = '[package]\nversion = "6.0.1"\n\n[dependencies]\n"omni.usd" = {}\n"isaacsim.cortex.behaviors" = {}\n'
    target.write_text(original)
    args = ["--old", str(old), "--new", str(new), "--bridge", str(bridge)]
    sync.main(args + ["--dry-run"])
    assert target.read_text() == original
    assert "NVIDIA-only left out ['isaacsim.robot_motion.cumotion.examples']" in capsys.readouterr().out
    sync.main(args)
    data = tomllib.loads(target.read_text())
    assert data["package"]["version"] == "6.2.0"
    assert set(data["dependencies"]) == {"omni.usd", "isaacsim.common"}


# --------------------------------------------------------------------------------------------------
# scripts/port/compare_load_logs.py and physx_kernel_inventory.py
# --------------------------------------------------------------------------------------------------
def test_log_signatures_ignore_times_numbers_paths_and_versions(tmp_path):
    logs = _load("compare_load_logs")
    a, b = tmp_path / "a.log", tmp_path / "b.log"
    a.write_text(
        "2026-01-01T00:00:01Z [1,234ms] [Error] [omni.x] failed to load /opt/isaac-6.0.1/exts/a.so (code 12)\n"
        "2026-01-01T00:00:02Z [2,000ms] [Warning] [omni.y] slow frame 16.6 ms\n"
        "2026-01-01T00:00:03Z [3,000ms] [Info] [omni.z] ignored\n"
    )
    b.write_text(
        "2026-06-06T09:09:09Z [9,999ms] [Error] [omni.x] failed to load /srv/isaac-6.2.0/exts/a.so (code 77)\n"
        "2026-06-06T09:09:10Z [10,500ms] [Error] [omni.x] a new kind of failure\n"
    )
    sa, sb = logs.signatures(str(a)), logs.signatures(str(b))
    assert {k[0] for k in sa} == {"Error", "Warning"}
    fresh = [k for k in sb if k not in sa]
    assert len(fresh) == 1 and "a new kind of failure" in fresh[0][1]


def test_log_started_extensions(tmp_path):
    logs = _load("compare_load_logs")
    log = tmp_path / "kit.log"
    log.write_text("[1.0s] [ext: omni.physx-110.4.4] startup\n[1.1s] [ext: omni.usd-1.19.11+abc] startup\nnoise\n")
    assert dict(logs.started(str(log))) == {"omni.physx": "110.4.4", "omni.usd": "1.19.11+abc"}


def test_log_compare_main_reports_what_is_new(tmp_path, capsys):
    logs = _load("compare_load_logs")
    a, b = tmp_path / "a.log", tmp_path / "b.log"
    a.write_text("[ext: omni.a-1.0.0] startup\n")
    b.write_text("[ext: omni.a-1.0.1] startup\n[ext: omni.b-2.0.0] startup\nx [Error] [m] something new\n")
    logs.main([str(a), str(b)])
    out = capsys.readouterr().out
    assert "only in new (1): omni.b" in out
    assert "Error: control 0 kinds, new 1 kinds; 1 only in new" in out


def test_kernel_inventory_lz4_literals_and_matches():
    inv = _load("physx_kernel_inventory")
    # token 0x50: 5 literals, no match (last sequence)
    assert inv.lz4_block(bytes([0x50]) + b"hello", 5) == b"hello"
    # 2 literals "ab", then a match of length 4+4=8 at offset 2 (overlapping copy), then end
    assert inv.lz4_block(bytes([0x24]) + b"ab" + bytes([0x02, 0x00]), 10) == b"ababababab"


def test_contact_probe_has_no_dead_time_step_assignment():
    text = (PORT / "contact_friction_probe.py").read_text()
    assert len(re.findall(r"^dt\s*=", text, flags=re.M)) == 1
