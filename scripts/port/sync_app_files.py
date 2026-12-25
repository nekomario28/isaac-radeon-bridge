#!/usr/bin/env python3
"""Carry NVIDIA's own app-file changes between two Isaac Sim releases over to the bridge's app files.

    sync_app_files.py --old OLD_ISAAC_ROOT --new NEW_ISAAC_ROOT --bridge BRIDGE_CHECKOUT [--dry-run]

The bridge's compat/apps/*.kit were derived from Isaac Sim 6.0.1's apps/*.kit. For each pair
(NVIDIA file, bridge file) the dependencies NVIDIA removed are removed, the ones NVIDIA added are added
unless they are NVIDIA-only (RTX, CUDA) or missing from the new tree, and the version strings follow the new release.
A dependency the bridge names that the new tree no longer has is removed in any case. Settings are left
alone: the bridge's renderer settings are its own.
"""
import argparse, os, re

PAIRS = [  # NVIDIA app file -> bridge app file
    ("isaacsim.exp.base.kit", "isaac.radeon.compat.base.kit"),
    ("isaacsim.exp.full.kit", "isaacsim.exp.full.kit"),
    ("isaacsim.exp.full.newton.kit", "isaacsim.exp.full.newton.kit"),
    ("isaacsim.exp.full.fabric.kit", "isaacsim.exp.full.fabric.kit"),
    ("isaacsim.exp.full.streaming.kit", "isaacsim.exp.full.streaming.kit"),
    ("isaacsim.exp.base.python.kit", "isaacsim.exp.base.python.kit"),
]
# Extensions that need NVIDIA hardware (RTX renderer, CUDA-only libraries). The first seven are
# `nvidia_prefixes` in scripts/static-audit.sh, which forbids them in apps/*.kit; tests keep the two in step.
NVIDIA_ONLY_PREFIXES = (
    "omni.hydra.rtx", "omni.rtx", "omni.sensors.nv", "omni.replicator.nv",
    "isaacsim.sensors.rtx", "isaacsim.sensors.experimental.rtx",
    "isaacsim.robot_motion.cumotion",
    "omni.kit.viewport.rtx",
)
DEP = re.compile(r'^"([^"]+)"\s*=\s*(.*)$')


def is_nvidia_only(name):
    return name.startswith(NVIDIA_ONLY_PREFIXES)


def deps(path):
    out, section = {}, None
    for line in open(path, encoding="utf-8"):
        s = line.split("#")[0].strip()
        m = re.match(r"^\[(.+)\]$", s)
        if m:
            section = m.group(1); continue
        if section and section.startswith("dependencies"):
            m = DEP.match(s)
            if m: out[m.group(1)] = (section, line.rstrip("\n"))
    return out


def tree_extensions(isaac, bridge):
    names = set()
    for d in ("exts", "extscache", "extsDeprecated", "extsInternal", "extsUser", "apps", "kit/exts", "kit/extscore", "kit/apps"):
        full = os.path.join(isaac, d)
        if not os.path.isdir(full): continue
        for e in os.listdir(full):
            m = re.match(r"^(.+?)-(\d+\.\d[^/]*)$", e)
            names.add(m.group(1) if m else (e[:-4] if e.endswith(".kit") else e))
    for d in ("extensions", "compat/apps", "apps"):
        full = os.path.join(bridge, d)
        if os.path.isdir(full):
            names.update(e[:-4] if e.endswith(".kit") else e for e in os.listdir(full))
    return names


def plan(d_old, d_new, d_br, have):
    """What to do to one bridge app file: (removed_by_nvidia, gone_from_tree, added, skipped_nvidia_only)."""
    removed_by_nvidia = [n for n in d_old if n not in d_new and n in d_br]
    gone_from_tree = [n for n in d_br if n not in have and n not in removed_by_nvidia]
    added = [n for n in d_new if n not in d_old and n not in d_br and not is_nvidia_only(n) and n in have]
    skipped = [n for n in d_new if n not in d_old and is_nvidia_only(n)]
    return removed_by_nvidia, gone_from_tree, added, skipped


def rewrite(text, drop, added_lines):
    """The app file's text without the dependencies in `drop` and with `added_lines` appended to the plain
    [dependencies] table, also when that table is the last one in the file."""
    out, section, inserted = [], None, False

    def flush():
        tail = []
        while out and out[-1].strip() == "": tail.append(out.pop())
        out.extend(added_lines)
        return tail

    for line in text.split("\n"):
        s = line.split("#")[0].strip()
        m = re.match(r"^\[(.+)\]$", s)
        if m:
            if section == "dependencies" and not inserted:    # leaving the plain [dependencies] table
                flush(); out.append(""); inserted = True
            section = m.group(1)
        m = DEP.match(s)
        if section and section.startswith("dependencies") and m and m.group(1) in drop:
            continue
        out.append(line)
    if section == "dependencies" and not inserted:            # [dependencies] was the last table
        out.extend(reversed(flush()))
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True); ap.add_argument("--new", required=True); ap.add_argument("--bridge", required=True)
    ap.add_argument("--registry-ok", default="omni.hydra.pxr,omni.kit.compatibility_mode,omni.kit.viewport.pxr",
                    help="extensions the bridge takes from Kit's registry (not in the tree, still wanted)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    old_ver = open(os.path.join(a.old, "VERSION")).read().split("-")[0].strip()
    new_ver = open(os.path.join(a.new, "VERSION")).read().split("-")[0].strip()
    have = tree_extensions(a.new, a.bridge) | set(a.registry_ok.split(","))

    for nv_name, br_name in PAIRS:
        nv_old, nv_new = os.path.join(a.old, "apps", nv_name), os.path.join(a.new, "apps", nv_name)
        br = os.path.join(a.bridge, "compat/apps", br_name)
        if not (os.path.exists(nv_old) and os.path.exists(nv_new) and os.path.exists(br)):
            print(f"{br_name}: skipped (a file of the pair is missing)"); continue
        d_old, d_new, d_br = deps(nv_old), deps(nv_new), deps(br)
        removed_by_nvidia, gone_from_tree, added, skipped = plan(d_old, d_new, d_br, have)
        added_lines = [d_new[n][1].strip() for n in added if d_new[n][0] == "dependencies"]
        text = rewrite(open(br, encoding="utf-8").read(), set(removed_by_nvidia) | set(gone_from_tree), added_lines)
        text = text.replace(f'"{old_ver}"', f'"{new_ver}"')
        print(f"{br_name}: -{len(removed_by_nvidia)} removed by NVIDIA {removed_by_nvidia}, -{len(gone_from_tree)} no longer in the tree "
              f"{gone_from_tree}, +{len(added_lines)} added {added}, NVIDIA-only left out {skipped}")
        if not a.dry_run:
            open(br, "w", encoding="utf-8").write(text)

    # the remaining app files only carry the version string
    for f in sorted(os.listdir(os.path.join(a.bridge, "compat/apps"))):
        if not f.endswith(".kit") or f in {b for _, b in PAIRS}: continue
        p = os.path.join(a.bridge, "compat/apps", f)
        t = open(p, encoding="utf-8").read()
        if f'"{old_ver}"' in t and not a.dry_run:
            open(p, "w", encoding="utf-8").write(t.replace(f'"{old_ver}"', f'"{new_ver}"'))
            print(f"{f}: version {old_ver} -> {new_ver}")


if __name__ == "__main__":
    main()
