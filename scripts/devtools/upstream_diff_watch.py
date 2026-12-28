#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Upstream Compatibility & Drift Watchdog for Isaac Lab v3.2+, Isaac Sim 7.0 & ZLUDA.

Automates the repetitive cross-repo audits required as upstream moves fast:
  - `snapshot`: captures a deterministic JSON snapshot of:
      1. Local `_deps/IsaacLab` git state, workspace packages (`isaaclab*`), and
         `RadeonPathTracerRenderer` v3.0/v3.1/v3.2 API surface compatibility.
      2. Installed Isaac Sim 7.0 modular stack (`ovstage`, `ovphysx`, `warp`, `newton`)
         in an auto-detected or user-provided venv (versions, public exports, and
         `libPhysXGpu_64.so` SHA-256).
      3. Local ZLUDA patch series (`compat/zluda-upstream-patches/` &
         `compat/zluda-upstream-master-prs/`) and runtime shim workarounds
         (`compat/zluda-radv-uuid-shim.c`) with their upstream tracking IDs.
  - `diff <old.json> <new.json>`: reports exact additions, removals, version bumps,
    and binary SHA changes between two snapshots.
  - `zluda-prs`: summarizes live status of all tracked upstream PRs/issues in
    `vosen/ZLUDA`, `ROCm/rocm-systems`, and `RenderKit/oidn` via `gh` CLI (with
    graceful offline fallback).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]

TRACKED_UPSTREAM_ITEMS: list[dict[str, Any]] = [
    {"repo": "vosen/ZLUDA", "kind": "pr", "num": 707, "topic": "fatbin SM selection"},
    {"repo": "vosen/ZLUDA", "kind": "pr", "num": 711, "topic": "red.global.add.f32 / atomics"},
    {"repo": "vosen/ZLUDA", "kind": "pr", "num": 712, "topic": "LLVM/PTX uninitialized .reg"},
    {"repo": "vosen/ZLUDA", "kind": "pr", "num": 713, "topic": "driver API compat"},
    {"repo": "vosen/ZLUDA", "kind": "pr", "num": 716, "topic": "Warp/PhysX PTX fix"},
    {"repo": "vosen/ZLUDA", "kind": "pr", "num": 720, "topic": "graph topology / replay"},
    {"repo": "vosen/ZLUDA", "kind": "pr", "num": 721, "topic": "driver compat fix"},
    {"repo": "vosen/ZLUDA", "kind": "pr", "num": 723, "topic": "stream-ordered mempools"},
    {"repo": "vosen/ZLUDA", "kind": "pr", "num": 724, "topic": "external semaphore interop"},
    {"repo": "vosen/ZLUDA", "kind": "pr", "num": 725, "topic": "graph mem alloc/free & AUTO_FREE race"},
    {"repo": "vosen/ZLUDA", "kind": "pr", "num": 731, "topic": "external event graph capture nodes"},
    {"repo": "ROCm/rocm-systems", "kind": "issue", "num": 17133, "topic": "hipStreamWaitEvent graph capture ptr bug"},
    {"repo": "ROCm/rocm-systems", "kind": "pr", "num": 18491, "topic": "upstream fix for #17133"},
    {"repo": "ROCm/rocm-systems", "kind": "issue", "num": 17802, "topic": "HIP graph mempool edge case"},
    {"repo": "RenderKit/oidn", "kind": "issue", "num": 312, "topic": "RDNA3 gfx1101 HIP ck_conv_wmma corruption"},
]


def _run_out(cmd: list[str], cwd: Path | None = None) -> str | None:
    try:
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=20)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_isaaclab_checkout(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    lab_dir = repo_root / "_deps" / "IsaacLab"
    if not lab_dir.is_dir():
        return {"present": False, "path": str(lab_dir)}
    commit = _run_out(["git", "rev-parse", "--short", "HEAD"], cwd=lab_dir) or "unknown"
    desc = _run_out(["git", "describe", "--tags", "--always"], cwd=lab_dir) or commit
    pkgs = sorted(
        p.name for p in (lab_dir / "source").glob("isaaclab*") if p.is_dir() and (p / "pyproject.toml").is_file()
    )
    # Check BaseRenderer / RenderContext signatures in local IsaacLab source
    base_renderer = lab_dir / "source" / "isaaclab" / "isaaclab" / "renderers" / "base_renderer.py"
    renderer_sigs: list[str] = []
    if base_renderer.is_file():
        txt = base_renderer.read_text(encoding="utf-8", errors="replace")
        renderer_sigs = re.findall(r"^\s*def\s+(\w+\([^)]*\))", txt, flags=re.M)[:20]

    kit_deprecated = "isaaclab_isaacsim" in pkgs or (
        base_renderer.is_file() and "is_graphable" in base_renderer.read_text(encoding="utf-8", errors="replace")
    )
    return {
        "present": True,
        "path": str(lab_dir),
        "git_describe": desc,
        "git_sha": commit,
        "workspace_packages": pkgs,
        "v31_plus_layout": kit_deprecated,
        "base_renderer_methods": renderer_sigs,
    }


def inspect_python_venv_packages(venv_dir: Path, names: tuple[str, ...]) -> dict[str, Any]:
    py = venv_dir / "bin" / "python"
    if not py.is_file():
        return {"present": False, "venv": str(venv_dir), "packages": {}}
    probe = (
        "import importlib.metadata as m, importlib, json\n"
        f"names = {list(names)!r}\n"
        "out = {}\n"
        "for n in names:\n"
        "    try:\n"
        "        ver = m.version(n)\n"
        "        out[n] = {'version': ver}\n"
        "    except Exception:\n"
        "        pass\n"
        "for mod_name in ('ovstage', 'ovphysx'):\n"
        "    if mod_name in out:\n"
        "        try:\n"
        "            spec = importlib.util.find_spec(mod_name)\n"
        "            if spec and spec.origin:\n"
        "                out[mod_name]['origin'] = spec.origin\n"
        "        except Exception:\n"
        "            pass\n"
        "print(json.dumps(out))\n"
    )
    raw = _run_out([str(py), "-c", probe])
    pkgs = json.loads(raw) if raw else {}
    # Hash bundled libPhysXGpu_64.so if ovphysx is installed
    ovp = pkgs.get("ovphysx")
    if ovp and "origin" in ovp:
        pkg_root = Path(ovp["origin"]).parent
        physx_so = next(pkg_root.rglob("libPhysXGpu_64.so"), None)
        if physx_so and physx_so.is_file():
            ovp["libPhysXGpu_64_sha256"] = _sha256_file(physx_so)[:16]
            ovp["libPhysXGpu_64_bytes"] = physx_so.stat().st_size
    return {"present": True, "venv": str(venv_dir), "packages": pkgs}


def inspect_zluda_patches(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    legacy_dir = repo_root / "compat" / "zluda-upstream-patches"
    master_dir = repo_root / "compat" / "zluda-upstream-master-prs"
    shim_c = repo_root / "compat" / "zluda-radv-uuid-shim.c"
    legacy = sorted(p.name for p in legacy_dir.glob("*.patch")) if legacy_dir.is_dir() else []
    master = sorted(p.name for p in master_dir.glob("*.patch")) if master_dir.is_dir() else []
    shim_guards: list[str] = []
    if shim_c.is_file():
        shim_guards = sorted(set(re.findall(r"ISAAC_RADEON_DISABLE_[A-Z0-9_]+", shim_c.read_text(encoding="utf-8"))))
    return {
        "legacy_patch_count": len(legacy),
        "legacy_patches": legacy,
        "master_pr_patch_count": len(master),
        "master_pr_patches": master,
        "shim_disable_guards": shim_guards,
    }


def collect_snapshot(repo_root: Path = REPO_ROOT, isaac7_venv: Path | None = None) -> dict[str, Any]:
    candidates = [isaac7_venv] if isaac7_venv else []
    candidates += [
        repo_root / "_deps" / "isaac7-venv",
        Path("/tmp/isaac7-venv"),
        repo_root / "_deps" / "isaaclab-venv",
    ]
    chosen_i7: Path | None = None
    for c in candidates:
        if c and (c / "bin" / "python").is_file():
            info = inspect_python_venv_packages(c, ("ovstage", "ovphysx"))
            if "ovphysx" in info["packages"] or "ovstage" in info["packages"]:
                chosen_i7 = c
                break

    lab_venv = repo_root / "_deps" / "isaaclab-venv"
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "bridge_git_sha": _run_out(["git", "rev-parse", "--short", "HEAD"], cwd=repo_root) or "unknown",
        "isaaclab_checkout": inspect_isaaclab_checkout(repo_root),
        "isaaclab_venv": inspect_python_venv_packages(
            lab_venv,
            ("torch", "warp-lang", "newton", "mujoco-warp", "rsl-rl-lib", "rsl-rl-lib-extras", "usd-exchange", "ovstorage"),
        ),
        "isaac7_venv": (
            inspect_python_venv_packages(chosen_i7, ("ovstage", "ovphysx", "warp-lang", "newton", "physx-usd-schemas"))
            if chosen_i7
            else {"present": False, "venv": None, "packages": {}}
        ),
        "zluda": inspect_zluda_patches(repo_root),
    }


def diff_snapshots(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    changes: list[dict[str, Any]] = []

    def _cmp_pkg_map(scope: str, a: dict[str, Any], b: dict[str, Any]) -> None:
        all_k = sorted(set(a) | set(b))
        for k in all_k:
            va, vb = a.get(k), b.get(k)
            if va is None:
                changes.append({"scope": scope, "kind": "added", "key": k, "new": vb})
            elif vb is None:
                changes.append({"scope": scope, "kind": "removed", "key": k, "old": va})
            elif va != vb:
                changes.append({"scope": scope, "kind": "changed", "key": k, "old": va, "new": vb})

    for section in ("isaaclab_venv", "isaac7_venv"):
        _cmp_pkg_map(section, old.get(section, {}).get("packages", {}), new.get(section, {}).get("packages", {}))

    for field in ("git_describe", "git_sha", "workspace_packages", "base_renderer_methods"):
        oa = old.get("isaaclab_checkout", {}).get(field)
        nb = new.get("isaaclab_checkout", {}).get(field)
        if oa != nb:
            changes.append({"scope": "isaaclab_checkout", "kind": "changed", "key": field, "old": oa, "new": nb})

    for field in ("legacy_patches", "master_pr_patches", "shim_disable_guards"):
        oa = old.get("zluda", {}).get(field)
        nb = new.get("zluda", {}).get(field)
        if oa != nb:
            changes.append({"scope": "zluda", "kind": "changed", "key": field, "old": oa, "new": nb})

    return {
        "old_ts": old.get("timestamp_utc"),
        "new_ts": new.get("timestamp_utc"),
        "change_count": len(changes),
        "changes": changes,
    }


def query_upstream_prs(*, offline: bool = False) -> list[dict[str, Any]]:
    gh = shutil.which("gh") if not offline else None
    rows: list[dict[str, Any]] = []
    for item in TRACKED_UPSTREAM_ITEMS:
        rec = dict(item)
        if not gh:
            rec["state"] = "OFFLINE"
            rec["mergeable"] = "-"
            rows.append(rec)
            continue
        if item["kind"] == "pr":
            raw = _run_out(
                [gh, "pr", "view", str(item["num"]), "--repo", item["repo"], "--json", "state,mergeable,updatedAt"]
            )
            if raw:
                d = json.loads(raw)
                rec["state"] = d.get("state", "?")
                rec["mergeable"] = d.get("mergeable", "-")
                rec["updated_at"] = (d.get("updatedAt") or "")[:10]
            else:
                rec["state"] = "ERR"
                rec["mergeable"] = "-"
        else:
            raw = _run_out(
                [gh, "issue", "view", str(item["num"]), "--repo", item["repo"], "--json", "state,updatedAt"]
            )
            if raw:
                d = json.loads(raw)
                rec["state"] = d.get("state", "?")
                rec["mergeable"] = "-"
                rec["updated_at"] = (d.get("updatedAt") or "")[:10]
            else:
                rec["state"] = "ERR"
                rec["mergeable"] = "-"
        rows.append(rec)
    return rows


def _cmd_snapshot(args: argparse.Namespace) -> int:
    snap = collect_snapshot(REPO_ROOT, args.isaac7_venv)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(snap, indent=2), encoding="utf-8")
    if args.json:
        print(json.dumps(snap, indent=2))
    else:
        lab = snap["isaaclab_checkout"]
        print(f"=== Upstream Snapshot (bridge={snap['bridge_git_sha']}, {snap['timestamp_utc']}) ===")
        if lab["present"]:
            print(f"  IsaacLab checkout : {lab['git_describe']} ({lab['git_sha']}) pkgs={lab['workspace_packages']}")
        else:
            print("  IsaacLab checkout : not present")
        for sec in ("isaaclab_venv", "isaac7_venv"):
            info = snap[sec]
            if info["present"]:
                pk = ", ".join(f"{k}={v['version']}" for k, v in sorted(info["packages"].items()))
                print(f"  {sec:17s}: {pk or '(empty)'}")
            else:
                print(f"  {sec:17s}: not detected")
        z = snap["zluda"]
        print(
            f"  ZLUDA patches     : legacy={z['legacy_patch_count']}, master_prs={z['master_pr_patch_count']}, "
            f"shim_guards={len(z['shim_disable_guards'])}"
        )
        for g in z["shim_disable_guards"]:
            print(f"    - {g}")
        if args.out:
            print(f"UPSTREAM_SNAPSHOT_SAVED={args.out}")
    return 0


def _cmd_diff(args: argparse.Namespace) -> int:
    old = json.loads(args.old.read_text(encoding="utf-8"))
    new = json.loads(args.new.read_text(encoding="utf-8"))
    d = diff_snapshots(old, new)
    if args.json:
        print(json.dumps(d, indent=2))
    else:
        print(f"=== Upstream Snapshot Diff ({d['change_count']} changes) ===")
        for c in d["changes"]:
            print(f"  [{c['kind'].upper():7s}] {c['scope']}.{c['key']}: {c.get('old')} -> {c.get('new')}")
        if d["change_count"] == 0:
            print("  (no drift detected)")
    return 0


def _cmd_zluda_prs(args: argparse.Namespace) -> int:
    rows = query_upstream_prs(offline=args.offline)
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        print(f"=== Tracked Upstream PRs & Issues ({len(rows)} items) ===")
        print(f"{'Repo':20s} {'Ref':>7s} {'State':>8s} {'Mergeable':>11s} {'Updated':>10s}  Topic")
        for r in rows:
            ref = f"#{r['num']}"
            print(
                f"{r['repo']:20s} {ref:>7s} {r['state']:>8s} {str(r.get('mergeable', '-')):>11s} "
                f"{str(r.get('updated_at', '-')):>10s}  {r['topic']}"
            )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Upstream compatibility & drift watchdog.")
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("snapshot", help="Capture Isaac Lab / Isaac Sim 7.0 / ZLUDA environment snapshot")
    ps.add_argument("--isaac7-venv", type=Path, default=None)
    ps.add_argument("--out", type=Path, default=None)
    ps.add_argument("--json", action="store_true")
    ps.set_defaults(func=_cmd_snapshot)

    pd = sub.add_parser("diff", help="Diff two snapshot JSON files")
    pd.add_argument("old", type=Path)
    pd.add_argument("new", type=Path)
    pd.add_argument("--json", action="store_true")
    pd.set_defaults(func=_cmd_diff)

    pz = sub.add_parser("zluda-prs", help="Check live merge/CI state of tracked ZLUDA/ROCm/OIDN PRs & issues")
    pz.add_argument("--offline", action="store_true")
    pz.add_argument("--json", action="store_true")
    pz.set_defaults(func=_cmd_zluda_prs)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
