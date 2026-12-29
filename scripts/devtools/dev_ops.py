#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Low-token, high-velocity developer operations: `quiet`, `check`, and `brief`.

Designed to keep both human terminal output and AI agent context/quota usage minimal:
  - `quiet <cmd...>`: archive full raw output to `.dev-runs/logs/<ts>.log`, strip known
    noisy banners (Isaac Sim S3/Hub, FFmpeg build config, ROCm experimental warnings),
    and print only structured markers (`*_VERIFY=`, `*_DONE=`, `*_PASS`, `HD_RADEON_GPU_PROFILE=`)
    plus concise failure context on non-zero exit.
  - `check [--staged|--base <ref>]`: inspect `git diff` and run only the exact minimal
    verification gates needed for the touched paths (~1-4 s instead of 30 s full audit).
  - `brief`: emit a dense <=35-line cold-start repo briefing (git HEAD, dirty tree,
    canonical receipts, latest experiment ledger rows, and top dev commands) so new
    agent threads start with near-zero context overhead.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
LOGS_DIR = REPO_ROOT / ".dev-runs" / "logs"

_NOISE_PATTERNS = [
    re.compile(r"^I: (Initializing Version|Client ID:|ThreadId\(|Not using Hub|Successfully created S3|Using CloudFront)"),
    re.compile(r"^Serving remote assets from the local cache"),
    re.compile(r"^ffmpeg version |^\s+built with |^\s+configuration:|^\s+lib(av|sw)"),
    re.compile(r"UserWarning: (Flash|Mem) Efficient attention on Current AMD GPU is still experimental"),
    re.compile(r"^\s*attn_output = scaled_dot_product_attention\("),
    re.compile(r"FutureWarning: Newton shape color replacement is enabled"),
    re.compile(r"^\s*replace_newton_builder_shape_colors\("),
    re.compile(r"^Failed to get root com velocity\. If the articulation is fixed"),
    re.compile(r"^MESA_VK_DEVICE_SELECT="),
]

_SIGNAL_PATTERN = re.compile(
    r"([A-Z][A-Z0-9_]{2,}=(PASS|FAIL|OK|DRIFT|APPLIED|\{|\S+)|"
    r"^\d+ passed|^Ran \d+ tests|^All checks passed!|^FAILED|^ERROR:|Traceback|AssertionError|"
    r"^\[COLLECT\]|^\[TRAIN\]|^\[EVAL\]|^\s*T\d+:)"
)


def is_noise_line(line: str) -> bool:
    s = line.rstrip("\r\n")
    return any(p.search(s) for p in _NOISE_PATTERNS)


def filter_output(raw_text: str, *, exit_code: int, tail_on_fail: int = 30) -> tuple[list[str], int]:
    """Return `(kept_lines, dropped_noise_count)` for concise display."""
    raw_lines = raw_text.splitlines()
    clean_lines: list[str] = []
    dropped = 0
    for ln in raw_lines:
        if is_noise_line(ln):
            dropped += 1
            continue
        clean_lines.append(ln)

    signals = [ln for ln in clean_lines if _SIGNAL_PATTERN.search(ln)]
    if exit_code == 0:
        if signals:
            return signals[-40:], dropped
        return [ln for ln in clean_lines if ln.strip()][-15:], dropped

    # Non-zero exit: preserve signal lines plus the last `tail_on_fail` clean lines
    tail = [ln for ln in clean_lines if ln.strip()][-tail_on_fail:]
    merged: list[str] = []
    seen: set[str] = set()
    for ln in signals[-15:] + tail:
        if ln not in seen or ln.startswith(("Traceback", "  File ")):
            merged.append(ln)
            seen.add(ln)
    return merged, dropped


def run_quiet(cmd: list[str], *, cwd: Path = REPO_ROOT, log_dir: Path = LOGS_DIR) -> int:
    if not cmd:
        print("quiet: missing command", file=sys.stderr)
        return 2
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", Path(cmd[0]).name)[:32]
    log_path = log_dir / f"{ts}_{slug}.log"

    t0 = time.perf_counter()
    env = os.environ.copy()
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    env.setdefault("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    proc = subprocess.run(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    wall_s = time.perf_counter() - t0
    log_path.write_text(proc.stdout or "", encoding="utf-8")

    kept, dropped = filter_output(proc.stdout or "", exit_code=proc.returncode)
    status = "OK" if proc.returncode == 0 else f"FAIL(rc={proc.returncode})"
    print(f"QUIET_RUN={status} wall_s={wall_s:.2f} raw_lines={len((proc.stdout or '').splitlines())} filtered={dropped} log={log_path.relative_to(cwd) if log_path.is_relative_to(cwd) else log_path}")
    for ln in kept:
        print(ln)
    return proc.returncode


def detect_changed_files(root: Path = REPO_ROOT, *, staged: bool = False, base: str | None = None) -> list[str]:
    files: set[str] = set()
    if base:
        out = subprocess.check_output(["git", "diff", "--name-only", f"{base}...HEAD"], cwd=root, text=True)
        files.update(x.strip() for x in out.splitlines() if x.strip())
    elif staged:
        out = subprocess.check_output(["git", "diff", "--cached", "--name-only"], cwd=root, text=True)
        files.update(x.strip() for x in out.splitlines() if x.strip())
    else:
        for args in (["git", "diff", "--name-only"], ["git", "diff", "--cached", "--name-only"], ["git", "ls-files", "--others", "--exclude-standard"]):
            out = subprocess.check_output(args, cwd=root, text=True)
            files.update(x.strip() for x in out.splitlines() if x.strip())
    return sorted(files)


def plan_checks_for_files(changed: list[str], root: Path = REPO_ROOT) -> list[tuple[str, list[str]]]:
    """Map changed repo-relative paths to the minimal fast verification plan."""
    if not changed:
        return []

    steps: list[tuple[str, list[str]]] = []
    py_lint: set[str] = set()
    sh_syntax: set[str] = set()
    pytest_targets: set[str] = set()
    need_shaders = False
    need_shader_xray = False
    need_receipt_sync = False

    for f in changed:
        if f.endswith(".py") and (root / f).is_file():
            py_lint.add(f)
        if f.endswith(".sh") and (root / f).is_file():
            sh_syntax.add(f)
        if f.startswith("shaders/"):
            need_shaders = True
            need_shader_xray = True
        if f.startswith("plugins/hdRadeonPathTracer/"):
            need_shader_xray = True
            pytest_targets.add("tests/test_pathtracer_v8_rtxrt2.py")
            if f.endswith("pt_gaussian_splat.cpp"):
                pytest_targets.add("tests/test_pathtracer_3dgs.py")
            if f.endswith("radeon_pathtracer_capi.h"):
                pytest_targets.add("tests/test_pathtracer_v73_and_sdg.py")
                pytest_targets.add("tests/test_pathtracer_3dgs.py")
        if f.startswith("shaders/radeon-pathtracer-gs-") or f.endswith("gaussian_splat.glsl"):
            pytest_targets.add("tests/test_pathtracer_3dgs.py")
        if f.startswith("scripts/devtools/"):
            pytest_targets.add("tests/test_devtools.py")
        if f in ("scripts/demo-isaaclab-lerobot-vla.py", "tests/test_isaaclab_lerobot_vla.py") or f.startswith(
            "compat/python/vla_demo/"
        ):
            pytest_targets.add("tests/test_isaaclab_lerobot_vla.py")
        if f.endswith("radeon_3dgs.py") or f.endswith("probe-pathtracer-3dgs.py"):
            pytest_targets.add("tests/test_pathtracer_3dgs.py")
        if f.startswith("compat/"):
            pytest_targets.add("tests/test_pathtracer_v73_and_sdg.py")
            pytest_targets.add("tests/test_strix_halo_rocm10_and_lab_kit.py")
        if f.startswith("tests/") and f.endswith(".py") and (root / f).is_file():
            pytest_targets.add(f)
        if f in ("README.md", "benchmarks/receipts.json") or f.startswith("docs/"):
            need_receipt_sync = True

    if sh_syntax:
        steps.append(("bash-syntax", ["bash", "-n", *sorted(sh_syntax)]))
    if need_shaders:
        steps.append(("shaders-compile", ["python3", "-B", "scripts/devtools/shader_lab.py", "compile"]))
    if need_shader_xray:
        steps.append(("shader-xray", ["python3", "-B", "scripts/devtools/code_xray.py", "shaders", "--check"]))
    if need_receipt_sync:
        steps.append(("receipt-sync", ["python3", "-B", "scripts/devtools/sync_receipts.py", "--check"]))
    if pytest_targets:
        existing = [t for t in sorted(pytest_targets) if (root / t).is_file()]
        if existing:
            steps.append(("pytest", ["pytest", "-q", *existing]))
    if py_lint:
        steps.append(("ruff", ["ruff", "check", *sorted(py_lint)]))
    return steps


def run_check(root: Path = REPO_ROOT, *, staged: bool = False, base: str | None = None, dry_run: bool = False) -> int:
    changed = detect_changed_files(root, staged=staged, base=base)
    if not changed:
        print("DEV_CHECK=CLEAN (no modified files)")
        return 0
    plan = plan_checks_for_files(changed, root=root)
    print(f"DEV_CHECK_PLAN changed={len(changed)} steps={[name for name, _ in plan]}")
    if dry_run:
        for name, cmd in plan:
            print(f"  [{name}] {' '.join(cmd)}")
        return 0

    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    t0 = time.perf_counter()
    for name, cmd in plan:
        ts0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        dt = time.perf_counter() - ts0
        if proc.returncode != 0:
            print(f"  [FAIL] {name} ({dt:.2f}s) rc={proc.returncode}")
            print((proc.stdout or "").strip())
            print(f"DEV_CHECK=FAIL failed_step={name}")
            return proc.returncode
        summary_line = next((ln.strip() for ln in reversed((proc.stdout or "").splitlines()) if ln.strip()), "ok")
        print(f"  [PASS] {name:16s} ({dt:.2f}s) {summary_line[:90]}")
    print(f"DEV_CHECK=PASS steps={len(plan)} wall_s={time.perf_counter() - t0:.2f}")
    return 0


def build_brief(root: Path = REPO_ROOT) -> str:
    """Build a compact <=35-line cold-start briefing for fresh sessions."""
    lines: list[str] = []
    head = subprocess.check_output(["git", "log", "-1", "--format=%h %ad %s", "--date=short"], cwd=root, text=True).strip()
    branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=root, text=True).strip()
    dirty = [x for x in subprocess.check_output(["git", "status", "-s"], cwd=root, text=True).splitlines() if x.strip()]
    lines.append(f"=== isaac-radeon-bridge BRIEF ({branch} @ {head}) ===")
    lines.append(f"Tree: {'clean' if not dirty else f'{len(dirty)} dirty (' + ', '.join(x[3:] for x in dirty[:5]) + ')'}")

    receipts_p = root / "benchmarks" / "receipts.json"
    if receipts_p.is_file():
        data = json.loads(receipts_p.read_text(encoding="utf-8"))
        rec = data.get("receipts", {})
        lines.append(f"Receipts ({data.get('updated')} | {data.get('hardware')}):")
        for k in ("warehouse_full_fps", "isaaclab_cartpole_steps_s", "physx5_kernels", "wmma_denoiser_v2", "franka_act_demo", "franka_smolvla_demo"):
            if k in rec:
                lines.append(f"  - {k}: {rec[k].get('value')}")

    ledger_p = root / ".dev-runs" / "ledger.jsonl"
    if ledger_p.is_file():
        rows = [json.loads(ln) for ln in ledger_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if rows:
            lines.append(f"Recent experiments ({len(rows)} total):")
            for r in rows[-3:]:
                m = r.get("metrics", {})
                rc = r.get("rc", m.get("exit_code", r.get("exit_code", "?")))
                dur = r.get("wall_s", r.get("duration_s", r.get("elapsed_s")))
                dur_s = f" {dur:.1f}s" if isinstance(dur, (int, float)) else ""
                m_parts = []
                for k, v in m.items():
                    if k == "exit_code":
                        continue
                    if isinstance(v, dict) and "presets" in v and isinstance(v["presets"], dict):
                        scene = v.get("scene", "")
                        w = v["presets"].get("wmma") or next(iter(v["presets"].values()), {})
                        if isinstance(w, dict):
                            m_parts.append(f"{scene}:wmma={w.get('ms')}ms/lap={w.get('lap_mean')}/flk={w.get('flicker')}")
                    else:
                        m_parts.append(f"{k}={v}")
                summary = ", ".join(m_parts)[:95]
                lines.append(f"  - {r.get('id')} [{r.get('tag', '')}] rc={rc}{dur_s} {summary}")

    lines.append("Fast commands:")
    lines.append("  ./scripts/dev.sh check              # git-diff smart verification (1-4s)")
    lines.append("  ./scripts/dev.sh quiet <cmd...>     # noise-filtered runner -> .dev-runs/logs/")
    lines.append("  ./scripts/dev.sh xray slice <f> <s> # read 1 function/class without loading whole file")
    lines.append("  ./scripts/dev.sh gpu --profile      # RX GPU probe + Vulkan vkCmdWriteTimestamp breakdown")
    lines.append("  ./scripts/dev.sh sync-docs --check  # verify README/docs match benchmarks/receipts.json")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fast low-context developer workflow ops.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pq = sub.add_parser("quiet", help="Run a command with noise filtering and archived raw log")
    pq.add_argument("command", nargs=argparse.REMAINDER, help="Command to execute")

    pc = sub.add_parser("check", help="Git-diff driven smart fast verification")
    pc.add_argument("--staged", action="store_true", help="Inspect only staged files")
    pc.add_argument("--base", default=None, help="Compare against git base ref")
    pc.add_argument("--dry-run", action="store_true", help="Show planned checks without executing")

    pb = sub.add_parser("brief", help="Print <=35-line cold-start repo briefing")
    pb.add_argument("--json", action="store_true", help="Emit JSON wrapper")

    args = ap.parse_args(argv)
    if args.cmd == "quiet":
        cmd = args.command
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        return run_quiet(cmd)
    if args.cmd == "check":
        return run_check(staged=args.staged, base=args.base, dry_run=args.dry_run)
    if args.cmd == "brief":
        txt = build_brief()
        if args.json:
            print(json.dumps({"brief": txt, "lines": len(txt.splitlines())}, indent=2))
        else:
            print(txt)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
