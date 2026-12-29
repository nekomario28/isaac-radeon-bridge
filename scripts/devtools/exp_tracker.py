#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Lightweight gitignored local experiment ledger & numeric A/B comparator.

Stores structured run metadata & metrics in `.dev-runs/ledger.jsonl` (zero external
dependencies) so iterative shader, denoiser, Isaac Lab, and VLA tuning runs can be
recorded, queried, diffed, and ranked in one command.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LEDGER = REPO_ROOT / ".dev-runs" / "ledger.jsonl"


def _git_info(repo_root: Path = REPO_ROOT) -> tuple[str, bool]:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=repo_root, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=repo_root, text=True).strip())
        return sha, dirty
    except Exception:
        return "unknown", False


def flatten_numeric(obj: Any, prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            out.update(flatten_numeric(v, key))
    elif isinstance(obj, bool):
        return out
    elif isinstance(obj, (int, float)):
        out[prefix] = float(obj)
    return out


def extract_json_markers(text: str) -> dict[str, Any]:
    """Extract `MARKER_NAME={...}` JSON payloads emitted by repo probes/benchmarks."""
    found: dict[str, Any] = {}
    for line in text.splitlines():
        m = re.match(r"^\s*([A-Z][A-Z0-9_]{2,})=(\{.*\})\s*$", line)
        if not m:
            continue
        try:
            found[m.group(1)] = json.loads(m.group(2))
        except json.JSONDecodeError:
            pass
    return found


def append_run(
    *,
    tag: str,
    name: str,
    metrics: dict[str, Any],
    notes: str = "",
    command: str = "",
    duration_s: float | None = None,
    ledger_path: Path = DEFAULT_LEDGER,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    existing = load_runs(ledger_path)
    run_id = f"r{len(existing) + 1:04d}"
    sha, dirty = _git_info(repo_root)
    entry: dict[str, Any] = {
        "id": run_id,
        "ts_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tag": tag,
        "name": name,
        "git_sha": sha,
        "git_dirty": dirty,
        "duration_s": round(duration_s, 3) if duration_s is not None else None,
        "command": command,
        "notes": notes,
        "metrics": metrics,
        "flat_metrics": flatten_numeric(metrics),
    }
    with ledger_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
    return entry


def load_runs(ledger_path: Path = DEFAULT_LEDGER) -> list[dict[str, Any]]:
    if not ledger_path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def diff_runs(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    fa = a.get("flat_metrics") or flatten_numeric(a.get("metrics", {}))
    fb = b.get("flat_metrics") or flatten_numeric(b.get("metrics", {}))
    rows: list[dict[str, Any]] = []
    for k in sorted(set(fa) | set(fb)):
        va, vb = fa.get(k), fb.get(k)
        if va is not None and vb is not None:
            delta = vb - va
            pct = (delta / abs(va) * 100.0) if abs(va) > 1e-12 else None
            rows.append(
                {
                    "metric": k,
                    "a": round(va, 5),
                    "b": round(vb, 5),
                    "delta": round(delta, 5),
                    "pct": round(pct, 2) if pct is not None else None,
                }
            )
        else:
            rows.append({"metric": k, "a": va, "b": vb, "delta": None, "pct": None})
    return {"a": a["id"], "b": b["id"], "a_name": a["name"], "b_name": b["name"], "rows": rows}


def _cmd_record(args: argparse.Namespace) -> int:
    import shlex

    metrics: dict[str, Any] = {}
    duration_s: float | None = None
    cmd_str = args.cmd_str
    if not cmd_str and args.cmd_argv:
        argv = list(args.cmd_argv)
        if argv and argv[0] == "--":
            argv = argv[1:]
        if argv:
            cmd_str = " ".join(shlex.quote(a) for a in argv)
    if cmd_str:
        t0 = time.perf_counter()
        proc = subprocess.run(cmd_str, shell=True, cwd=REPO_ROOT, capture_output=True, text=True)
        duration_s = time.perf_counter() - t0
        if proc.stdout:
            print(proc.stdout, end="")
        if proc.stderr:
            print(proc.stderr, end="")
        metrics.update(extract_json_markers(proc.stdout))
        metrics["exit_code"] = proc.returncode
        if proc.returncode != 0 and not args.allow_fail:
            return proc.returncode
    if args.metrics_file:
        metrics.update(json.loads(args.metrics_file.read_text(encoding="utf-8")))
    if args.metrics_json:
        metrics.update(json.loads(args.metrics_json))
    entry = append_run(
        tag=args.tag,
        name=args.name,
        metrics=metrics,
        notes=args.notes,
        command=cmd_str or "",
        duration_s=duration_s,
        ledger_path=args.ledger,
    )
    if args.json:
        print(json.dumps(entry, indent=2))
    else:
        print(
            f"EXP_RECORDED id={entry['id']} tag={entry['tag']} name={entry['name']} "
            f"git={entry['git_sha']}{'*' if entry['git_dirty'] else ''} keys={len(entry['flat_metrics'])}"
        )
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    runs = load_runs(args.ledger)
    if args.tag:
        runs = [r for r in runs if r.get("tag") == args.tag]
    runs = runs[-args.limit :]
    if args.json:
        print(json.dumps(runs, indent=2))
    else:
        print(f"=== Experiment Ledger ({len(runs)} runs) ===")
        for r in runs:
            fm = r.get("flat_metrics", {})
            preview = ", ".join(f"{k}={v:.4g}" for k, v in list(fm.items())[:5])
            sha = f"{r.get('git_sha', '?')}{'*' if r.get('git_dirty') else ''}"
            print(f"  {r['id']} [{r['tag']:12s}] {r['name']:24s} ({sha:8s}) {preview}")
    return 0


def _cmd_diff(args: argparse.Namespace) -> int:
    by_id = {r["id"]: r for r in load_runs(args.ledger)}
    if args.run_a not in by_id or args.run_b not in by_id:
        raise SystemExit(f"Run ID not found (available: {list(by_id)})")
    d = diff_runs(by_id[args.run_a], by_id[args.run_b])
    if args.json:
        print(json.dumps(d, indent=2))
    else:
        print(f"=== Exp Diff: {d['a']} ({d['a_name']}) -> {d['b']} ({d['b_name']}) ===")
        print(f"{'Metric':44s} {'A':>10s} {'B':>10s} {'Delta':>10s} {'Pct':>8s}")
        for row in d["rows"]:
            a_s = f"{row['a']:.4g}" if isinstance(row["a"], (int, float)) else "-"
            b_s = f"{row['b']:.4g}" if isinstance(row["b"], (int, float)) else "-"
            d_s = f"{row['delta']:+.4g}" if isinstance(row["delta"], (int, float)) else "-"
            p_s = f"{row['pct']:+.2f}%" if isinstance(row["pct"], (int, float)) else "-"
            print(f"{row['metric']:44s} {a_s:>10s} {b_s:>10s} {d_s:>10s} {p_s:>8s}")
    return 0


def _cmd_best(args: argparse.Namespace) -> int:
    runs = load_runs(args.ledger)
    if args.tag:
        runs = [r for r in runs if r.get("tag") == args.tag]
    scored = []
    for r in runs:
        fm = r.get("flat_metrics", {})
        if args.metric in fm:
            scored.append((fm[args.metric], r))
    if not scored:
        raise SystemExit(f"No runs found with metric {args.metric!r}")
    scored.sort(key=lambda t: t[0], reverse=not args.min)
    best_val, best_run = scored[0]
    if args.json:
        print(json.dumps({"metric": args.metric, "value": best_val, "run": best_run}, indent=2))
    else:
        print(f"BEST {args.metric}={best_val:.5g} -> {best_run['id']} ({best_run['name']}, git={best_run['git_sha']})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Lightweight local experiment ledger & comparator.")
    p.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("record", help="Record an experiment run (inline JSON, file, or wrapped command)")
    pr.add_argument("--tag", required=True)
    pr.add_argument("--name", required=True)
    pr.add_argument("--cmd", dest="cmd_str", default="")
    pr.add_argument("cmd_argv", nargs=argparse.REMAINDER, help="Optional command after `--`")
    pr.add_argument("--metrics-file", type=Path, default=None)
    pr.add_argument("--metrics-json", default="")
    pr.add_argument("--notes", default="")
    pr.add_argument("--allow-fail", action="store_true")
    pr.add_argument("--json", action="store_true")
    pr.set_defaults(func=_cmd_record)

    pl = sub.add_parser("list", help="List recorded experiments")
    pl.add_argument("--tag", default="")
    pl.add_argument("--limit", type=int, default=20)
    pl.add_argument("--json", action="store_true")
    pl.set_defaults(func=_cmd_list)

    pd = sub.add_parser("diff", help="Diff metrics between two recorded run IDs")
    pd.add_argument("run_a")
    pd.add_argument("run_b")
    pd.add_argument("--json", action="store_true")
    pd.set_defaults(func=_cmd_diff)

    pb = sub.add_parser("best", help="Find the best run for a metric")
    pb.add_argument("--tag", default="")
    pb.add_argument("--metric", required=True)
    pb.add_argument("--min", action="store_true", help="Minimize metric instead of maximize")
    pb.add_argument("--json", action="store_true")
    pb.set_defaults(func=_cmd_best)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
