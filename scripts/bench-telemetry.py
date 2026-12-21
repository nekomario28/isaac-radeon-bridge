#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Zero-dependency AMD Radeon DRM sysfs telemetry wrapper for reproducible benchmarks.

Samples GPU utilization (`gpu_busy_percent`), VRAM usage (`mem_info_vram_used`),
SCLK (`pp_dpm_sclk`), and hwmon temperature/power while running any benchmark command,
then prints a structured `BENCH_TELEMETRY={...}` JSON receipt.

Usage:
  python3 scripts/bench-telemetry.py -- ./python.sh -B scripts/probe-warehouse-mdl-pathtracer.py
  python3 scripts/bench-telemetry.py --interval-ms 100 --json-out /tmp/receipt.json -- <cmd...>
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import threading
import time
from pathlib import Path
from typing import Any


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _read_int(path: Path) -> int | None:
    txt = _read_text(path)
    if txt is None:
        return None
    try:
        return int(txt, 0)
    except ValueError:
        return None


def _parse_active_mhz(dpm_text: str | None) -> int | None:
    if not dpm_text:
        return None
    for line in dpm_text.splitlines():
        if "*" in line:
            for tok in line.split():
                if tok.lower().endswith("mhz"):
                    try:
                        return int(tok[:-3])
                    except ValueError:
                        pass
    return None


def _read_hwmon_metrics(device_dir: Path) -> tuple[float | None, float | None]:
    """Return (edge_or_first_temp_c, power_watts) from Linux amdgpu hwmon sysfs."""
    hwmon_root = device_dir / "hwmon"
    if not hwmon_root.is_dir():
        return None, None
    for hm in sorted(hwmon_root.glob("hwmon*")):
        temp_mc = _read_int(hm / "temp1_input")
        pwr_uw = _read_int(hm / "power1_average")
        if pwr_uw is None:
            pwr_uw = _read_int(hm / "power1_input")
        temp_c = (temp_mc / 1000.0) if temp_mc is not None else None
        pwr_w = (pwr_uw / 1_000_000.0) if pwr_uw is not None else None
        if temp_c is not None or pwr_w is not None:
            return temp_c, pwr_w
    return None, None


def detect_radeon_drm_device(
    drm_root: Path = Path("/sys/class/drm"),
    preferred_pci_id: str | None = None,
) -> Path | None:
    """Select the target AMD Radeon (`0x1002`) DRM device directory.

    Priority:
      1. Explicit `preferred_pci_id` (e.g. `1002:747e` or `ISAAC_RADEON_VK_DEVICE`)
      2. AMD card with the largest `mem_info_vram_total` (selects discrete GPU over iGPU)
    """
    want_dev: str | None = None
    raw_pref = preferred_pci_id or os.environ.get("ISAAC_RADEON_VK_DEVICE", "")
    if raw_pref:
        cleaned = raw_pref.strip().rstrip("!").lower()
        if ":" in cleaned:
            _, dev_hex = cleaned.split(":", 1)
            want_dev = f"0x{dev_hex.removeprefix('0x')}"

    candidates: list[tuple[int, int, Path]] = []
    if not drm_root.is_dir():
        return None
    for card in sorted(drm_root.glob("card[0-9]*")):
        if "-" in card.name:
            continue
        dev_dir = card / "device"
        if not dev_dir.is_dir():
            continue
        vendor = (_read_text(dev_dir / "vendor") or "").lower()
        if vendor != "0x1002":
            continue
        dev_id = (_read_text(dev_dir / "device") or "").lower()
        vram_total = _read_int(dev_dir / "mem_info_vram_total") or 0
        exact = 1 if (want_dev is not None and dev_id == want_dev) else 0
        candidates.append((exact, vram_total, dev_dir))

    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return candidates[0][2]


def _read_cpu_totals(proc_stat: Path = Path("/proc/stat")) -> tuple[int, int] | None:
    """Return (idle_ticks, total_ticks) from the aggregate `cpu` line of /proc/stat."""
    txt = _read_text(proc_stat)
    if not txt:
        return None
    for line in txt.splitlines():
        if line.startswith("cpu "):
            parts = line.split()[1:]
            try:
                vals = [int(p) for p in parts]
            except ValueError:
                return None
            if len(vals) < 4:
                return None
            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
            return idle, sum(vals)
    return None


def sample_device(
    dev_dir: Path | None,
    cpu_busy_pct: float | None = None,
) -> dict[str, Any]:
    if dev_dir is None:
        return {"cpu_busy_pct": cpu_busy_pct}
    busy = _read_int(dev_dir / "gpu_busy_percent")
    vram_used = _read_int(dev_dir / "mem_info_vram_used")
    vram_total = _read_int(dev_dir / "mem_info_vram_total")
    sclk_mhz = _parse_active_mhz(_read_text(dev_dir / "pp_dpm_sclk"))
    temp_c, power_w = _read_hwmon_metrics(dev_dir)
    return {
        "busy_pct": busy,
        "cpu_busy_pct": cpu_busy_pct,
        "vram_used_mib": (vram_used / (1024.0 * 1024.0)) if vram_used is not None else None,
        "vram_total_mib": (vram_total / (1024.0 * 1024.0)) if vram_total is not None else None,
        "sclk_mhz": sclk_mhz,
        "temp_c": temp_c,
        "power_w": power_w,
    }


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def summarize_samples(
    samples: list[dict[str, Any]],
    baseline: dict[str, Any] | None,
) -> dict[str, Any]:
    busy_vals = [float(s["busy_pct"]) for s in samples if s.get("busy_pct") is not None]
    cpu_vals = [float(s["cpu_busy_pct"]) for s in samples if s.get("cpu_busy_pct") is not None]
    vram_vals = [float(s["vram_used_mib"]) for s in samples if s.get("vram_used_mib") is not None]
    sclk_vals = [float(s["sclk_mhz"]) for s in samples if s.get("sclk_mhz") is not None]
    temp_vals = [float(s["temp_c"]) for s in samples if s.get("temp_c") is not None]
    pwr_vals = [float(s["power_w"]) for s in samples if s.get("power_w") is not None]

    base_vram = baseline.get("vram_used_mib") if baseline else (vram_vals[0] if vram_vals else None)
    vram_total = baseline.get("vram_total_mib") if baseline else None
    if vram_total is None:
        for s in samples:
            if s.get("vram_total_mib") is not None:
                vram_total = s["vram_total_mib"]
                break

    out: dict[str, Any] = {"sample_count": len(samples)}
    if cpu_vals:
        out["cpu_busy_mean_pct"] = round(sum(cpu_vals) / len(cpu_vals), 1)
        out["cpu_busy_p95_pct"] = round(_percentile(cpu_vals, 95.0), 1)
        out["cpu_busy_max_pct"] = round(max(cpu_vals), 1)
    if busy_vals:
        out["gpu_busy_mean_pct"] = round(sum(busy_vals) / len(busy_vals), 1)
        out["gpu_busy_p95_pct"] = round(_percentile(busy_vals, 95.0), 1)
        out["gpu_busy_max_pct"] = round(max(busy_vals), 1)
    if vram_vals:
        peak_vram = max(vram_vals)
        end_vram = vram_vals[-1]
        out["vram_baseline_mib"] = round(float(base_vram), 2) if base_vram is not None else None
        out["vram_peak_mib"] = round(peak_vram, 2)
        out["vram_end_mib"] = round(end_vram, 2)
        if base_vram is not None:
            out["vram_delta_peak_mib"] = round(peak_vram - float(base_vram), 2)
    if vram_total is not None:
        out["vram_total_mib"] = round(float(vram_total), 2)
    if sclk_vals:
        out["sclk_mean_mhz"] = round(sum(sclk_vals) / len(sclk_vals), 0)
        out["sclk_max_mhz"] = int(max(sclk_vals))
    if temp_vals:
        out["gpu_temp_max_c"] = round(max(temp_vals), 1)
    if pwr_vals:
        out["gpu_power_mean_w"] = round(sum(pwr_vals) / len(pwr_vals), 1)
        out["gpu_power_max_w"] = round(max(pwr_vals), 1)
    return out


def _git_sha(repo_root: Path) -> str:
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        return res.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval-ms", type=int, default=100, help="Sysfs polling interval in ms (default: 100)")
    parser.add_argument("--pci-id", type=str, default=None, help="Target AMD PCI ID (e.g. 1002:747e)")
    parser.add_argument("--drm-root", type=Path, default=Path("/sys/class/drm"))
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write JSON telemetry receipt")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="Command to execute (prefix with --)")
    args = parser.parse_args(argv)

    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        parser.error("A command to run is required (e.g. -- ./python.sh -B scripts/probe-....py)")

    dev_dir = detect_radeon_drm_device(drm_root=args.drm_root, preferred_pci_id=args.pci_id)
    baseline = sample_device(dev_dir) if dev_dir is not None else None
    samples: list[dict[str, Any]] = []
    stop_evt = threading.Event()
    interval_s = max(args.interval_ms, 10) / 1000.0
    prev_cpu = _read_cpu_totals()

    def _poll() -> None:
        nonlocal prev_cpu
        while not stop_evt.is_set():
            cur_cpu = _read_cpu_totals()
            cpu_pct: float | None = None
            if prev_cpu is not None and cur_cpu is not None:
                d_idle = cur_cpu[0] - prev_cpu[0]
                d_tot = cur_cpu[1] - prev_cpu[1]
                if d_tot > 0:
                    cpu_pct = max(0.0, min(100.0, 100.0 * (1.0 - d_idle / float(d_tot))))
            prev_cpu = cur_cpu
            samples.append(sample_device(dev_dir, cpu_busy_pct=cpu_pct))
            stop_evt.wait(interval_s)

    poller = threading.Thread(target=_poll, daemon=True)
    poller.start()

    t0 = time.perf_counter()
    proc = subprocess.run(cmd)
    wall_s = time.perf_counter() - t0

    stop_evt.set()
    poller.join(timeout=2.0)
    if not samples:
        samples.append(sample_device(dev_dir))

    repo_root = Path(__file__).resolve().parents[1]
    receipt: dict[str, Any] = {
        "command": cmd,
        "returncode": int(proc.returncode),
        "wall_s": round(wall_s, 3),
        "git_sha": _git_sha(repo_root),
        "kernel": platform.release(),
        "drm_device": str(dev_dir) if dev_dir is not None else None,
        "pci_vendor": _read_text(dev_dir / "vendor") if dev_dir is not None else None,
        "pci_device": _read_text(dev_dir / "device") if dev_dir is not None else None,
        "telemetry": summarize_samples(samples, baseline),
    }

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print("BENCH_TELEMETRY=" + json.dumps(receipt, sort_keys=True), flush=True)
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
