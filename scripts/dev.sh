#!/usr/bin/env bash
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
# Fast unified developer workflow CLI for rapid build/test/GPU iteration.
#
# Usage:
#   ./scripts/dev.sh build          # Incremental shader + C++ build (zero USD warning spam)
#   ./scripts/dev.sh shaders [args] # Sub-second parallel GLSL->SPIR-V compile + spirv-val
#   ./scripts/dev.sh check [args]   # Git-diff driven smart fast verification (~1-4s)
#   ./scripts/dev.sh quiet <cmd...> # Noise-filtered runner -> full log in .dev-runs/logs/
#   ./scripts/dev.sh brief          # Ultra-dense <=35-line cold-start repo briefing
#   ./scripts/dev.sh sync-docs ...  # Check/apply benchmarks/receipts.json -> docs SSOT
#   ./scripts/dev.sh test [args...] # Offline pytest + ruff (auto-cleans __pycache__)
#   ./scripts/dev.sh audit          # Full offline suite: pytest + static-audit + ruff + ZLUDA + receipts
#   ./scripts/dev.sh xray [args...] # Cross-language shader/env/symbol/slice/map/IsaacLab API x-ray
#   ./scripts/dev.sh shader-lab ... # Cached-GT GPU bench, moving-cam flicker, and 4-panel A/B sheets
#   ./scripts/dev.sh upstream ...   # Isaac Lab v3.2 / Isaac Sim 7.0 / ZLUDA PR drift watchdog
#   ./scripts/dev.sh exp [args...]  # Local gitignored experiment ledger (record/list/diff/best)
#   ./scripts/dev.sh usd-audit <p>  # Fast USD/MDL UV, GeomSubset & unhandled-param audit
#   ./scripts/dev.sh gpu [--profile]# Fast (~4s) live RX GPU v8.0 probe (+ Vulkan timestamp profile)
#   ./scripts/dev.sh 3dgs [--profile]# Live RX GPU v0.10.0 hybrid 3DGS + USD verification & bench
#   ./scripts/dev.sh 3dgs-sim [args]# Live bonsai.ply + Franka Panda Isaac Lab Real-to-Sim demo
#   ./scripts/dev.sh quality        # 256-SPP unbiased MC Ground-Truth PSNR + 1:1 region quality gate
#   ./scripts/dev.sh kit            # Live Kit/Hydra regression probes (v73 + restir-gi + v7)
#   ./scripts/dev.sh docker         # Ubuntu 24.04 portable plugin build (uses cached image)
#   ./scripts/dev.sh sync-6.2       # Check/sync app files & patches against installed Isaac Sim
#   ./scripts/dev.sh clean-pyc      # Remove stray __pycache__ directories from source tree

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PYTHONDONTWRITEBYTECODE=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1

clean_pyc() {
  find compat extensions tests scripts experiments rl -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
}

cmd="${1:-help}"
shift || true

case "$cmd" in
  build)
    t0=$(date +%s%3N)
    out="$("$ROOT/scripts/ensure-hd-radeon-pathtracer.sh" "$@")"
    t1=$(date +%s%3N)
    echo "DEV_BUILD=OK ($((t1 - t0)) ms) -> $out"
    ;;
  shaders)
    python3 -B "$ROOT/scripts/devtools/shader_lab.py" compile "$@"
    ;;
  check)
    python3 -B "$ROOT/scripts/devtools/dev_ops.py" check "$@"
    ;;
  quiet)
    python3 -B "$ROOT/scripts/devtools/dev_ops.py" quiet "$@"
    ;;
  brief)
    python3 -B "$ROOT/scripts/devtools/dev_ops.py" brief "$@"
    ;;
  sync-docs)
    python3 -B "$ROOT/scripts/devtools/sync_receipts.py" "$@"
    ;;
  xray)
    python3 -B "$ROOT/scripts/devtools/code_xray.py" "$@"
    ;;
  shader-lab)
    python3 -B "$ROOT/scripts/devtools/shader_lab.py" "$@"
    ;;
  upstream)
    python3 -B "$ROOT/scripts/devtools/upstream_diff_watch.py" "$@"
    ;;
  exp)
    python3 -B "$ROOT/scripts/devtools/exp_tracker.py" "$@"
    ;;
  usd-audit)
    if [[ -x "$ROOT/_deps/isaaclab-venv/bin/python" ]]; then
      "$ROOT/_deps/isaaclab-venv/bin/python" -B "$ROOT/scripts/devtools/usd_audit.py" "$@"
    elif [[ -x "$ROOT/python.sh" ]]; then
      "$ROOT/python.sh" -B "$ROOT/scripts/devtools/usd_audit.py" "$@"
    else
      python3 -B "$ROOT/scripts/devtools/usd_audit.py" "$@"
    fi
    ;;
  test)
    clean_pyc
    if (( $# > 0 )); then
      pytest -q "$@"
    else
      pytest -q tests/
    fi
    if command -v ruff >/dev/null 2>&1; then
      ruff check compat/ tests/ scripts/devtools/ scripts/probe-pathtracer-v8-rtxrt2.py scripts/probe-pathtracer-3dgs.py scripts/demo-isaaclab-3dgs-real2sim.py scripts/train-radeon-neural-denoiser.py scripts/verify-pathtracer-quality.py scripts/demo-isaaclab-lerobot-vla.py
    fi
    clean_pyc
    ;;
  audit)
    clean_pyc
    pytest -q tests/
    python3 -B "$ROOT/scripts/devtools/code_xray.py" shaders --check
    python3 -B "$ROOT/scripts/devtools/sync_receipts.py" --check
    "$ROOT/scripts/static-audit.sh"
    "$ROOT/scripts/verify-zluda-upstream-patch-series.sh"
    if command -v ruff >/dev/null 2>&1; then
      ruff check compat/ tests/ scripts/devtools/ scripts/probe-pathtracer-v8-rtxrt2.py scripts/probe-pathtracer-3dgs.py scripts/demo-isaaclab-3dgs-real2sim.py scripts/train-radeon-neural-denoiser.py scripts/verify-pathtracer-quality.py scripts/demo-isaaclab-lerobot-vla.py
    fi
    clean_pyc
    echo "DEV_AUDIT=PASS"
    ;;
  gpu)
    "$ROOT/scripts/ensure-hd-radeon-pathtracer.sh" >/dev/null
    if [[ "${1:-}" == "--profile" ]]; then
      shift
      HD_RADEON_PROFILE=1 python3 -B "$ROOT/scripts/probe-pathtracer-v8-rtxrt2.py" --profile "$@"
    else
      python3 -B "$ROOT/scripts/probe-pathtracer-v8-rtxrt2.py" "$@"
    fi
    ;;
  3dgs)
    "$ROOT/scripts/ensure-hd-radeon-pathtracer.sh" >/dev/null
    if [[ "${1:-}" == "--profile" ]]; then
      shift
      HD_RADEON_PROFILE=1 python3 -B "$ROOT/scripts/probe-pathtracer-3dgs.py" --profile "$@"
    else
      python3 -B "$ROOT/scripts/probe-pathtracer-3dgs.py" "$@"
    fi
    ;;
  3dgs-sim)
    "$ROOT/scripts/ensure-hd-radeon-pathtracer.sh" >/dev/null
    if [[ "${1:-}" == "--profile" ]]; then
      HD_RADEON_PROFILE=1 "$ROOT/scripts/run-isaaclab-radeon.sh" python -B "$ROOT/scripts/demo-isaaclab-3dgs-real2sim.py" "$@"
    else
      "$ROOT/scripts/run-isaaclab-radeon.sh" python -B "$ROOT/scripts/demo-isaaclab-3dgs-real2sim.py" "$@"
    fi
    ;;
  quality)
    "$ROOT/scripts/ensure-hd-radeon-pathtracer.sh" >/dev/null
    python3 -B "$ROOT/scripts/verify-pathtracer-quality.py" "$@"
    ;;
  kit)
    "$ROOT/scripts/ensure-hd-radeon-pathtracer.sh" >/dev/null
    "$ROOT/python.sh" -B "$ROOT/scripts/probe-pathtracer-v73-and-kitless-v2.py"
    "$ROOT/python.sh" -B "$ROOT/scripts/probe-radeon-pathtracer-restir-gi-spatial.py"
    "$ROOT/python.sh" -B "$ROOT/scripts/probe-radeon-pathtracer-v7-features.py"
    ;;
  docker)
    "$ROOT/scripts/build-ubuntu-pathtracer-docker.sh" "$@"
    ;;
  sync-6.2)
    python3 -B "$ROOT/scripts/port/sync_app_files.py" --check "$@"
    python3 -B "$ROOT/scripts/port/patch_check.py" "$@" || true
    ;;
  clean-pyc)
    clean_pyc
    echo "PYCACHE_CLEAN=OK"
    ;;
  *)
    sed -n '6,24p' "$0"
    ;;
esac
