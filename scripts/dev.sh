#!/usr/bin/env bash
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
# Fast unified developer workflow CLI for rapid build/test/GPU iteration.
#
# Usage:
#   ./scripts/dev.sh build          # Incremental shader + C++ build (zero USD warning spam)
#   ./scripts/dev.sh test [args...] # Offline pytest + ruff (auto-cleans __pycache__)
#   ./scripts/dev.sh audit          # Full offline suite: pytest + static-audit + ruff + ZLUDA verify
#   ./scripts/dev.sh gpu            # Fast (~4s) live RX GPU v8.0 RTX-RT 2.0 probe (no Kit boot!)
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
  test)
    clean_pyc
    if (( $# > 0 )); then
      pytest -q "$@"
    else
      pytest -q tests/
    fi
    if command -v ruff >/dev/null 2>&1; then
      ruff check compat/ tests/ scripts/probe-pathtracer-v8-rtxrt2.py scripts/train-radeon-neural-denoiser.py scripts/verify-pathtracer-quality.py
    fi
    clean_pyc
    ;;
  audit)
    clean_pyc
    pytest -q tests/
    "$ROOT/scripts/static-audit.sh"
    "$ROOT/scripts/verify-zluda-upstream-patch-series.sh"
    if command -v ruff >/dev/null 2>&1; then
      ruff check compat/ tests/ scripts/probe-pathtracer-v8-rtxrt2.py scripts/train-radeon-neural-denoiser.py scripts/verify-pathtracer-quality.py
    fi
    clean_pyc
    echo "DEV_AUDIT=PASS"
    ;;
  gpu)
    "$ROOT/scripts/ensure-hd-radeon-pathtracer.sh" >/dev/null
    python3 -B "$ROOT/scripts/probe-pathtracer-v8-rtxrt2.py" "$@"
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
    sed -n '6,15p' "$0"
    ;;
esac
