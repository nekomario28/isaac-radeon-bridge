#!/usr/bin/env bash
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
# Reversible drop-in installer making official Isaac Sim commands
# (isaac-sim.sh, isaac-sim.newton.sh, python.sh, setup_python_env.sh, setup_ros_env.sh)
# work transparently on AMD Radeon Linux.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=scripts/radeon-compat-env.sh
source "$ROOT/scripts/radeon-compat-env.sh"

MODE="status"
TARGET_ISAAC=""
USER_BIN_DIR="${XDG_BIN_HOME:-$HOME/.local/bin}"

MANAGED_SCRIPTS=(
  "isaac-sim.sh"
  "isaac-sim.newton.sh"
  "isaac-sim.fabric.sh"
  "isaac-sim.streaming.sh"
  "isaac-sim.compatibility_check.sh"
  "jupyter_notebook.sh"
  "warmup.sh"
  "clear_caches.sh"
  "python.sh"
  "setup_python_env.sh"
  "setup_ros_env.sh"
)

usage() {
  cat <<'EOF'
Usage: install-official-compat.sh [--install-user-bin | --install-in-isaac | --uninstall | --status] [--isaac-root DIR]

Modes:
  --status              Show current installation status (default).
  --install-user-bin    Install symlinks into ~/.local/bin (non-invasive, recommended).
                        Exposes: isaac-sim.sh, isaac-sim.newton.sh, isaac-sim.compatibility_check.sh,
                        isaacsim-python.sh
  --install-in-isaac    Replace official scripts inside ISAAC_ROOT with symlinks to
                        isaac-radeon-bridge, backing up every original as *.nvidia-orig.
  --uninstall           Restore any *.nvidia-orig backups inside ISAAC_ROOT and remove
                        ~/.local/bin symlinks created by this tool.
  --isaac-root DIR      Override Isaac Sim installation root.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --install-user-bin) MODE="install-user-bin" ;;
    --install-in-isaac) MODE="install-in-isaac" ;;
    --uninstall) MODE="uninstall" ;;
    --status) MODE="status" ;;
    --isaac-root)
      shift
      TARGET_ISAAC="${1:-}"
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
  shift
done

if [[ -z "$TARGET_ISAAC" ]]; then
  TARGET_ISAAC="$(isaac_radeon_detect_isaac_root 2>/dev/null || true)"
fi

do_status() {
  echo "=== isaac-radeon-bridge Official Compatibility Status ==="
  echo "BRIDGE_ROOT=$ROOT"
  echo "ISAAC_ROOT=${TARGET_ISAAC:-<not detected>}"
  echo "USER_BIN_DIR=$USER_BIN_DIR"
  for name in isaac-sim.sh isaac-sim.newton.sh isaac-sim.compatibility_check.sh isaacsim-python.sh; do
    if [[ -L "$USER_BIN_DIR/$name" ]]; then
      echo "  [user-bin] $name -> $(readlink "$USER_BIN_DIR/$name")"
    fi
  done
  if [[ -n "$TARGET_ISAAC" ]]; then
    for name in "${MANAGED_SCRIPTS[@]}"; do
      if [[ -L "$TARGET_ISAAC/$name" ]]; then
        echo "  [isaac-root] $name -> $(readlink "$TARGET_ISAAC/$name") (backup: $( [[ -f "$TARGET_ISAAC/$name.nvidia-orig" ]] && echo present || echo none ))"
      fi
    done
  fi
}

do_install_user_bin() {
  mkdir -p "$USER_BIN_DIR"
  ln -sfn "$ROOT/isaac-sim.sh" "$USER_BIN_DIR/isaac-sim.sh"
  ln -sfn "$ROOT/isaac-sim.newton.sh" "$USER_BIN_DIR/isaac-sim.newton.sh"
  ln -sfn "$ROOT/isaac-sim.compatibility_check.sh" "$USER_BIN_DIR/isaac-sim.compatibility_check.sh"
  ln -sfn "$ROOT/python.sh" "$USER_BIN_DIR/isaacsim-python.sh"
  echo "Installed Radeon official-compat commands into $USER_BIN_DIR"
  echo "Usage: isaac-sim.sh | isaac-sim.newton.sh | isaacsim-python.sh <script.py>"
}

do_install_in_isaac() {
  [[ -n "$TARGET_ISAAC" && -d "$TARGET_ISAAC" ]] || {
    echo "ISAAC_ROOT not found; pass --isaac-root DIR" >&2
    exit 2
  }
  for name in "${MANAGED_SCRIPTS[@]}"; do
    local dst="$TARGET_ISAAC/$name"
    local bak="$dst.nvidia-orig"
    if [[ -e "$dst" && ! -L "$dst" && ! -e "$bak" ]]; then
      mv "$dst" "$bak"
    fi
    ln -sfn "$ROOT/$name" "$dst"
  done
  echo "Installed reversible Radeon drop-in wrappers inside $TARGET_ISAAC"
  echo "Originals backed up as *.nvidia-orig (restore anytime with --uninstall)."
}

do_uninstall() {
  for name in isaac-sim.sh isaac-sim.newton.sh isaac-sim.compatibility_check.sh isaacsim-python.sh; do
    if [[ -L "$USER_BIN_DIR/$name" ]]; then
      local target
      target="$(readlink "$USER_BIN_DIR/$name")"
      if [[ "$target" == "$ROOT/"* ]]; then
        rm -f "$USER_BIN_DIR/$name"
      fi
    fi
  done
  if [[ -n "$TARGET_ISAAC" && -d "$TARGET_ISAAC" ]]; then
    for name in "${MANAGED_SCRIPTS[@]}"; do
      local dst="$TARGET_ISAAC/$name"
      local bak="$dst.nvidia-orig"
      if [[ -L "$dst" && "$(readlink "$dst")" == "$ROOT/$name" ]]; then
        rm -f "$dst"
        if [[ -e "$bak" ]]; then
          mv "$bak" "$dst"
        fi
      fi
    done
  fi
  echo "Uninstalled isaac-radeon-bridge official-compat wrappers cleanly."
}

case "$MODE" in
  status) do_status ;;
  install-user-bin) do_install_user_bin ;;
  install-in-isaac) do_install_in_isaac ;;
  uninstall) do_uninstall ;;
esac
