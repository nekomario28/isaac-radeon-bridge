#!/usr/bin/env bash
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
# Reversible drop-in installer exposing official Isaac Sim commands (`isaac-sim`,
# `isaac-python`, etc.) and an optional desktop launcher on AMD Radeon Linux.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=scripts/radeon-compat-env.sh
source "$ROOT/scripts/radeon-compat-env.sh"

MODE="status"
TARGET_ISAAC=""
USER_BIN_DIR="${XDG_BIN_HOME:-$HOME/.local/bin}"
XDG_DATA_DIR="${XDG_DATA_HOME:-$HOME/.local/share}"
XDG_CONFIG_DIR="${XDG_CONFIG_HOME:-$HOME/.config}"
ISAAC_ROOT_CONFIG="$XDG_CONFIG_DIR/isaac-radeon-bridge/isaac_root"
DESKTOP_FILE="$XDG_DATA_DIR/applications/isaac-sim-radeon.desktop"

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

USER_BIN_LINKS=(
  "isaacsim:isaac-sim.sh"
  "isaac-sim:isaac-sim.sh"
  "isaac-sim.sh:isaac-sim.sh"
  "isaac-sim.newton.sh:isaac-sim.newton.sh"
  "isaac-sim.compatibility_check.sh:isaac-sim.compatibility_check.sh"
  "isaac-python:python.sh"
  "isaacsim-python.sh:python.sh"
)

usage() {
  cat <<'EOF'
Usage: install-official-compat.sh [MODE] [--isaac-root DIR]

Modes:
  --status              Show current installation status (default).
  --install-user-bin    Install official commands into ~/.local/bin (recommended):
                        isaac-sim, isaac-sim.sh, isaac-sim.newton.sh,
                        isaac-sim.compatibility_check.sh, isaac-python, isaacsim-python.sh
  --install-desktop     Install XDG desktop launcher (~/.local/share/applications/isaac-sim-radeon.desktop).
  --install-in-isaac    Replace official scripts inside ISAAC_ROOT with symlinks to
                        isaac-radeon-bridge, backing up every original as *.nvidia-orig.
  --uninstall           Restore any *.nvidia-orig backups inside ISAAC_ROOT and remove
                        user-bin symlinks and desktop launcher.
  --isaac-root DIR      Override Isaac Sim installation root.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --install-user-bin) MODE="install-user-bin" ;;
    --install-desktop) MODE="install-desktop" ;;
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
  for pair in "${USER_BIN_LINKS[@]}"; do
    local name="${pair%%:*}"
    if [[ -L "$USER_BIN_DIR/$name" ]]; then
      echo "  [user-bin] $name -> $(readlink "$USER_BIN_DIR/$name")"
    fi
  done
  [[ -f "$DESKTOP_FILE" ]] && echo "  [desktop]  $DESKTOP_FILE"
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
  for pair in "${USER_BIN_LINKS[@]}"; do
    local name="${pair%%:*}"
    local rel="${pair#*:}"
    ln -sfn "$ROOT/$rel" "$USER_BIN_DIR/$name"
  done
  if [[ -n "$TARGET_ISAAC" && -d "$TARGET_ISAAC" ]]; then
    mkdir -p "$(dirname "$ISAAC_ROOT_CONFIG")"
    printf '%s\n' "$(cd "$TARGET_ISAAC" && pwd)" > "$ISAAC_ROOT_CONFIG"
  fi
  echo "Installed official Isaac Sim commands into $USER_BIN_DIR"
  echo "Usage: isaacsim | isaac-sim | isaac-sim.newton.sh | isaac-python <script.py>"
}

do_install_desktop() {
  mkdir -p "$(dirname "$DESKTOP_FILE")"
  cat > "$DESKTOP_FILE" <<EOF
[Desktop Entry]
Type=Application
Name=NVIDIA Isaac Sim (AMD Radeon)
Comment=Run Isaac Sim 6.0.1 on AMD Radeon Linux (Vulkan Path Tracer + Hydra Storm + ZLUDA)
Exec=$ROOT/isaac-sim.sh
Terminal=false
Categories=Development;Science;Robotics;
Keywords=isaac;sim;robotics;usd;ros2;radeon;amd;
StartupNotify=true
Actions=newton;

[Desktop Action newton]
Name=Launch with Newton GPU Physics
Exec=$ROOT/isaac-sim.newton.sh
EOF
  echo "Installed desktop launcher: $DESKTOP_FILE"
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
  mkdir -p "$(dirname "$ISAAC_ROOT_CONFIG")"
  printf '%s\n' "$(cd "$TARGET_ISAAC" && pwd)" > "$ISAAC_ROOT_CONFIG"
  echo "Installed reversible Radeon drop-in wrappers inside $TARGET_ISAAC"
  echo "Originals backed up as *.nvidia-orig (restore anytime with --uninstall)."
}

do_uninstall() {
  for pair in "${USER_BIN_LINKS[@]}"; do
    local name="${pair%%:*}"
    if [[ -L "$USER_BIN_DIR/$name" ]]; then
      local target
      target="$(readlink "$USER_BIN_DIR/$name")"
      if [[ "$target" == "$ROOT/"* ]]; then
        rm -f "$USER_BIN_DIR/$name"
      fi
    fi
  done
  if [[ -f "$DESKTOP_FILE" ]] && grep -Fq "Exec=$ROOT/isaac-sim.sh" "$DESKTOP_FILE"; then
    rm -f "$DESKTOP_FILE"
  fi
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
  if [[ -f "$ISAAC_ROOT_CONFIG" ]]; then
    rm -f "$ISAAC_ROOT_CONFIG"
    rmdir "$(dirname "$ISAAC_ROOT_CONFIG")" 2>/dev/null || true
  fi
  echo "Uninstalled isaac-radeon-bridge official-compat wrappers cleanly."
}

case "$MODE" in
  status) do_status ;;
  install-user-bin) do_install_user_bin ;;
  install-desktop) do_install_desktop ;;
  install-in-isaac) do_install_in_isaac ;;
  uninstall) do_uninstall ;;
esac
