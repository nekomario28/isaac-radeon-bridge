#!/usr/bin/env bash
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
# One-command installer for isaac-radeon-bridge on AMD Radeon Linux.
#
# Sets up system dependencies (when missing), fetches/builds the Radeon runtime
# (patched ZLUDA, Vulkan Ray-Query sensors, Hydra Storm shadows, HdRadeonPathTracer),
# and wires reversible official-parity Isaac Sim entrypoints so you can use
# `cd ~/isaacsim && ./isaac-sim.sh` / `./python.sh` / `isaacsim` / `isaac-python`
# identically to official NVIDIA Isaac Sim.
#
# Usage:
#   ./install.sh [OPTIONS]
#
# Options:
#   --isaac-root DIR    Explicit Isaac Sim 6.2.0 directory (auto-detected if omitted)
#   --skip-deps         Skip distro package installation check
#   --no-in-isaac       Do not symlink official scripts inside ISAAC_ROOT
#   --no-pathtracer     Skip building/enabling HdRadeonPathTracer
#   --with-rocm-torch   Also install native ROCm PyTorch into _deps/rocm-torch for GPU torch in isaac-python
#   --install-desktop   Also install XDG desktop launcher icon
#   --uninstall         Cleanly restore *.nvidia-orig backups and remove symlinks
#   --dry-run           Print planned steps without modifying the system
#   --yes, -y           Auto-confirm distro package installation without prompting
#   -h, --help          Show this help

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/radeon-compat-env.sh
source "$ROOT/scripts/radeon-compat-env.sh"

ISAAC_OVERRIDE="${ISAAC_ROOT:-}"
SKIP_DEPS=0
IN_ISAAC=1
WITH_PATHTRACER=1
WITH_ROCM_TORCH=0
INSTALL_DESKTOP=0
UNINSTALL=0
DRY_RUN=0
AUTO_YES=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --isaac-root)
      [[ $# -ge 2 ]] || { echo "--isaac-root requires a path" >&2; exit 2; }
      ISAAC_OVERRIDE="$2"
      shift 2
      ;;
    --skip-deps) SKIP_DEPS=1; shift ;;
    --no-in-isaac) IN_ISAAC=0; shift ;;
    --no-pathtracer) WITH_PATHTRACER=0; shift ;;
    --with-rocm-torch) WITH_ROCM_TORCH=1; shift ;;
    --install-desktop) INSTALL_DESKTOP=1; shift ;;
    --uninstall) UNINSTALL=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --yes|-y) AUTO_YES=1; shift ;;
    -h|--help)
      sed -n '4,25p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

if (( UNINSTALL == 1 )); then
  args=(--uninstall)
  [[ -n "$ISAAC_OVERRIDE" ]] && args+=(--isaac-root "$ISAAC_OVERRIDE")
  if (( DRY_RUN == 1 )); then
    echo "[dry-run] $ROOT/scripts/install-official-compat.sh ${args[*]}"
    exit 0
  fi
  exec "$ROOT/scripts/install-official-compat.sh" "${args[@]}"
fi

if [[ -n "$ISAAC_OVERRIDE" ]]; then
  export ISAAC_ROOT="$ISAAC_OVERRIDE"
fi
DETECTED_ISAAC="$(isaac_radeon_detect_isaac_root 2>/dev/null || true)"

echo "=== isaac-radeon-bridge One-Command Installer ==="
echo "Bridge root : $ROOT"
echo "Isaac root  : ${DETECTED_ISAAC:-<not detected yet>}"
echo ""

# 1. Check required host tools; when a verified prebuilt bundle matches this host,
#    only lightweight runtime tools (curl, tar, vulkaninfo) are required upfront.
prebuilt_match=0
if [[ "${ISAAC_RADEON_NO_PREBUILT:-0}" != "1" && -x "$ROOT/scripts/install-prebuilt-bundle.sh" ]]; then
  if "$ROOT/scripts/install-prebuilt-bundle.sh" --dry-run >/dev/null 2>&1; then
    prebuilt_match=1
  fi
fi

if (( prebuilt_match == 1 )); then
  required_tools=(curl tar vulkaninfo)
else
  required_tools=(g++ cmake ninja glslangValidator vulkaninfo)
fi

missing_tools=()
for tool in "${required_tools[@]}"; do
  command -v "$tool" >/dev/null 2>&1 || missing_tools+=("$tool")
done

if (( SKIP_DEPS == 1 )); then
  echo "[1/4] Skipping host package check (--skip-deps)."
elif (( ${#missing_tools[@]} > 0 )); then
  echo "[1/4] Missing host tools: ${missing_tools[*]}"
  if (( DRY_RUN == 1 )); then
    echo "[dry-run] $ROOT/scripts/setup-radeon-env.sh --install-deps --yes"
  elif (( AUTO_YES == 1 )); then
    "$ROOT/scripts/setup-radeon-env.sh" --install-deps --yes
  else
    "$ROOT/scripts/setup-radeon-env.sh" --install-deps
    if [[ -t 0 ]]; then
      read -r -p "Install missing system packages now? [Y/n] " ans
      if [[ -z "$ans" || "${ans,,}" == y || "${ans,,}" == yes ]]; then
        "$ROOT/scripts/setup-radeon-env.sh" --install-deps --yes
      fi
    else
      echo "Non-interactive shell: re-run with --yes to auto-install packages."
    fi
  fi
elif (( prebuilt_match == 1 )); then
  echo "[1/4] Host runtime tools present (prebuilt release bundle matches this host)."
else
  echo "[1/4] Host build & Vulkan tools already present."
fi

# 2. Fetch prebuilt bundle (~10s fast-path) or build native shims/backends locally.
boot_args=(--bootstrap)
(( WITH_PATHTRACER == 1 )) && boot_args+=(--with-pathtracer)
[[ -n "$DETECTED_ISAAC" ]] && boot_args+=(--isaac-root "$DETECTED_ISAAC")

echo "[2/4] Bootstrapping Radeon runtime (${boot_args[*]})..."
if (( DRY_RUN == 1 )); then
  echo "[dry-run] $ROOT/scripts/setup-radeon-env.sh ${boot_args[*]}"
else
  "$ROOT/scripts/setup-radeon-env.sh" "${boot_args[@]}"
fi

if (( WITH_ROCM_TORCH == 1 )); then
  rt_args=(--install-rocm-torch)
  [[ -n "$DETECTED_ISAAC" ]] && rt_args+=(--isaac-root "$DETECTED_ISAAC")
  echo "[2b/4] Installing native ROCm PyTorch overlay for isaac-python..."
  if (( DRY_RUN == 1 )); then
    echo "[dry-run] $ROOT/scripts/setup-radeon-env.sh ${rt_args[*]}"
  else
    "$ROOT/scripts/setup-radeon-env.sh" "${rt_args[@]}"
  fi
fi

# 3. Install user-bin commands (`isaacsim`, `isaac-sim`, `isaac-python`).
compat_extra=()
[[ -n "$DETECTED_ISAAC" ]] && compat_extra+=(--isaac-root "$DETECTED_ISAAC")

echo "[3/4] Installing official CLI commands into ${XDG_BIN_HOME:-$HOME/.local/bin}..."
if (( DRY_RUN == 1 )); then
  echo "[dry-run] $ROOT/scripts/install-official-compat.sh --install-user-bin ${compat_extra[*]}"
  (( INSTALL_DESKTOP == 1 )) && echo "[dry-run] $ROOT/scripts/install-official-compat.sh --install-desktop"
else
  "$ROOT/scripts/install-official-compat.sh" --install-user-bin "${compat_extra[@]}"
  if (( INSTALL_DESKTOP == 1 )); then
    "$ROOT/scripts/install-official-compat.sh" --install-desktop
  fi
fi

# 4. Wire reversible drop-in symlinks inside ISAAC_ROOT so official commands work in place.
IN_ISAAC_APPLIED=0
if (( IN_ISAAC == 1 )) && [[ -n "$DETECTED_ISAAC" ]]; then
  if [[ -w "$DETECTED_ISAAC" ]]; then
    echo "[4/4] Wiring reversible official drop-in scripts inside $DETECTED_ISAAC (*.nvidia-orig backed up)..."
    if (( DRY_RUN == 1 )); then
      echo "[dry-run] $ROOT/scripts/install-official-compat.sh --install-in-isaac --isaac-root $DETECTED_ISAAC"
    else
      "$ROOT/scripts/install-official-compat.sh" --install-in-isaac --isaac-root "$DETECTED_ISAAC"
    fi
    IN_ISAAC_APPLIED=1
  else
    echo "[4/4] Skipping in-place wiring ($DETECTED_ISAAC is read-only); using ~/.local/bin wrappers instead."
  fi
else
  echo "[4/4] Skipping in-place ISAAC_ROOT wiring (${DETECTED_ISAAC:+disabled via --no-in-isaac}${DETECTED_ISAAC:-Isaac Sim not detected yet})."
fi

echo ""
echo "=== Setup Complete ==="
if (( IN_ISAAC_APPLIED == 1 )); then
  echo "Use official NVIDIA Isaac Sim commands directly inside $DETECTED_ISAAC:"
  echo "  cd \"$DETECTED_ISAAC\""
  echo "  ./isaac-sim.sh                                                   # GUI Editor (Radeon Path Tracer ON)"
  echo "  ./python.sh standalone_examples/api/isaacsim.core.experimental.api/add_cubes.py"
  echo "  source setup_python_env.sh                                       # Enable plain python scripts"
fi
echo "Or from any directory:"
echo "  isaacsim                       # Launch Isaac Sim GUI"
echo "  isaac-python path/to/script.py # Run unmodified standalone Python scripts"
echo "Restore originals anytime: ./install.sh --uninstall"

# Helpful post-install checks
USER_BIN_DIR="${XDG_BIN_HOME:-$HOME/.local/bin}"
if [[ ":$PATH:" != *":$USER_BIN_DIR:"* ]]; then
  echo ""
  echo "Note: $USER_BIN_DIR is not in your PATH. Add to ~/.bashrc or ~/.zshrc:"
  echo "  export PATH=\"$USER_BIN_DIR:\$PATH\""
fi
if [[ -e /dev/kfd && ( ! -r /dev/kfd || ! -w /dev/kfd ) ]]; then
  echo ""
  echo "Action needed for GPU-PhysX / Warp / Isaac Lab (/dev/kfd permission denied):"
  echo "  sudo usermod -aG video,render \"\$USER\" && newgrp render"
fi
if [[ ! -f /opt/rocm/lib/libamdhip64.so && ! -f /usr/lib/libamdhip64.so && ! -f /usr/lib64/libamdhip64.so ]]; then
  echo ""
  echo "Note: ROCm HIP runtime was not found (Vulkan rendering & sensors work now;"
  echo "      install ROCm HIP to unlock GPU-PhysX, Warp, Newton, and Isaac Lab)."
fi
if [[ -z "$DETECTED_ISAAC" ]]; then
  echo ""
  echo "Next: install NVIDIA Isaac Sim 6.2.0 at ~/isaacsim (or pip install isaacsim in Python 3.12),"
  echo "      then re-run: ./install.sh --isaac-root /path/to/isaacsim"
fi
