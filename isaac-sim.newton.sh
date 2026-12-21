#!/usr/bin/env bash
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
# Official-parity ./isaac-sim.newton.sh launcher for AMD Radeon Linux (Newton GPU Physics).

set -euo pipefail

SELF="$(readlink -f "${BASH_SOURCE[0]}" 2>/dev/null || printf '%s' "${BASH_SOURCE[0]}")"
ROOT="$(cd "$(dirname "$SELF")" && pwd)"

export RESOURCE_NAME="IsaacSim"
export OLD_PYTHONPATH="${PYTHONPATH:-}"

no_ros_env=false
with_ros2=false
force_pathtracer=""
kit_args=()

for arg in "$@"; do
  case "$arg" in
    --no-ros-env)
      no_ros_env=true
      echo "Skipping automatic ROS environment setup"
      ;;
    --headless)
      kit_args+=("--no-window")
      ;;
    --with-ros2)
      with_ros2=true
      ;;
    --radeon-pathtracer)
      force_pathtracer="1"
      ;;
    --storm)
      force_pathtracer="0"
      ;;
    *)
      kit_args+=("$arg")
      ;;
  esac
done

# shellcheck source=scripts/radeon-compat-env.sh
source "$ROOT/scripts/radeon-compat-env.sh"
isaac_radeon_configure_runtime_env "$ROOT"
isaac_radeon_apply_renderer_mode "$ROOT" "$force_pathtracer"

if [[ "${ISAAC_RADEON_PATHTRACER:-}" == "1" ]]; then
  if [[ -z "${ISAAC_RADEON_PATHTRACER_PLUGIN_DIR:-}" && -x "$ROOT/scripts/ensure-hd-radeon-pathtracer.sh" ]]; then
    pt_dir="$("$ROOT/scripts/ensure-hd-radeon-pathtracer.sh" "$ISAAC_ROOT")"
    export ISAAC_RADEON_PATHTRACER_PLUGIN_DIR="$pt_dir"
    export PXR_PLUGINPATH_NAME="$pt_dir${PXR_PLUGINPATH_NAME:+:$PXR_PLUGINPATH_NAME}"
  fi
  kit_args+=("--/pxr/rendermode=HdRadeonRendererPlugin")
elif [[ "${ISAAC_RADEON_PATHTRACER:-}" == "0" ]]; then
  kit_args+=("--/pxr/rendermode=HdStormRendererPlugin")
elif [[ "${ISAAC_RADEON_AUTO_PATHTRACER:-0}" == "1" ]]; then
  kit_args+=("--/pxr/rendermode=HdRadeonRendererPlugin")
fi

if [[ "$no_ros_env" == false && -f "$ROOT/setup_ros_env.sh" ]]; then
  # shellcheck source=setup_ros_env.sh
  source "$ROOT/setup_ros_env.sh"
fi

extra_args=(
  "--ext-folder" "$ROOT/extensions"
)
if [[ "$with_ros2" == true ]]; then
  extra_args+=("--enable" "isaac.radeon.ros2.cpu")
fi

if [[ ! -x "$ISAAC_ROOT/kit/kit" ]]; then
  echo "isaac-radeon-bridge: Kit executable not found: $ISAAC_ROOT/kit/kit" >&2
  echo "Point ISAAC_ROOT to a standalone Isaac Sim 6.0.1 installation (or use ./python.sh --newton for pip-installed isaacsim)." >&2
  exit 2
fi

exec "$ISAAC_ROOT/kit/kit" "$ROOT/compat/apps/isaacsim.exp.full.newton.kit" "${extra_args[@]}" "${kit_args[@]}"
