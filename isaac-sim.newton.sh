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
    *)
      kit_args+=("$arg")
      ;;
  esac
done

# shellcheck source=scripts/radeon-compat-env.sh
source "$ROOT/scripts/radeon-compat-env.sh"
isaac_radeon_configure_runtime_env "$ROOT"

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

exec "$ISAAC_ROOT/kit/kit" "$ROOT/compat/apps/isaacsim.exp.full.newton.kit" "${extra_args[@]}" "${kit_args[@]}"
