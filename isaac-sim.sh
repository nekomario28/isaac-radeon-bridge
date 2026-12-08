#!/usr/bin/env bash
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
# Official-parity ./isaac-sim.sh launcher for AMD Radeon Linux.
#
# Supports all official isaac-sim.sh flags (--no-ros-env, --no-window, --headless,
# --/setting=value, etc.) plus seamless Radeon convenience flags:
#   --open <scene.usd>    Open a USD stage and auto-route any NVIDIA RTX sensor nodes
#   --urdf <robot.urdf>   Import a URDF onto a shadowed studio stage automatically
#   --ros2-bridge         Enable isaac.radeon.ros2.cpu Vulkan Ray-Query/Storm ROS 2 bridge
#   --sensor-compat       Enable opt-in Radeon Camera/LidarRtx Python import hook
#   --with-cpu-provider   Enable CPU primdata provider & sensory_lite extensions

set -euo pipefail

SELF="$(readlink -f "${BASH_SOURCE[0]}" 2>/dev/null || printf '%s' "${BASH_SOURCE[0]}")"
ROOT="$(cd "$(dirname "$SELF")" && pwd)"

export RESOURCE_NAME="IsaacSim"
export OLD_PYTHONPATH="${PYTHONPATH:-}"

no_ros_env=false
with_cpu_provider=false
with_ros2=false
open_usd=""
import_urdf=""
kit_args=()

while [[ $# -gt 0 ]]; do
  arg="$1"
  case "$arg" in
    --no-ros-env)
      no_ros_env=true
      echo "Skipping automatic ROS environment setup"
      ;;
    --headless)
      kit_args+=("--no-window")
      ;;
    --with-cpu-provider)
      with_cpu_provider=true
      ;;
    --with-ros2|--ros2-bridge)
      with_ros2=true
      ;;
    --sensor-compat)
      export ISAAC_RADEON_SENSOR_COMPAT=1
      ;;
    --open)
      shift
      [[ $# -gt 0 ]] || { echo "--open requires a USD file path" >&2; exit 2; }
      open_usd="$1"
      ;;
    --urdf)
      shift
      [[ $# -gt 0 ]] || { echo "--urdf requires a URDF file path" >&2; exit 2; }
      import_urdf="$1"
      ;;
    *)
      kit_args+=("$arg")
      ;;
  esac
  shift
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

if [[ "$with_cpu_provider" == true ]]; then
  extra_args+=(
    "--enable" "isaac.radeon.cpu.primdata.provider"
    "--enable" "isaac.radeon.sensory.lite"
  )
fi

if [[ "$with_ros2" == true && -z "$open_usd" && -z "$import_urdf" ]]; then
  extra_args+=(
    "--enable" "isaac.radeon.ros2.cpu"
  )
fi

if [[ -n "$open_usd" || -n "$import_urdf" ]]; then
  [[ -n "$open_usd" ]] && export ISAAC_RADEON_OPEN_USD="$open_usd"
  [[ -n "$import_urdf" ]] && export ISAAC_RADEON_IMPORT_URDF="$import_urdf"
  [[ "$with_ros2" == true ]] && export ISAAC_RADEON_SEAMLESS_ROS2=1
  extra_args+=(
    "--exec" "$ROOT/scripts/isaac-sim-seamless-open.py"
  )
fi

exec "$ISAAC_ROOT/kit/kit" "$ROOT/compat/apps/isaacsim.exp.full.kit" "${extra_args[@]}" "${kit_args[@]}"
