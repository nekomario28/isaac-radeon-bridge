#!/usr/bin/env bash
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
# Official-parity ./python.sh launcher for unmodified Isaac Sim standalone Python scripts on AMD Radeon.
#
# Usage:
#   ./python.sh path/to/script.py [args...]
#   ./python.sh --newton path/to/script.py [args...]
#   ./python.sh --lldb-debug path/to/script.py [args...]

set -euo pipefail

SELF="$(readlink -f "${BASH_SOURCE[0]}" 2>/dev/null || printf '%s' "${BASH_SOURCE[0]}")"
ROOT="$(cd "$(dirname "$SELF")" && pwd)"

use_lldb=false
use_newton=false
no_ros_env=false
force_pathtracer=""
filtered_args=()

for arg in "$@"; do
  case "$arg" in
    --lldb-debug)
      use_lldb=true
      ;;
    --newton)
      use_newton=true
      ;;
    --no-ros-env)
      no_ros_env=true
      ;;
    --radeon-pathtracer)
      force_pathtracer="1"
      ;;
    --storm)
      force_pathtracer="0"
      ;;
    *)
      filtered_args+=("$arg")
      ;;
  esac
done

# shellcheck source=setup_python_env.sh
source "$ROOT/setup_python_env.sh"
isaac_radeon_apply_renderer_mode "$ROOT" "$force_pathtracer"

# Auto-wire bundled ROS 2 shared libraries (matching official isaac-sim.sh) so
# unmodified isaacsim.ros2.bridge standalone scripts work out-of-the-box on any Linux distro.
if [[ "$no_ros_env" == false && -f "$ROOT/setup_ros_env.sh" ]]; then
  # shellcheck source=setup_ros_env.sh
  source "$ROOT/setup_ros_env.sh"
fi

if [[ "$use_newton" == true ]]; then
  export ISAAC_RADEON_NEWTON_EXPERIENCE="$ROOT/compat/apps/isaacsim.exp.base.newton.python.kit"
  # Create a tiny per-PID experience overlay preserving the relative ${app}/../../extensions layout
  # so SimulationApp() picks Newton by default and still resolves local Radeon bridge extensions.
  _newton_exp_dir="$(mktemp -d "${TMPDIR:-/tmp}/isaac-radeon-newton-exp.XXXXXX")"
  trap 'rm -rf "$_newton_exp_dir"' EXIT
  mkdir -p "$_newton_exp_dir/compat/apps"
  ln -s "$ROOT/extensions" "$_newton_exp_dir/extensions"
  ln -s "$ROOT/compat/apps/isaac.radeon.compat.base.kit" "$_newton_exp_dir/compat/apps/isaac.radeon.compat.base.kit"
  ln -s "$ROOT/compat/apps/isaacsim.exp.base.kit" "$_newton_exp_dir/compat/apps/isaacsim.exp.base.kit"
  ln -s "$ROOT/compat/apps/isaacsim.exp.base.newton.python.kit" "$_newton_exp_dir/compat/apps/isaacsim.exp.base.python.kit"
  ln -s "$ROOT/compat/apps/isaacsim.exp.base.newton.python.kit" "$_newton_exp_dir/compat/apps/omni.isaac.sim.python.kit"
  export EXP_PATH="$_newton_exp_dir/compat/apps"
fi

python_exe="${PYTHONEXE:-}"
if [[ -z "$python_exe" ]]; then
  if [[ -x "$ISAAC_ROOT/kit/python/bin/python3" ]]; then
    python_exe="$ISAAC_ROOT/kit/python/bin/python3"
  elif [[ -n "${ISAAC_RADEON_PIP_PYTHON:-}" && -x "$ISAAC_RADEON_PIP_PYTHON" ]]; then
    python_exe="$ISAAC_RADEON_PIP_PYTHON"
  else
    python_exe="$ISAAC_ROOT/kit/python/bin/python3"
  fi
fi
if [[ ! -x "$python_exe" ]]; then
  echo "isaac-radeon-bridge: Python executable not found: $python_exe" >&2
  exit 2
fi

if [[ -n "${CONDA_PREFIX:-}" ]]; then
  echo "Warning: running in conda env, please deactivate before executing this script" >&2
fi

if [[ "$use_lldb" == true ]]; then
  if [[ "$use_newton" == true ]]; then
    lldb -o run "$python_exe" -- "${filtered_args[@]}"
    exit $?
  fi
  exec lldb -o run "$python_exe" -- "${filtered_args[@]}"
else
  if [[ "$use_newton" == true ]]; then
    "$python_exe" "${filtered_args[@]}"
    exit $?
  fi
  exec "$python_exe" "${filtered_args[@]}"
fi
