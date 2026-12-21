#!/usr/bin/env bash
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
# Official-parity Python environment setup for AMD Radeon Linux.
# Usage: source ./setup_python_env.sh

if [[ -n "${ZSH_VERSION:-}" ]]; then
  eval '_irb_py_self="${(%):-%x}"'
else
  _irb_py_self="${BASH_SOURCE[0]}"
fi
_irb_py_self_real="$(readlink -f "$_irb_py_self" 2>/dev/null || printf '%s' "$_irb_py_self")"
_irb_py_root="$(cd "$(dirname "$_irb_py_self_real")" && pwd)"
# shellcheck source=scripts/radeon-compat-env.sh
source "$_irb_py_root/scripts/radeon-compat-env.sh"

isaac_radeon_configure_runtime_env "$_irb_py_root"

# Source official Isaac Sim's generated Python paths (preserving our ZLUDA/ROCm prefix).
# Guard against self-recursion when setup_python_env.sh is symlinked into a directory
# (such as a pip-installed isaacsim package) that had no original setup_python_env.sh.
if [[ -f "$ISAAC_ROOT/setup_python_env.sh.nvidia-orig" ]]; then
  _irb_official_py_env="$ISAAC_ROOT/setup_python_env.sh.nvidia-orig"
else
  _irb_official_py_env="$ISAAC_ROOT/setup_python_env.sh"
fi

if [[ -f "$_irb_official_py_env" ]]; then
  _irb_official_py_env_real="$(readlink -f "$_irb_official_py_env" 2>/dev/null || printf '%s' "$_irb_official_py_env")"
  if [[ "$_irb_official_py_env_real" != "$_irb_py_self_real" ]]; then
    # Official setup_python_env.sh references bare $PYTHONPATH / $LD_LIBRARY_PATH,
    # so ensure both are initialized before sourcing under `set -u`.
    export PYTHONPATH="${PYTHONPATH:-}"
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
    # shellcheck disable=SC1090
    source "$_irb_official_py_env"
  fi
fi

# Keep our Radeon compatibility EXP_PATH & core env variables authoritative.
export CARB_APP_PATH="$ISAAC_ROOT/kit"
export ISAAC_PATH="$ISAAC_ROOT"
export EXP_PATH="${ISAAC_RADEON_EXP_PATH:-$_irb_py_root/compat/apps}"
export RESOURCE_NAME="IsaacSim"

case ":${PYTHONPATH:-}:" in
  *":$_irb_py_root/compat/python:"*) ;;
  *) export PYTHONPATH="$_irb_py_root/compat/python${PYTHONPATH:+:$PYTHONPATH}" ;;
esac

# Ensure libcarb.so is preloaded (matches official python.sh WAR) while keeping shims intact.
if [[ -f "$ISAAC_ROOT/kit/libcarb.so" ]]; then
  case ":${LD_PRELOAD:-}:" in
    *":$ISAAC_ROOT/kit/libcarb.so:"*) ;;
    *) export LD_PRELOAD="$ISAAC_ROOT/kit/libcarb.so${LD_PRELOAD:+:$LD_PRELOAD}" ;;
  esac
fi

unset _irb_py_self _irb_py_self_real _irb_py_root _irb_official_py_env _irb_official_py_env_real
