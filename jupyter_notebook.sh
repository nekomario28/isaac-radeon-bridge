#!/usr/bin/env bash
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
# Official-parity ./jupyter_notebook.sh launcher for AMD Radeon Linux.

set -euo pipefail

SELF="$(readlink -f "${BASH_SOURCE[0]}" 2>/dev/null || printf '%s' "${BASH_SOURCE[0]}")"
ROOT="$(cd "$(dirname "$SELF")" && pwd)"

# shellcheck source=setup_python_env.sh
source "$ROOT/setup_python_env.sh"
if [[ -f "$ROOT/setup_ros_env.sh" ]]; then
  # shellcheck source=setup_ros_env.sh
  source "$ROOT/setup_ros_env.sh"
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

export JUPYTER_PATH="$ISAAC_ROOT/jupyter_kernel${JUPYTER_PATH:+:$JUPYTER_PATH}"
exec "$python_exe" -m notebook "$@"
