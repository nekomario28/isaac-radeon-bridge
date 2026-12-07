#!/usr/bin/env bash
set -euo pipefail
ISAAC="${1:-}"
LOG="${2:-results/native-sensor-binding.log}"
[[ -d "$ISAAC" ]] || { echo "usage: $0 /path/to/isaac-sim [log]" >&2; exit 2; }

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/common-env.sh"
isaac_radeon_add_ext_folders "$ISAAC"
isaac_radeon_isolated_user_config "$ROOT" native-sensor-binding
isaac_radeon_timeout_args 90000
isaac_radeon_process_timeout_args 120
export ISAAC_RADEON_ISAAC_ROOT="$ISAAC"

mkdir -p "$(dirname "$LOG")"
{
  echo "PROFILE=native-sensor-binding"
  echo "APP=$ROOT/apps/isaac.radeon.sensor.native.minimal.kit"
} | tee "$LOG"

set +e
"${ISAAC_RADEON_PROCESS_TIMEOUT_CMD[@]}"   "$ISAAC/kit/kit" "$ROOT/apps/isaac.radeon.sensor.native.minimal.kit"   "${ISAAC_RADEON_USER_ARGS[@]}"   "${ISAAC_RADEON_TIMEOUT_ARGS[@]}"   "${ISAAC_RADEON_EXT_ARGS[@]}"   --exec "$ROOT/scripts/probe-native-sensor-binding.py"   2>&1 | tee -a "$LOG"
status=${PIPESTATUS[0]}
set -e
isaac_radeon_runner_footer "$status" "$LOG"
exit "$status"
