#!/usr/bin/env bash
set -euo pipefail
ISAAC="${1:-}"
LOG="${2:-results/cpu-provider-physx-coexist.log}"
[[ -d "$ISAAC" ]] || { echo "usage: $0 /path/to/isaac-sim [log]" >&2; exit 2; }

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PLUGIN="$ROOT/extensions/isaac.radeon.primdata.cpu/bin/libisaac.radeon.primdata.cpu.plugin.so"
[[ -f "$PLUGIN" ]] || { echo "CPU provider plugin is not built: $PLUGIN" >&2; exit 3; }

source "$ROOT/scripts/common-env.sh"
isaac_radeon_add_ext_folders "$ISAAC"
ISAAC_RADEON_EXT_ARGS+=(--ext-folder "$ROOT/extensions")
isaac_radeon_isolated_user_config "$ROOT" cpu-provider-physx-coexist
isaac_radeon_timeout_args 120000
isaac_radeon_process_timeout_args 150
mkdir -p "$(dirname "$LOG")"

{
  echo "PROFILE=cpu-provider-physx-coexist"
  echo "APP=$ROOT/apps/isaac.radeon.cpu.provider.raycast.kit"
} | tee "$LOG"

set +e
"${ISAAC_RADEON_PROCESS_TIMEOUT_CMD[@]}" \
  "$ISAAC/kit/kit" "$ROOT/apps/isaac.radeon.cpu.provider.raycast.kit" \
  "${ISAAC_RADEON_USER_ARGS[@]}" \
  "${ISAAC_RADEON_TIMEOUT_ARGS[@]}" \
  "${ISAAC_RADEON_EXT_ARGS[@]}" \
  --exec "$ROOT/scripts/probe-cpu-provider-physx-coexist.py" \
  2>&1 | tee -a "$LOG"
status=${PIPESTATUS[0]}
set -e

isaac_radeon_runner_footer "$status" "$LOG"
exit "$status"
