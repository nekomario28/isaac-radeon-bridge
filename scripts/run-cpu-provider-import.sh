#!/usr/bin/env bash
set -euo pipefail
ISAAC="${1:-}"
LOG="${2:-results/cpu-provider-import.log}"
[[ -d "$ISAAC" ]] || { echo "usage: $0 /path/to/isaac-sim [log]" >&2; exit 2; }

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PLUGIN="$ROOT/extensions/isaac.radeon.primdata.cpu/bin/libisaac.radeon.primdata.cpu.plugin.so"

if [[ ! -f "$PLUGIN" ]]; then
  echo "CPU provider plugin is not built: $PLUGIN" >&2
  echo "Run scripts/probe-provider-sdk.sh and build the extension first." >&2
  exit 3
fi

source "$ROOT/scripts/common-env.sh"
isaac_radeon_add_ext_folders "$ISAAC"
ISAAC_RADEON_EXT_ARGS+=(--ext-folder "$ROOT/extensions")
isaac_radeon_isolated_user_config "$ROOT" cpu-provider-import
isaac_radeon_timeout_args 90000
isaac_radeon_process_timeout_args 120

mkdir -p "$(dirname "$LOG")"
{
  echo "PROFILE=cpu-provider-import"
  echo "APP=$ROOT/apps/isaac.radeon.cpu.provider.import.kit"
} | tee "$LOG"

set +e
"${ISAAC_RADEON_PROCESS_TIMEOUT_CMD[@]}"   "$ISAAC/kit/kit" "$ROOT/apps/isaac.radeon.cpu.provider.import.kit"   "${ISAAC_RADEON_USER_ARGS[@]}"   "${ISAAC_RADEON_TIMEOUT_ARGS[@]}"   "${ISAAC_RADEON_EXT_ARGS[@]}"   --exec "$ROOT/scripts/probe-cpu-provider-import.py"   2>&1 | tee -a "$LOG"
status=${PIPESTATUS[0]}
set -e
isaac_radeon_runner_footer "$status" "$LOG"
exit "$status"
