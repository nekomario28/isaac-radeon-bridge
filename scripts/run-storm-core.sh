#!/usr/bin/env bash
set -euo pipefail
ISAAC="${1:-}"
LOG="${2:-results/storm-core.log}"
[[ -d "$ISAAC" ]] || { echo "usage: $0 /path/to/isaac-sim [log]" >&2; exit 2; }

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/common-env.sh"
isaac_radeon_select_vulkan_device
isaac_radeon_add_ext_folders "$ISAAC"
isaac_radeon_isolated_user_config "$ROOT" storm-core
isaac_radeon_timeout_args 60000
isaac_radeon_process_timeout_args 180
mkdir -p "$(dirname "$LOG")"

{
  echo "PROFILE=storm-core"
  echo "APP=$ROOT/apps/isaac.radeon.storm.core.kit"
  isaac_radeon_log_host_gpu
} | tee "$LOG"

set +e
"${ISAAC_RADEON_PROCESS_TIMEOUT_CMD[@]}" "$ISAAC/kit/kit" "$ROOT/apps/isaac.radeon.storm.core.kit" \
  "${ISAAC_RADEON_USER_ARGS[@]}" \
  "${ISAAC_RADEON_TIMEOUT_ARGS[@]}" \
  --vulkan \
  "${ISAAC_RADEON_EXT_ARGS[@]}" \
  --exec "$ROOT/scripts/probe-extension-graph.py" \
  2>&1 | tee -a "$LOG"
status=${PIPESTATUS[0]}
set -e
isaac_radeon_runner_footer "$status" "$LOG"
exit "$status"
