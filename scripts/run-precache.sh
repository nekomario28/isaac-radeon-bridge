#!/usr/bin/env bash
set -euo pipefail
ISAAC="${1:-}"
PROFILE="${2:-storm-core}"
LOG="${3:-results/precache-${PROFILE}.log}"
[[ -d "$ISAAC" ]] || { echo "usage: $0 /path/to/isaac-sim [storm-core|storm-window|physx] [log]" >&2; exit 2; }

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/common-env.sh"
isaac_radeon_add_ext_folders "$ISAAC"
isaac_radeon_isolated_user_config "$ROOT" "precache-${PROFILE}"
isaac_radeon_process_timeout_args 600

case "$PROFILE" in
  storm-core) APP="$ROOT/apps/isaac.radeon.storm.core.kit" ;;
  storm-window) APP="$ROOT/apps/isaac.radeon.storm.window.kit" ;;
  physx) APP="$ROOT/apps/isaac.radeon.physx.minimal.kit" ;;
  *) echo "unknown profile: $PROFILE" >&2; exit 2 ;;
esac

mkdir -p "$(dirname "$LOG")"
{
  echo "PROFILE=precache-${PROFILE}"
  echo "APP=$APP"
} | tee "$LOG"

set +e
"${ISAAC_RADEON_PROCESS_TIMEOUT_CMD[@]}" "$ISAAC/kit/kit" "$APP" \
  "${ISAAC_RADEON_USER_ARGS[@]}" \
  "${ISAAC_RADEON_EXT_ARGS[@]}" \
  --ext-precache-mode \
  2>&1 | tee -a "$LOG"
status=${PIPESTATUS[0]}
set -e
isaac_radeon_runner_footer "$status" "$LOG"
exit "$status"
