#!/usr/bin/env bash
set -euo pipefail

ISAAC="${1:-${ISAAC_ROOT:-$HOME/isaacsim}}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/common-env.sh"

KIT="$ISAAC/kit/kit"
APP="$ISAAC/apps/isaacsim.exp.base.kit"
CACHE="$ISAAC/extscache"
PROBE="$ROOT/scripts/probe-isaac-warp-runtime.py"
LOG="${ISAAC_RADEON_WARP_PREFLIGHT_LOG:-$ROOT/.runtime/warp-preflight.log}"
WARP_VERSION="$ISAAC_RADEON_WARP_VERSION"

[[ -x "$KIT" ]] || { echo "ISAAC_WARP_PREFLIGHT=BLOCK missing_kit"; exit 71; }
[[ -f "$APP" ]] || { echo "ISAAC_WARP_PREFLIGHT=BLOCK missing_base_app"; exit 71; }
[[ -d "$CACHE" ]] || { echo "ISAAC_WARP_PREFLIGHT=BLOCK missing_extscache"; exit 71; }
[[ -f "$PROBE" ]] || { echo "ISAAC_WARP_PREFLIGHT=BLOCK missing_probe"; exit 71; }

shopt -s nullglob
cores=("$CACHE"/omni.warp.core-"$WARP_VERSION"*)
shopt -u nullglob
if (( ${#cores[@]} == 0 )); then
  echo "ISAAC_WARP_PREFLIGHT=BLOCK missing_pinned_omni_warp_core version=$WARP_VERSION"
  exit 72
fi

for ext in "${cores[@]}"; do
  resolved="$(readlink -f "$ext" 2>/dev/null || true)"
  echo "ISAAC_WARP_CORE_CANDIDATE=$ext"
  [[ -n "$resolved" ]] && echo "ISAAC_WARP_CORE_RESOLVED=$resolved"
done

mkdir -p "$(dirname "$LOG")"
isaac_radeon_add_ext_folders "$ISAAC"
isaac_radeon_isolated_user_config "$ROOT" warp-preflight
isaac_radeon_timeout_args 60000
isaac_radeon_process_timeout_args 120

set +e
PYTHONNOUSERSITE=1 "${ISAAC_RADEON_PROCESS_TIMEOUT_CMD[@]}" "$KIT" "$APP" \
  "${ISAAC_RADEON_EXT_ARGS[@]}" \
  "${ISAAC_RADEON_USER_ARGS[@]}" \
  "${ISAAC_RADEON_TIMEOUT_ARGS[@]}" \
  --/app/settings/persistent=0 \
  --/app/settings/loadUserConfig=0 \
  --/log/flushStandardStreamOutput=1 \
  --exec "$PROBE" \
  2>&1 | tee "$LOG"
kit_rc=${PIPESTATUS[0]}
set -e

echo "ISAAC_WARP_KIT_RC=$kit_rc"
if (( kit_rc != 0 )); then
  echo "ISAAC_WARP_PREFLIGHT=BLOCK kit_runtime rc=$kit_rc"
  exit 74
fi

if ! grep -Fq "ISAAC_WARP_VERSION=$WARP_VERSION" "$LOG"; then
  echo "ISAAC_WARP_PREFLIGHT=BLOCK wrong_or_missing_warp_version expected=$WARP_VERSION"
  exit 75
fi
if ! grep -Fq 'ISAAC_WARP_TOPLEVEL=PASS' "$LOG"; then
  echo "ISAAC_WARP_PREFLIGHT=BLOCK missing_runtime_marker"
  exit 76
fi
if grep -Fq "Failed to import python module omni.warp.core" "$LOG"; then
  echo "ISAAC_WARP_PREFLIGHT=BLOCK omni_warp_core_startup_failed"
  exit 77
fi
if grep -Fq "module 'warp' has no attribute 'int32'" "$LOG"; then
  echo "ISAAC_WARP_PREFLIGHT=BLOCK warp_int32_missing"
  exit 78
fi

echo "ISAAC_WARP_PREFLIGHT=PASS"
