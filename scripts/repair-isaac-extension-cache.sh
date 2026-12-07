#!/usr/bin/env bash
set -euo pipefail

ISAAC="${1:-${ISAAC_ROOT:-$HOME/isaacsim}}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/common-env.sh"

KIT="$ISAAC/kit/kit"
APP="$ISAAC/apps/isaacsim.exp.base.kit"
CACHE="$ISAAC/extscache"
WARP_VERSION="$ISAAC_RADEON_WARP_VERSION"

[[ -x "$KIT" ]] || { echo "ISAAC_EXT_CACHE_REPAIR=BLOCK missing_kit"; exit 2; }
[[ -f "$APP" ]] || { echo "ISAAC_EXT_CACHE_REPAIR=BLOCK missing_base_app"; exit 2; }
mkdir -p "$CACHE"

cache_health() {
  has_robot_schema=0
  has_usd_runtime=0
  has_pinned_warp=0

  shopt -s nullglob
  robot_candidates=("$CACHE"/isaacsim.anim.robot.schema-*)
  (( ${#robot_candidates[@]} > 0 )) && has_robot_schema=1

  warp_candidates=("$CACHE"/omni.warp.core-"$WARP_VERSION"*)
  for ext in "${warp_candidates[@]}"; do
    if [[ -e "$ext" ]]; then
      has_pinned_warp=1
      break
    fi
    if [[ -L "$ext" ]]; then
      echo "ISAAC_EXT_CACHE_REMOVE_DANGLING_WARP_LINK=$ext"
      rm -f "$ext"
    fi
  done

  for bin in "$CACHE"/omni.usd.libs-*/bin; do
    [[ -d "$bin" ]] || continue
    if [[ -f "$bin/libusd_tf.so" && -f "$bin/libusd_sdf.so" && -f "$bin/libusd_vt.so" ]]; then
      has_usd_runtime=1
      break
    fi
  done
  shopt -u nullglob
}

cache_health
echo "ISAAC_EXT_CACHE_ROBOT_SCHEMA_PRESENT=$has_robot_schema"
echo "ISAAC_EXT_CACHE_USD_RUNTIME_PRESENT=$has_usd_runtime"
echo "ISAAC_EXT_CACHE_WARP_PIN=$WARP_VERSION"
echo "ISAAC_EXT_CACHE_PINNED_WARP_PRESENT=$has_pinned_warp"
if (( has_robot_schema == 1 && has_usd_runtime == 1 && has_pinned_warp == 1 )); then
  echo "ISAAC_EXT_CACHE_REPAIR=ALREADY_HEALTHY"
  exit 0
fi

isaac_radeon_add_ext_folders "$ISAAC"
isaac_radeon_process_timeout_args "${ISAAC_RADEON_EXT_PRECACHE_TIMEOUT_S:-900}"

set +e
PYTHONNOUSERSITE=1 "${ISAAC_RADEON_PROCESS_TIMEOUT_CMD[@]}" "$KIT" "$APP" \
  "${ISAAC_RADEON_EXT_ARGS[@]}" \
  --ext-precache-mode \
  --/app/settings/persistent=0 \
  --/app/settings/loadUserConfig=0 \
  --/app/extensions/parallelPullEnabled=1 \
  --/app/extensions/detailedSolverExplanation=1 \
  --/app/extensions/mkdirExtFolders=0 \
  "--/app/extensions/registryCacheFull=$CACHE" \
  --/log/flushStandardStreamOutput=1
rc=$?
set -e

echo "ISAAC_EXT_CACHE_PRECACHE_RC=$rc"
if (( rc != 0 )); then
  echo "ISAAC_EXT_CACHE_REPAIR=BLOCK precache_failed"
  exit "$rc"
fi

cache_health
echo "ISAAC_EXT_CACHE_ROBOT_SCHEMA_PRESENT_AFTER=$has_robot_schema"
echo "ISAAC_EXT_CACHE_USD_RUNTIME_PRESENT_AFTER=$has_usd_runtime"
echo "ISAAC_EXT_CACHE_PINNED_WARP_PRESENT_AFTER=$has_pinned_warp"
if (( has_robot_schema != 1 || has_usd_runtime != 1 || has_pinned_warp != 1 )); then
  echo "ISAAC_EXT_CACHE_REPAIR=BLOCK incomplete_after_precache"
  exit 97
fi

echo "ISAAC_EXT_CACHE_REPAIR=PASS"
