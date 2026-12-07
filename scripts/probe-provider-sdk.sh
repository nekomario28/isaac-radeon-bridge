#!/usr/bin/env bash
set -euo pipefail
ISAAC="${1:-}"
SOURCE_ROOT="${2:-${ISAAC_SOURCE_ROOT:-}}"
[[ -d "$ISAAC" ]] || { echo "usage: $0 /path/to/isaac-sim [isaac-source-root]" >&2; exit 2; }

find_first() {
  local pattern="$1"
  find "$ISAAC" \( -type f -o -type l \) -path "$pattern" -print -quit 2>/dev/null || true
}

CARB="${ISAAC_CARB_INCLUDE_OVERRIDE:+$ISAAC_CARB_INCLUDE_OVERRIDE/carb/PluginUtils.h}"
if [[ -z "$CARB" || ! -e "$CARB" ]]; then
  CARB="$(find_first '*/carb/PluginUtils.h')"
fi
CARB_LIB="${ISAAC_CARB_LIBRARY:-}"
if [[ -z "$CARB_LIB" || ! -e "$CARB_LIB" ]]; then
  CARB_LIB="$(find_first '*/libcarb.so')"
fi
READER="$(find_first '*/isaacsim/core/experimental/prims/IPrimDataReader.h')"
MANAGER="$(find_first '*/isaacsim/core/experimental/prims/IPrimDataReaderManager.h')"
if [[ -z "$READER" && -n "$SOURCE_ROOT" ]]; then
  candidate="$SOURCE_ROOT/source/extensions/isaacsim.core.experimental.prims/include/isaacsim/core/experimental/prims/IPrimDataReader.h"
  [[ -f "$candidate" ]] && READER="$candidate"
fi
if [[ -z "$MANAGER" && -n "$SOURCE_ROOT" ]]; then
  candidate="$SOURCE_ROOT/source/extensions/isaacsim.core.experimental.prims/include/isaacsim/core/experimental/prims/IPrimDataReaderManager.h"
  [[ -f "$candidate" ]] && MANAGER="$candidate"
fi
USD_STAGE_CACHE="$(find_first '*/pxr/usd/usdUtils/stageCache.h')"

echo "PROVIDER_SDK_CARB=${CARB:-MISSING}"
echo "PROVIDER_SDK_CARB_LIBRARY=${CARB_LIB:-MISSING}"
echo "PROVIDER_SDK_READER=${READER:-MISSING}"
echo "PROVIDER_SDK_MANAGER=${MANAGER:-MISSING}"
echo "PROVIDER_SDK_USD_STAGE_CACHE=${USD_STAGE_CACHE:-MISSING}"

if [[ -n "$CARB" && -n "$CARB_LIB" && -n "$READER" && -n "$MANAGER" ]]; then
  echo "PROVIDER_SDK_HEADERS=PASS"
  exit 0
fi

echo "PROVIDER_SDK_HEADERS=BLOCKED"
exit 3
