#!/usr/bin/env bash
set -euo pipefail

LOG="${1:-results/p22/vulkan-drm-timeline-bridge.log}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/common-env.sh"
isaac_radeon_select_vulkan_device

mkdir -p "$(dirname "$LOG")" "$ROOT/build/p22"
BIN="$ROOT/build/p22/vulkan-drm-timeline-bridge"
SRC="$ROOT/tools/p22-vulkan-drm-timeline-bridge.cpp"
VULKAN_HEADERS="$ROOT/_deps/Vulkan-Headers"

{
  echo "PROFILE=p22-vulkan-drm-timeline-bridge"
  echo "MESA_VK_DEVICE_SELECT_EFFECTIVE=${MESA_VK_DEVICE_SELECT:-<unset>}"
  echo "SOURCE=$SRC"
  echo "KERNEL=$(uname -srmo)"
  isaac_radeon_log_host_gpu
} | tee "$LOG"

for tool in g++ git python3; do
  command -v "$tool" >/dev/null 2>&1 || {
    echo "P22_DRM_BRIDGE_BUILD_ERROR=${tool}_not_found" | tee -a "$LOG"
    echo "RUNNER_EXIT_CODE=90" | tee -a "$LOG"
    exit 90
  }
done

ISAAC_RADEON_MIN_FREE_GIB="${ISAAC_RADEON_MIN_FREE_GIB:-20}" \
ISAAC_RADEON_TARGET_FREE_GIB="${ISAAC_RADEON_TARGET_FREE_GIB:-21}" \
  bash "$ROOT/scripts/runner-preflight.sh" >> "$LOG" 2>&1 || {
    echo "P22_DRM_BRIDGE_BUILD_ERROR=runner_resource_preflight_failed" | tee -a "$LOG"
    echo "RUNNER_EXIT_CODE=91" | tee -a "$LOG"
    exit 91
  }
echo "P22_DRM_BRIDGE_RUNNER_PREFLIGHT=PASS" | tee -a "$LOG"

"$ROOT/scripts/bootstrap-vulkan-headers.sh" "$VULKAN_HEADERS" >> "$LOG" 2>&1 || {
  echo "P22_DRM_BRIDGE_BUILD_ERROR=vulkan_headers_bootstrap_failed" | tee -a "$LOG"
  echo "RUNNER_EXIT_CODE=92" | tee -a "$LOG"
  exit 92
}

set +e
g++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Wpedantic \
  -I"$VULKAN_HEADERS/include" \
  "$SRC" -Wl,-l:libvulkan.so.1 -ldl -o "$BIN" \
  >> "$LOG" 2>&1
build_rc=$?
set -e
if [[ $build_rc -ne 0 ]]; then
  echo "P22_DRM_BRIDGE_BUILD_ERROR=compile_or_link_failed" | tee -a "$LOG"
  echo "P22_DRM_BRIDGE_BUILD_RC=$build_rc" | tee -a "$LOG"
  echo "RUNNER_EXIT_CODE=93" | tee -a "$LOG"
  exit 93
fi
echo "P22_DRM_BRIDGE_BUILD=PASS" | tee -a "$LOG"

runner=("$BIN")
if command -v timeout >/dev/null 2>&1; then
  runner=(timeout --signal=TERM --kill-after=5s 120s "$BIN")
fi

set +e
"${runner[@]}" 2>&1 | tee -a "$LOG"
status=${PIPESTATUS[0]}
set -e

echo "RUNNER_EXIT_CODE=$status" | tee -a "$LOG"
exit "$status"
