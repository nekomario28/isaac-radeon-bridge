#!/usr/bin/env bash
set -euo pipefail

LOG="${1:-results/p13/vulkan-compute.log}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/common-env.sh"
isaac_radeon_select_vulkan_device

mkdir -p "$(dirname "$LOG")" "$ROOT/build/p13"
BIN="$ROOT/build/p13/vulkan-compute"
SRC="$ROOT/tools/p13-vulkan-compute.cpp"
VULKAN_HEADERS="$ROOT/_deps/Vulkan-Headers"

{
  echo "PROFILE=p13-vulkan-compute"
  echo "MESA_VK_DEVICE_SELECT_EFFECTIVE=${MESA_VK_DEVICE_SELECT:-<unset>}"
  echo "SOURCE=$SRC"
  isaac_radeon_log_host_gpu
} | tee "$LOG"

if ! command -v g++ >/dev/null 2>&1; then
  echo "P13_BUILD_ERROR=g++ not found" | tee -a "$LOG"
  echo "RUNNER_EXIT_CODE=90" | tee -a "$LOG"
  exit 90
fi

set +e
"$ROOT/scripts/bootstrap-vulkan-headers.sh" "$VULKAN_HEADERS" >> "$LOG" 2>&1
headers_rc=$?
set -e
if [[ $headers_rc -ne 0 ]]; then
  echo "P13_BUILD_ERROR=vulkan_headers_bootstrap_failed" | tee -a "$LOG"
  echo "P13_VULKAN_HEADERS_RC=$headers_rc" | tee -a "$LOG"
  echo "RUNNER_EXIT_CODE=92" | tee -a "$LOG"
  exit 92
fi

[[ -f "$VULKAN_HEADERS/include/vulkan/vulkan.h" ]] || {
  echo "P13_BUILD_ERROR=vulkan_header_missing_after_bootstrap" | tee -a "$LOG"
  echo "RUNNER_EXIT_CODE=92" | tee -a "$LOG"
  exit 92
}

set +e
g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Wpedantic \
  -I"$VULKAN_HEADERS/include" \
  "$SRC" -Wl,-l:libvulkan.so.1 -o "$BIN" \
  >> "$LOG" 2>&1
build_rc=$?
set -e
if [[ $build_rc -ne 0 ]]; then
  echo "P13_BUILD_ERROR=compile_or_link_failed" | tee -a "$LOG"
  echo "P13_BUILD_RC=$build_rc" | tee -a "$LOG"
  echo "RUNNER_EXIT_CODE=91" | tee -a "$LOG"
  exit 91
fi

echo "P13_BUILD=PASS" | tee -a "$LOG"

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
