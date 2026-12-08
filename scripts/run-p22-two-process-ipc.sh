#!/usr/bin/env bash
set -euo pipefail

LOG="${1:-results/p22/two-process-vulkan-ros-ipc.log}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/common-env.sh"
isaac_radeon_select_vulkan_device

mkdir -p "$(dirname "$LOG")" "$ROOT/build/p22"
BIN="$ROOT/build/p22/p22-two-process-vulkan-ros-ipc"
SRC="$ROOT/tools/p22-two-process-vulkan-ros-ipc.cpp"
RENDEZVOUS_SRC="$ROOT/ros2/packages/vulkan_buffer/src/rendezvous.cpp"
VULKAN_HEADERS="$ROOT/_deps/Vulkan-Headers"

{
  echo 'PROFILE=p22-two-process-vulkan-ros-ipc'
  echo "MESA_VK_DEVICE_SELECT_EFFECTIVE=${MESA_VK_DEVICE_SELECT:-<unset>}"
  echo "SOURCE=$SRC"
  echo "RENDEZVOUS_SOURCE=$RENDEZVOUS_SRC"
  echo "KERNEL=$(uname -srmo)"
  isaac_radeon_log_host_gpu
} | tee "$LOG"

"$ROOT/scripts/bootstrap-vulkan-headers.sh" "$VULKAN_HEADERS" >> "$LOG" 2>&1

set +e
g++ -std=c++17 -O2 -DNDEBUG -Wall -Wextra -Wpedantic \
  -I"$VULKAN_HEADERS/include" \
  -I"$ROOT/ros2/packages/vulkan_buffer/include" \
  "$SRC" "$RENDEZVOUS_SRC" \
  -Wl,-l:libvulkan.so.1 -ldl -lpthread \
  -o "$BIN" >> "$LOG" 2>&1
build_rc=$?
set -e

if [[ $build_rc -ne 0 ]]; then
  echo "P22_TWO_PROCESS_BUILD=FAIL (rc=$build_rc)" | tee -a "$LOG"
  exit 93
fi
echo 'P22_TWO_PROCESS_BUILD=PASS' | tee -a "$LOG"

runner=("$BIN")
if command -v timeout >/dev/null 2>&1; then
  runner=(timeout --signal=TERM --kill-after=5s 60s "$BIN")
fi

set +e
"${runner[@]}" 2>&1 | tee -a "$LOG"
status=${PIPESTATUS[0]}
set -e

echo "RUNNER_EXIT_CODE=$status" | tee -a "$LOG"
exit "$status"
