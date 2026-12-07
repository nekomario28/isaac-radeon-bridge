#!/usr/bin/env bash
set -euo pipefail

LOG="${1:-results/vulkan-timeline-submit/vulkan-submit-bench.log}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/common-env.sh"
isaac_radeon_select_vulkan_device

mkdir -p "$(dirname "$LOG")" "$ROOT/build/vulkan-timeline-submit"
BIN="$ROOT/build/vulkan-timeline-submit/vulkan-timeline-submit-bench"
SPV="$ROOT/build/vulkan-timeline-submit/vulkan-timeline-step.spv"
SRC="$ROOT/tools/vulkan-timeline-submit-bench.cpp"
SHADER="$ROOT/shaders/vulkan-timeline-step.comp"
VULKAN_HEADERS="$ROOT/_deps/Vulkan-Headers"

{
  echo "PROFILE=vulkan-timeline-submit-bench"
  echo "MESA_VK_DEVICE_SELECT_EFFECTIVE=${MESA_VK_DEVICE_SELECT:-<unset>}"
  echo "SOURCE=$SRC"
  isaac_radeon_log_host_gpu
} | tee "$LOG"

"$ROOT/scripts/bootstrap-vulkan-headers.sh" "$VULKAN_HEADERS" >> "$LOG" 2>&1

GLSLANG="$ROOT/build/glslang/bin/glslangValidator"
if [[ ! -x "$GLSLANG" ]]; then
  GLSLANG="$(command -v glslangValidator || true)"
fi
if [[ -z "$GLSLANG" || ! -x "$GLSLANG" ]]; then
  "$ROOT/scripts/bootstrap-glslang.sh" "$ROOT/_deps/glslang" "$ROOT/build/glslang" >> "$LOG" 2>&1
  GLSLANG="$ROOT/build/glslang/bin/glslangValidator"
fi

"$GLSLANG" --target-env vulkan1.2 -V "$SHADER" -o "$SPV" >> "$LOG" 2>&1
g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Wpedantic \
  -I"$VULKAN_HEADERS/include" \
  "$SRC" -Wl,-l:libvulkan.so.1 -o "$BIN" >> "$LOG" 2>&1
echo "VULKAN_TIMELINE_SUBMIT_BUILD=PASS" | tee -a "$LOG"

set +e
"$BIN" --spv "$SPV" --elements "${VULKAN_TIMELINE_SUBMIT_ELEMENTS:-4096}" \
  --steps "${VULKAN_TIMELINE_SUBMIT_STEPS:-64}" \
  --batches "${VULKAN_TIMELINE_SUBMIT_BATCHES:-16}" \
  --rounds "${VULKAN_TIMELINE_SUBMIT_ROUNDS:-3}" 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
set -e
echo "RUNNER_EXIT_CODE=$rc" | tee -a "$LOG"
exit "$rc"
