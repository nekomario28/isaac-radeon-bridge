#!/usr/bin/env bash
set -euo pipefail

LOG="${1:-results/p19/chained-ab-bench.log}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/common-env.sh"
isaac_radeon_select_vulkan_device

mkdir -p "$(dirname "$LOG")" "$ROOT/build/p19/shaders"
VULKAN_HEADERS="$ROOT/_deps/Vulkan-Headers"
GLSLANG_SRC="$ROOT/_deps/glslang"
GLSLANG_BUILD="$ROOT/build/glslang"
GLSLANG="$GLSLANG_BUILD/StandAlone/glslang"
if [[ ! -x "$GLSLANG" ]]; then
  GLSLANG="$(command -v glslangValidator || true)"
fi
if [[ -z "$GLSLANG" || ! -x "$GLSLANG" ]]; then
  "$ROOT/scripts/bootstrap-glslang.sh" "$GLSLANG_SRC" "$GLSLANG_BUILD" >> "$LOG" 2>&1
  GLSLANG="$GLSLANG_BUILD/StandAlone/glslang"
fi
"$ROOT/scripts/bootstrap-vulkan-headers.sh" "$VULKAN_HEADERS" >> "$LOG" 2>&1

RAY_SPV="$ROOT/build/p19/shaders/ray-query.comp.spv"
SUMMARY_SPV="$ROOT/build/p19/shaders/lidar-summary.comp.spv"
POINT_SPV="$ROOT/build/p19/shaders/lidar-pointcloud.comp.spv"
BACKEND_LIB="$ROOT/build/p19/libisaac_radeon_vulkan_ray.so"

{
  echo "PROFILE=p19-chained-ab-bench"
  echo "MESA_VK_DEVICE_SELECT_EFFECTIVE=${MESA_VK_DEVICE_SELECT:-<unset>}"
  isaac_radeon_log_host_gpu
} | tee "$LOG"

"$GLSLANG" -V --target-env vulkan1.2 "$ROOT/shaders/p17-ray-query.comp" -o "$RAY_SPV" >> "$LOG" 2>&1
"$GLSLANG" -V --target-env vulkan1.2 "$ROOT/shaders/p18-lidar-summary.comp" -o "$SUMMARY_SPV" >> "$LOG" 2>&1
"$GLSLANG" -V --target-env vulkan1.2 "$ROOT/shaders/p19-lidar-pointcloud.comp" -o "$POINT_SPV" >> "$LOG" 2>&1
g++ -std=c++20 -O3 -DNDEBUG -fPIC -shared -Wall -Wextra -Wpedantic \
  -I"$VULKAN_HEADERS/include" "$ROOT/tools/p19-vulkan-pointcloud-consumer.cpp" \
  -Wl,-l:libvulkan.so.1 -o "$BACKEND_LIB" >> "$LOG" 2>&1
echo "P19_CHAINED_BUILD=PASS" | tee -a "$LOG"

PYTHONDONTWRITEBYTECODE=1 python3 "$ROOT/scripts/probe-p19-chained-ab.py" \
  --lib "$BACKEND_LIB" \
  --ray-spv "$RAY_SPV" \
  --summary-spv "$SUMMARY_SPV" \
  --point-spv "$POINT_SPV" \
  --frames "${P19_BENCH_FRAMES:-64}" \
  --rounds "${P19_BENCH_ROUNDS:-3}" 2>&1 | tee -a "$LOG"
