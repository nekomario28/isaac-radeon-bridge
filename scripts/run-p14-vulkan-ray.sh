#!/usr/bin/env bash
set -euo pipefail

LOG="${1:-results/p14/vulkan-ray.log}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/common-env.sh"
isaac_radeon_select_vulkan_device

mkdir -p "$(dirname "$LOG")" "$ROOT/build/p14/shaders"
BIN="$ROOT/build/p14/vulkan-ray"
VULKAN_HEADERS="$ROOT/_deps/Vulkan-Headers"
GLSLANG_SRC="$ROOT/_deps/glslang"
GLSLANG_BUILD="$ROOT/build/glslang"

{
  echo "PROFILE=p14-vulkan-ray"
  echo "MESA_VK_DEVICE_SELECT_EFFECTIVE=${MESA_VK_DEVICE_SELECT:-<unset>}"
  echo "SOURCE=$ROOT/tools/p14-vulkan-ray.cpp"
  isaac_radeon_log_host_gpu
} | tee "$LOG"

for tool in g++ git cmake python3; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "P14_BUILD_ERROR=${tool}_not_found" | tee -a "$LOG"
    echo "RUNNER_EXIT_CODE=90" | tee -a "$LOG"
    exit 90
  fi
done

set +e
"$ROOT/scripts/bootstrap-vulkan-headers.sh" "$VULKAN_HEADERS" >> "$LOG" 2>&1
headers_rc=$?
set -e
if [[ $headers_rc -ne 0 ]]; then
  echo "P14_BUILD_ERROR=vulkan_headers_bootstrap_failed" | tee -a "$LOG"
  echo "P14_BUILD_RC=$headers_rc" | tee -a "$LOG"
  echo "RUNNER_EXIT_CODE=91" | tee -a "$LOG"
  exit 91
fi

set +e
"$ROOT/scripts/bootstrap-glslang.sh" "$GLSLANG_SRC" "$GLSLANG_BUILD" >> "$LOG" 2>&1
glslang_rc=$?
set -e
if [[ $glslang_rc -ne 0 ]]; then
  echo "P14_BUILD_ERROR=glslang_bootstrap_failed" | tee -a "$LOG"
  echo "P14_BUILD_RC=$glslang_rc" | tee -a "$LOG"
  echo "RUNNER_EXIT_CODE=92" | tee -a "$LOG"
  exit 92
fi

GLSLANG="$GLSLANG_BUILD/StandAlone/glslang"
[[ -x "$GLSLANG" ]] || {
  echo "P14_BUILD_ERROR=glslang_binary_missing" | tee -a "$LOG"
  echo "RUNNER_EXIT_CODE=93" | tee -a "$LOG"
  exit 93
}

compile_shader() {
  local src="$1"
  local out="$2"
  "$GLSLANG" -V --target-env vulkan1.2 "$src" -o "$out" >> "$LOG" 2>&1
}

set +e
compile_shader "$ROOT/shaders/p14-ray-query.comp" "$ROOT/build/p14/shaders/ray-query.comp.spv"
q_rc=$?
compile_shader "$ROOT/shaders/p14-raygen.rgen" "$ROOT/build/p14/shaders/raygen.rgen.spv"
rgen_rc=$?
compile_shader "$ROOT/shaders/p14-raymiss.rmiss" "$ROOT/build/p14/shaders/raymiss.rmiss.spv"
miss_rc=$?
compile_shader "$ROOT/shaders/p14-rayhit.rchit" "$ROOT/build/p14/shaders/rayhit.rchit.spv"
hit_rc=$?
set -e
if (( q_rc != 0 || rgen_rc != 0 || miss_rc != 0 || hit_rc != 0 )); then
  echo "P14_BUILD_ERROR=shader_compile_failed query=$q_rc rgen=$rgen_rc miss=$miss_rc hit=$hit_rc" | tee -a "$LOG"
  echo "RUNNER_EXIT_CODE=94" | tee -a "$LOG"
  exit 94
fi
echo "P14_SHADERS=PASS" | tee -a "$LOG"

set +e
g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Wpedantic \
  -I"$VULKAN_HEADERS/include" \
  "$ROOT/tools/p14-vulkan-ray.cpp" \
  -Wl,-l:libvulkan.so.1 -o "$BIN" \
  >> "$LOG" 2>&1
build_rc=$?
set -e
if [[ $build_rc -ne 0 ]]; then
  echo "P14_BUILD_ERROR=compile_or_link_failed" | tee -a "$LOG"
  echo "P14_BUILD_RC=$build_rc" | tee -a "$LOG"
  echo "RUNNER_EXIT_CODE=95" | tee -a "$LOG"
  exit 95
fi
echo "P14_BUILD=PASS" | tee -a "$LOG"

runner=(
  "$BIN"
  "$ROOT/build/p14/shaders/ray-query.comp.spv"
  "$ROOT/build/p14/shaders/raygen.rgen.spv"
  "$ROOT/build/p14/shaders/raymiss.rmiss.spv"
  "$ROOT/build/p14/shaders/rayhit.rchit.spv"
)
if command -v timeout >/dev/null 2>&1; then
  runner=(timeout --signal=TERM --kill-after=5s 180s "${runner[@]}")
fi

set +e
"${runner[@]}" 2>&1 | tee -a "$LOG"
status=${PIPESTATUS[0]}
set -e

echo "RUNNER_EXIT_CODE=$status" | tee -a "$LOG"
exit "$status"
