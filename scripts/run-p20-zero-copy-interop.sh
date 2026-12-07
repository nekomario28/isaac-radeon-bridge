#!/usr/bin/env bash
set -euo pipefail

ISAAC="${1:-${ISAAC_ROOT:-$HOME/isaacsim}}"
LOG="${2:-results/p20/zero-copy-interop.log}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/common-env.sh"
isaac_radeon_select_vulkan_device

export PYTHONNOUSERSITE=1
export TMPDIR="/tmp/isaac-radeon-p20-${USER:-runner}"
rm -rf "$TMPDIR"
mkdir -p "$TMPDIR" "$(dirname "$LOG")"
trap 'rm -rf "$TMPDIR"' EXIT

VULKAN_HEADERS="$ROOT/_deps/Vulkan-Headers"
GLSLANG_SRC="$ROOT/_deps/glslang"
GLSLANG_BUILD="$ROOT/build/glslang"
GLSLANG="$GLSLANG_BUILD/StandAlone/glslang"
BUILD="$ROOT/build/p20"
RAY_SPV="$BUILD/shaders/ray-query.comp.spv"
SUMMARY_SPV="$BUILD/shaders/lidar-summary.comp.spv"
POINT_SPV="$BUILD/shaders/lidar-pointcloud.comp.spv"
IMPORTER_SPV="$BUILD/shaders/imported-point-summary.comp.spv"
BACKEND_LIB="$BUILD/libisaac_radeon_vulkan_ray.so"
PROBE="$ROOT/scripts/probe-p20-zero-copy-interop.py"

{
  echo "PROFILE=p20-zero-copy-interop"
  echo "MESA_VK_DEVICE_SELECT_EFFECTIVE=${MESA_VK_DEVICE_SELECT:-<unset>}"
  echo "ISAAC=$ISAAC"
  echo "TMPDIR=$TMPDIR"
  echo "P20_REPEAT_IMPORTS=${P20_REPEAT_IMPORTS:-8}"
  df -h / "$TMPDIR" 2>/dev/null || true
  isaac_radeon_log_host_gpu
} | tee "$LOG"

for tool in g++ git cmake python3; do
  command -v "$tool" >/dev/null 2>&1 || {
    echo "P20_BUILD_ERROR=${tool}_not_found" | tee -a "$LOG"
    echo "RUNNER_EXIT_CODE=90" | tee -a "$LOG"
    exit 90
  }
done
[[ -x "$ISAAC/kit/kit" ]] || { echo "P20_BUILD_ERROR=isaac_kit_missing" | tee -a "$LOG"; exit 91; }
[[ -f "$ISAAC/apps/isaacsim.exp.base.kit" ]] || { echo "P20_BUILD_ERROR=isaac_base_app_missing" | tee -a "$LOG"; exit 91; }
[[ -f "$PROBE" ]] || { echo "P20_BUILD_ERROR=integration_probe_missing" | tee -a "$LOG"; exit 91; }

ISAAC_RADEON_MIN_FREE_GIB="${ISAAC_RADEON_MIN_FREE_GIB:-20}" \
ISAAC_RADEON_TARGET_FREE_GIB="${ISAAC_RADEON_TARGET_FREE_GIB:-21}" \
  bash "$ROOT/scripts/runner-preflight.sh" >> "$LOG" 2>&1 || {
    echo "P20_BUILD_ERROR=runner_resource_preflight_failed" | tee -a "$LOG"
    echo "RUNNER_EXIT_CODE=91" | tee -a "$LOG"
    exit 91
  }
echo "P20_RUNNER_PREFLIGHT=PASS" | tee -a "$LOG"

bash "$ROOT/scripts/repair-isaac-extension-cache.sh" "$ISAAC" >> "$LOG" 2>&1 || {
  echo "P20_BUILD_ERROR=isaac_extension_cache_repair_failed" | tee -a "$LOG"
  echo "RUNNER_EXIT_CODE=91" | tee -a "$LOG"
  exit 91
}
echo "P20_ISAAC_EXT_CACHE=PASS" | tee -a "$LOG"

bash "$ROOT/scripts/preflight-isaac-warp.sh" "$ISAAC" >> "$LOG" 2>&1 || {
  echo "P20_BUILD_ERROR=isaac_warp_preflight_failed" | tee -a "$LOG"
  echo "RUNNER_EXIT_CODE=91" | tee -a "$LOG"
  exit 91
}
echo "P20_WARP_PREFLIGHT=PASS" | tee -a "$LOG"

"$ROOT/scripts/bootstrap-vulkan-headers.sh" "$VULKAN_HEADERS" >> "$LOG" 2>&1 || {
  echo "P20_BUILD_ERROR=vulkan_headers_bootstrap_failed" | tee -a "$LOG"; exit 92; }
"$ROOT/scripts/bootstrap-glslang.sh" "$GLSLANG_SRC" "$GLSLANG_BUILD" >> "$LOG" 2>&1 || {
  echo "P20_BUILD_ERROR=glslang_bootstrap_failed" | tee -a "$LOG"; exit 93; }
[[ -x "$GLSLANG" ]] || { echo "P20_BUILD_ERROR=glslang_binary_missing" | tee -a "$LOG"; exit 93; }

# runner-preflight intentionally removes reproducible build state when disk is
# low, so recreate P20 outputs only after the resource/extension preflights.
mkdir -p "$BUILD/shaders"

set +e
"$GLSLANG" -V --target-env vulkan1.2 "$ROOT/shaders/p17-ray-query.comp" -o "$RAY_SPV" >> "$LOG" 2>&1
ray_shader_rc=$?
"$GLSLANG" -V --target-env vulkan1.2 "$ROOT/shaders/p18-lidar-summary.comp" -o "$SUMMARY_SPV" >> "$LOG" 2>&1
summary_shader_rc=$?
"$GLSLANG" -V --target-env vulkan1.2 "$ROOT/shaders/p19-lidar-pointcloud.comp" -o "$POINT_SPV" >> "$LOG" 2>&1
point_shader_rc=$?
"$GLSLANG" -V --target-env vulkan1.2 "$ROOT/shaders/p20-imported-point-summary.comp" -o "$IMPORTER_SPV" >> "$LOG" 2>&1
importer_shader_rc=$?
set -e
if (( ray_shader_rc != 0 || summary_shader_rc != 0 || point_shader_rc != 0 || importer_shader_rc != 0 )); then
  echo "P20_BUILD_ERROR=shader_compile_failed ray_rc=$ray_shader_rc summary_rc=$summary_shader_rc point_rc=$point_shader_rc importer_rc=$importer_shader_rc" | tee -a "$LOG"
  echo "RUNNER_EXIT_CODE=94" | tee -a "$LOG"
  exit 94
fi
echo "P20_SHADER=PASS" | tee -a "$LOG"

set +e
g++ -std=c++20 -O3 -DNDEBUG -fPIC -shared -Wall -Wextra -Wpedantic \
  -I"$VULKAN_HEADERS/include" \
  "$ROOT/tools/p20-vulkan-zero-copy-owned.cpp" \
  "$ROOT/tools/p20-vk-create-device-wrap.cpp" \
  -Wl,--wrap=vkCreateDevice \
  -Wl,--wrap=vkGetPhysicalDeviceExternalSemaphoreProperties \
  -Wl,-l:libvulkan.so.1 \
  -o "$BACKEND_LIB" >> "$LOG" 2>&1
backend_build_rc=$?
set -e
if (( backend_build_rc != 0 )); then
  echo "P20_BUILD_ERROR=backend_compile_or_link_failed rc=$backend_build_rc" | tee -a "$LOG"
  echo "RUNNER_EXIT_CODE=95" | tee -a "$LOG"
  exit 95
fi
echo "P20_BACKEND_BUILD=PASS" | tee -a "$LOG"

python3 -m unittest \
  tests.test_p18_async_lidar tests.test_p19_gpu_pointcloud tests.test_p20_zero_copy_interop \
  >> "$LOG" 2>&1 || {
  echo "P20_BUILD_ERROR=python_unit_tests_failed" | tee -a "$LOG"
  echo "RUNNER_EXIT_CODE=96" | tee -a "$LOG"
  exit 96
}
echo "P20_UNIT=PASS" | tee -a "$LOG"

export ISAAC_RADEON_VULKAN_RAY_LIB="$BACKEND_LIB"
export ISAAC_RADEON_VULKAN_RAY_SPV="$RAY_SPV"
export ISAAC_RADEON_P18_SUMMARY_SPV="$SUMMARY_SPV"
export ISAAC_RADEON_P19_POINT_SPV="$POINT_SPV"
export ISAAC_RADEON_P20_IMPORTER_SPV="$IMPORTER_SPV"
export ISAAC_RADEON_P18_SLOTS="${P20_SLOTS:-3}"
export ISAAC_RADEON_P18_MAX_RAYS="${P20_MAX_RAYS:-4096}"
export P20_REPEAT_IMPORTS="${P20_REPEAT_IMPORTS:-8}"
export ISAAC_RADEON_RAY_BACKEND=vulkan
export ISAAC_RADEON_RAY_BACKEND_STRICT=1
isaac_radeon_add_ext_folders "$ISAAC"
isaac_radeon_isolated_user_config "$ROOT" p20-zero-copy-interop
isaac_radeon_timeout_args 300000
isaac_radeon_process_timeout_args 900
KIT="${KIT_BIN:-$ISAAC/kit/kit}"
APP="${ISAAC_APP:-$ISAAC/apps/isaacsim.exp.base.kit}"

set +e
"${ISAAC_RADEON_PROCESS_TIMEOUT_CMD[@]}" "$KIT" "$APP" \
  "${ISAAC_RADEON_EXT_ARGS[@]}" \
  "${ISAAC_RADEON_USER_ARGS[@]}" \
  "${ISAAC_RADEON_TIMEOUT_ARGS[@]}" \
  --vulkan \
  --enable omni.kit.compatibility_mode \
  --enable omni.hydra.pxr \
  --enable omni.kit.viewport.pxr \
  --/persistent/exts/omni.kit.compatibility_mode/forceCompatibilityMode=true \
  --/exts/omni.kit.compatibility_mode/stormOnly=true \
  --/exts/omni.kit.compatibility_mode/enableRendererCompatibilityMode=true \
  --/exts/omni.kit.compatibility_mode/disableRaytracing=true \
  --/renderer/enabled=pxr \
  --/renderer/multiGpu/enabled=false \
  --/pxr/rendermode=HdStormRendererPlugin \
  --exec "$PROBE" \
  2>&1 | tee -a "$LOG"
kit_rc=${PIPESTATUS[0]}
set -e

echo "P20_KIT_RC=$kit_rc" | tee -a "$LOG"
echo "RUNNER_EXIT_CODE=$kit_rc" | tee -a "$LOG"
exit "$kit_rc"
