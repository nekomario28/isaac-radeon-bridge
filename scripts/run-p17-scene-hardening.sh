#!/usr/bin/env bash
set -euo pipefail

ISAAC="${1:-${ISAAC_ROOT:-$HOME/isaacsim}}"
LOG="${2:-results/p17/scene-hardening.log}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/common-env.sh"
isaac_radeon_select_vulkan_device

export TMPDIR="$ROOT/.runtime/p17-tmp"
rm -rf "$TMPDIR"
mkdir -p "$TMPDIR" "$(dirname "$LOG")" "$ROOT/build/p17/shaders"
trap 'rm -rf "$TMPDIR"' EXIT

VULKAN_HEADERS="$ROOT/_deps/Vulkan-Headers"
GLSLANG_SRC="$ROOT/_deps/glslang"
GLSLANG_BUILD="$ROOT/build/glslang"
GLSLANG="$GLSLANG_BUILD/StandAlone/glslang"
SPV="$ROOT/build/p17/shaders/ray-query.comp.spv"
BACKEND_LIB="$ROOT/build/p17/libisaac_radeon_vulkan_ray.so"

{
  echo "PROFILE=p17-scene-hardening"
  echo "MESA_VK_DEVICE_SELECT_EFFECTIVE=${MESA_VK_DEVICE_SELECT:-<unset>}"
  echo "ISAAC=$ISAAC"
  echo "TMPDIR=$TMPDIR"
  echo "P17_STRESS_ITERATIONS=${P17_STRESS_ITERATIONS:-2048}"
  echo "P17_CHURN_ITERATIONS=${P17_CHURN_ITERATIONS:-64}"
  echo "P17_LIDAR_SCANS=${P17_LIDAR_SCANS:-64}"
  df -h "$TMPDIR" /tmp 2>/dev/null || true
  isaac_radeon_log_host_gpu
} | tee "$LOG"

for tool in g++ git cmake python3; do
  command -v "$tool" >/dev/null 2>&1 || {
    echo "P17_BUILD_ERROR=${tool}_not_found" | tee -a "$LOG"
    echo "RUNNER_EXIT_CODE=90" | tee -a "$LOG"
    exit 90
  }
done
[[ -x "$ISAAC/kit/kit" ]] || { echo "P17_BUILD_ERROR=isaac_kit_missing" | tee -a "$LOG"; exit 91; }
[[ -f "$ISAAC/apps/isaacsim.exp.base.kit" ]] || { echo "P17_BUILD_ERROR=isaac_base_app_missing" | tee -a "$LOG"; exit 91; }

"$ROOT/scripts/bootstrap-vulkan-headers.sh" "$VULKAN_HEADERS" >> "$LOG" 2>&1 || {
  echo "P17_BUILD_ERROR=vulkan_headers_bootstrap_failed" | tee -a "$LOG"; exit 92; }
"$ROOT/scripts/bootstrap-glslang.sh" "$GLSLANG_SRC" "$GLSLANG_BUILD" >> "$LOG" 2>&1 || {
  echo "P17_BUILD_ERROR=glslang_bootstrap_failed" | tee -a "$LOG"; exit 93; }
[[ -x "$GLSLANG" ]] || { echo "P17_BUILD_ERROR=glslang_binary_missing" | tee -a "$LOG"; exit 93; }

set +e
"$GLSLANG" -V --target-env vulkan1.2 "$ROOT/shaders/p17-ray-query.comp" -o "$SPV" >> "$LOG" 2>&1
shader_rc=$?
set -e
if (( shader_rc != 0 )); then
  echo "P17_BUILD_ERROR=shader_compile_failed rc=$shader_rc" | tee -a "$LOG"
  echo "RUNNER_EXIT_CODE=94" | tee -a "$LOG"
  exit 94
fi
echo "P17_SHADER=PASS" | tee -a "$LOG"

set +e
g++ -std=c++20 -O3 -DNDEBUG -fPIC -shared -Wall -Wextra -Wpedantic \
  -I"$VULKAN_HEADERS/include" "$ROOT/tools/p17-vulkan-ray-backend-entry.cpp" \
  -Wl,-l:libvulkan.so.1 -o "$BACKEND_LIB" >> "$LOG" 2>&1
backend_build_rc=$?
set -e
if (( backend_build_rc != 0 )); then
  echo "P17_BUILD_ERROR=backend_compile_or_link_failed rc=$backend_build_rc" | tee -a "$LOG"
  echo "RUNNER_EXIT_CODE=95" | tee -a "$LOG"
  exit 95
fi
echo "P17_BACKEND_BUILD=PASS" | tee -a "$LOG"

python3 -m unittest tests.test_p17_scene_hardening >> "$LOG" 2>&1 || {
  echo "P17_BUILD_ERROR=python_unit_tests_failed" | tee -a "$LOG"
  echo "RUNNER_EXIT_CODE=96" | tee -a "$LOG"
  exit 96
}
echo "P17_UNIT=PASS" | tee -a "$LOG"

export ISAAC_RADEON_VULKAN_RAY_LIB="$BACKEND_LIB"
export ISAAC_RADEON_VULKAN_RAY_SPV="$SPV"
export ISAAC_RADEON_RAY_BACKEND=vulkan
export ISAAC_RADEON_RAY_BACKEND_STRICT=1
export P17_STRESS_ITERATIONS="${P17_STRESS_ITERATIONS:-2048}"
export P17_CHURN_ITERATIONS="${P17_CHURN_ITERATIONS:-64}"
export P17_LIDAR_SCANS="${P17_LIDAR_SCANS:-64}"
isaac_radeon_add_ext_folders "$ISAAC"
isaac_radeon_isolated_user_config "$ROOT" p17-scene-hardening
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
  --exec "$ROOT/scripts/probe-p17-scene-hardening.py" \
  2>&1 | tee -a "$LOG"
kit_rc=${PIPESTATUS[0]}
set -e

echo "P17_KIT_RC=$kit_rc" | tee -a "$LOG"
point_rc=0
if (( kit_rc == 0 )); then
  isaac_radeon_isolated_user_config "$ROOT" p17-point-instancer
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
    --exec "$ROOT/scripts/probe-p17-point-instancer.py" \
    2>&1 | tee -a "$LOG"
  point_rc=${PIPESTATUS[0]}
  set -e
fi

echo "P17_POINT_KIT_RC=$point_rc" | tee -a "$LOG"
final_rc=$kit_rc
if (( final_rc == 0 )); then
  final_rc=$point_rc
fi
echo "RUNNER_EXIT_CODE=$final_rc" | tee -a "$LOG"
exit "$final_rc"
