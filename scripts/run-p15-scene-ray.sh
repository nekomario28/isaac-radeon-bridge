#!/usr/bin/env bash
set -euo pipefail

ISAAC="${1:-${ISAAC_ROOT:-$HOME/isaacsim}}"
LOG="${2:-results/p15/scene-ray.log}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/common-env.sh"
isaac_radeon_select_vulkan_device

# The self-hosted runner can have a saturated /tmp while the workspace filesystem
# still has room. GCC/assembler honor TMPDIR, so keep all P15 compiler temporaries
# in the disposable workspace instead of failing glslang with ENOSPC in /tmp.
export TMPDIR="$ROOT/.runtime/p15-tmp"
rm -rf "$TMPDIR"
mkdir -p "$TMPDIR" "$(dirname "$LOG")" "$ROOT/build/p15/shaders"
trap 'rm -rf "$TMPDIR"' EXIT

VULKAN_HEADERS="$ROOT/_deps/Vulkan-Headers"
GLSLANG_SRC="$ROOT/_deps/glslang"
GLSLANG_BUILD="$ROOT/build/glslang"
SCENE_SRC="$ROOT/build/p15/p15-scene-ray.cpp"
SCENE_BIN="$ROOT/build/p15/scene-ray"
BACKEND_LIB="$ROOT/build/p15/libisaac_radeon_vulkan_ray.so"

{
  echo "PROFILE=p15-scene-scale-vulkan-ray"
  echo "MESA_VK_DEVICE_SELECT_EFFECTIVE=${MESA_VK_DEVICE_SELECT:-<unset>}"
  echo "ISAAC=$ISAAC"
  echo "TMPDIR=$TMPDIR"
  df -h "$TMPDIR" /tmp 2>/dev/null || true
  isaac_radeon_log_host_gpu
} | tee "$LOG"

for tool in g++ git cmake python3; do
  command -v "$tool" >/dev/null 2>&1 || {
    echo "P15_BUILD_ERROR=${tool}_not_found" | tee -a "$LOG"
    echo "RUNNER_EXIT_CODE=90" | tee -a "$LOG"
    exit 90
  }
done
[[ -x "$ISAAC/kit/kit" ]] || { echo "P15_BUILD_ERROR=isaac_kit_missing" | tee -a "$LOG"; exit 91; }
[[ -f "$ISAAC/apps/isaacsim.exp.base.kit" ]] || { echo "P15_BUILD_ERROR=isaac_base_app_missing" | tee -a "$LOG"; exit 91; }

"$ROOT/scripts/bootstrap-vulkan-headers.sh" "$VULKAN_HEADERS" >> "$LOG" 2>&1 || {
  echo "P15_BUILD_ERROR=vulkan_headers_bootstrap_failed" | tee -a "$LOG"; exit 92; }
"$ROOT/scripts/bootstrap-glslang.sh" "$GLSLANG_SRC" "$GLSLANG_BUILD" >> "$LOG" 2>&1 || {
  echo "P15_BUILD_ERROR=glslang_bootstrap_failed" | tee -a "$LOG"; exit 93; }
GLSLANG="$GLSLANG_BUILD/StandAlone/glslang"

compile_shader() {
  "$GLSLANG" -V --target-env vulkan1.2 "$1" -o "$2" >> "$LOG" 2>&1
}
set +e
compile_shader "$ROOT/shaders/p15-ray-query.comp" "$ROOT/build/p15/shaders/ray-query.comp.spv"; q_rc=$?
compile_shader "$ROOT/shaders/p15-raygen.rgen" "$ROOT/build/p15/shaders/raygen.rgen.spv"; rg_rc=$?
compile_shader "$ROOT/shaders/p15-raymiss.rmiss" "$ROOT/build/p15/shaders/raymiss.rmiss.spv"; rm_rc=$?
compile_shader "$ROOT/shaders/p15-rayhit.rchit" "$ROOT/build/p15/shaders/rayhit.rchit.spv"; rh_rc=$?
set -e
if (( q_rc || rg_rc || rm_rc || rh_rc )); then
  echo "P15_BUILD_ERROR=shader_compile_failed query=$q_rc raygen=$rg_rc miss=$rm_rc hit=$rh_rc" | tee -a "$LOG"
  exit 94
fi
echo "P15_SHADERS=PASS" | tee -a "$LOG"

python3 "$ROOT/scripts/prepare-p15-scene-source.py" \
  "$ROOT/tools/p15-scene-ray.cpp" "$SCENE_SRC" | tee -a "$LOG"

set +e
g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Wpedantic \
  -I"$VULKAN_HEADERS/include" "$SCENE_SRC" \
  -Wl,-l:libvulkan.so.1 -o "$SCENE_BIN" >> "$LOG" 2>&1
scene_build_rc=$?
g++ -std=c++20 -O3 -DNDEBUG -fPIC -shared -Wall -Wextra -Wpedantic \
  -include array -I"$VULKAN_HEADERS/include" "$ROOT/tools/p15-vulkan-ray-backend.cpp" \
  -Wl,-l:libvulkan.so.1 -o "$BACKEND_LIB" >> "$LOG" 2>&1
backend_build_rc=$?
set -e
if (( scene_build_rc != 0 )); then
  echo "P15_BUILD_ERROR=scene_compile_or_link_failed rc=$scene_build_rc" | tee -a "$LOG"; exit 95
fi
if (( backend_build_rc != 0 )); then
  echo "P15_BUILD_ERROR=backend_compile_or_link_failed rc=$backend_build_rc" | tee -a "$LOG"; exit 96
fi
echo "P15_SCENE_BUILD=PASS" | tee -a "$LOG"
echo "P15_BACKEND_BUILD=PASS" | tee -a "$LOG"

scene_cmd=("$SCENE_BIN" \
  "$ROOT/build/p15/shaders/ray-query.comp.spv" \
  "$ROOT/build/p15/shaders/raygen.rgen.spv" \
  "$ROOT/build/p15/shaders/raymiss.rmiss.spv" \
  "$ROOT/build/p15/shaders/rayhit.rchit.spv")
if command -v timeout >/dev/null 2>&1; then
  scene_cmd=(timeout --signal=TERM --kill-after=5s 240s "${scene_cmd[@]}")
fi
set +e
"${scene_cmd[@]}" 2>&1 | tee -a "$LOG"
scene_rc=${PIPESTATUS[0]}
set -e
echo "P15_SCENE_RC=$scene_rc" | tee -a "$LOG"
if (( scene_rc != 0 )); then
  echo "RUNNER_EXIT_CODE=$scene_rc" | tee -a "$LOG"
  exit "$scene_rc"
fi

export ISAAC_RADEON_VULKAN_RAY_LIB="$BACKEND_LIB"
export ISAAC_RADEON_VULKAN_RAY_SPV="$ROOT/build/p15/shaders/ray-query.comp.spv"
export ISAAC_RADEON_RAY_BACKEND=vulkan
export ISAAC_RADEON_RAY_BACKEND_STRICT=1
isaac_radeon_add_ext_folders "$ISAAC"
isaac_radeon_isolated_user_config "$ROOT" p15-scene-ray
isaac_radeon_timeout_args 180000
isaac_radeon_process_timeout_args 360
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
  --exec "$ROOT/scripts/probe-p15-isaac-ray-backend.py" \
  2>&1 | tee -a "$LOG"
isaac_rc=${PIPESTATUS[0]}
set -e
echo "P15_ISAAC_RC=$isaac_rc" | tee -a "$LOG"

status=0
(( scene_rc == 0 && isaac_rc == 0 )) || status=20
echo "RUNNER_EXIT_CODE=$status" | tee -a "$LOG"
exit "$status"
