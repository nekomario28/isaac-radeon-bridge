#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VULKAN_HEADERS="$ROOT/_deps/Vulkan-Headers"
GLSLANG_SRC="$ROOT/_deps/glslang"
GLSLANG_BUILD="$ROOT/build/glslang"
GLSLANG="$GLSLANG_BUILD/StandAlone/glslang"
BUILD="$ROOT/build/p17"
SPV="$BUILD/shaders/ray-query.comp.spv"
BACKEND_LIB="$BUILD/libisaac_radeon_vulkan_ray.so"

mkdir -p "$BUILD/shaders"

needs_rebuild=0
if [[ ! -f "$SPV" || ! -f "$BACKEND_LIB" ]]; then
  needs_rebuild=1
else
  for source in \
    "$ROOT/shaders/p17-ray-query.comp" \
    "$ROOT/tools/p15-vulkan-ray-backend.cpp" \
    "$ROOT/tools/p16-vulkan-ray-backend.cpp" \
    "$ROOT/tools/p17-vulkan-ray-backend.cpp" \
    "$ROOT/tools/p17-vulkan-ray-backend-entry.cpp"; do
    if [[ "$source" -nt "$SPV" || "$source" -nt "$BACKEND_LIB" ]]; then
      needs_rebuild=1
      break
    fi
  done
fi

if (( needs_rebuild == 1 )); then
  command -v g++ >/dev/null 2>&1 || {
    echo "P17 ray backend requires 'g++' to build." >&2
    exit 90
  }

  # Fast-path: use system glslangValidator/glslang + system Vulkan headers when available (~1.5 s).
  sys_glslang=""
  if command -v glslangValidator >/dev/null 2>&1; then
    sys_glslang="$(command -v glslangValidator)"
  elif command -v glslang >/dev/null 2>&1; then
    sys_glslang="$(command -v glslang)"
  fi

  if [[ -n "$sys_glslang" && -f /usr/include/vulkan/vulkan.h ]]; then
    "$sys_glslang" -V --target-env vulkan1.2 \
      "$ROOT/shaders/p17-ray-query.comp" -o "$SPV" >/dev/null
    g++ -std=c++20 -O3 -DNDEBUG -fPIC -shared -Wall -Wextra -Wpedantic \
      "$ROOT/tools/p17-vulkan-ray-backend-entry.cpp" \
      -Wl,-l:libvulkan.so.1 -o "$BACKEND_LIB"
  else
    for tool in git cmake python3; do
      command -v "$tool" >/dev/null 2>&1 || {
        echo "P17 ray backend requires '$tool' (or system glslangValidator + vulkan-headers) to build." >&2
        exit 90
      }
    done

    "$ROOT/scripts/bootstrap-vulkan-headers.sh" "$VULKAN_HEADERS" >/dev/null
    "$ROOT/scripts/bootstrap-glslang.sh" "$GLSLANG_SRC" "$GLSLANG_BUILD" >/dev/null
    [[ -x "$GLSLANG" ]] || {
      echo "glslang build did not produce $GLSLANG" >&2
      exit 91
    }

    "$GLSLANG" -V --target-env vulkan1.2 \
      "$ROOT/shaders/p17-ray-query.comp" -o "$SPV" >/dev/null
    g++ -std=c++20 -O3 -DNDEBUG -fPIC -shared -Wall -Wextra -Wpedantic \
      -I"$VULKAN_HEADERS/include" "$ROOT/tools/p17-vulkan-ray-backend-entry.cpp" \
      -Wl,-l:libvulkan.so.1 -o "$BACKEND_LIB"
  fi
fi

[[ -s "$SPV" && -s "$BACKEND_LIB" ]] || {
  echo "P17 ray backend artifacts are missing after preparation." >&2
  exit 92
}

printf 'ISAAC_RADEON_VULKAN_RAY_LIB=%s\n' "$BACKEND_LIB"
printf 'ISAAC_RADEON_VULKAN_RAY_SPV=%s\n' "$SPV"
