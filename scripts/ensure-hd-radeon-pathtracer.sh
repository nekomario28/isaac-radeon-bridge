#!/usr/bin/env bash
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
# Build the AMD Radeon Vulkan Ray-Query Hardware Path Tracer OpenUSD Hydra
# Render Delegate (`libhdRadeonPathTracer.so` + `radeon-pathtracer.comp.spv` +
# `plugInfo.json`) linked against Isaac Sim's exact OpenUSD runtime ABI.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ISAAC_ROOT="${1:-${ISAAC_ROOT:-}}"
BUILD_DIR="${ISAAC_RADEON_PT_BUILD_DIR:-$ROOT/build/hd-radeon-pathtracer}"
PLUGIN_DIR="$BUILD_DIR/plugin"
PLUGIN_SO="$PLUGIN_DIR/libhdRadeonPathTracer.so"
ENGINE_SO="$PLUGIN_DIR/libradeon_pathtracer_engine.so"
SHADER_SRC="$ROOT/shaders/radeon-pathtracer.comp"
DENOISE_SHADER_SRC="$ROOT/shaders/radeon-pathtracer-denoise.comp"
AA_SHADER_SRC="$ROOT/shaders/radeon-pathtracer-aa.comp"
RESTIR_GI_SHADER_SRC="$ROOT/shaders/radeon-pathtracer-restir-gi.comp"
SPV_OUT="$BUILD_DIR/radeon-pathtracer.comp.spv"
DENOISE_SPV_OUT="$BUILD_DIR/radeon-pathtracer-denoise.comp.spv"
AA_SPV_OUT="$BUILD_DIR/radeon-pathtracer-aa.comp.spv"
RESTIR_GI_SPV_OUT="$BUILD_DIR/radeon-pathtracer-restir-gi.comp.spv"
USD_DEV_ROOT="${USD_DEV_ROOT:-$ROOT/_deps/usd-release}"

if [[ -z "$ISAAC_ROOT" && -r "$ROOT/scripts/radeon-compat-env.sh" ]]; then
  # shellcheck source=scripts/radeon-compat-env.sh
  source "$ROOT/scripts/radeon-compat-env.sh"
  ISAAC_ROOT="$(isaac_radeon_detect_isaac_root 2>/dev/null || true)"
fi
if [[ -z "$ISAAC_ROOT" ]]; then
  for candidate in "$HOME/isaacsim" "/data/isaacsim" "/opt/isaacsim" "/isaac-sim"; do
    if [[ -x "$candidate/kit/kit" ]]; then
      ISAAC_ROOT="$candidate"
      break
    fi
  done
fi

if [[ -z "$ISAAC_ROOT" || ! -d "$ISAAC_ROOT" ]]; then
  echo "usage: $0 /path/to/isaac-sim" >&2
  exit 2
fi

GLSLANG="${GLSLANG_VALIDATOR:-}"
if [[ -z "$GLSLANG" ]]; then
  if command -v glslangValidator >/dev/null 2>&1; then
    GLSLANG="$(command -v glslangValidator)"
  elif [[ -x "$ROOT/build/glslang/StandAlone/glslangValidator" ]]; then
    GLSLANG="$ROOT/build/glslang/StandAlone/glslangValidator"
  else
    echo "glslangValidator is required to compile shaders/radeon-pathtracer.comp" >&2
    exit 3
  fi
fi

mkdir -p "$BUILD_DIR"

if [[ ! -f "$SPV_OUT" || "$SHADER_SRC" -nt "$SPV_OUT" ]]; then
  "$GLSLANG" -V --target-env vulkan1.2 "$SHADER_SRC" -o "$SPV_OUT" >/dev/null
fi
if [[ ! -f "$DENOISE_SPV_OUT" || "$DENOISE_SHADER_SRC" -nt "$DENOISE_SPV_OUT" ]]; then
  "$GLSLANG" -V --target-env vulkan1.2 "$DENOISE_SHADER_SRC" -o "$DENOISE_SPV_OUT" >/dev/null
fi
if [[ ! -f "$AA_SPV_OUT" || "$AA_SHADER_SRC" -nt "$AA_SPV_OUT" ]]; then
  "$GLSLANG" -V --target-env vulkan1.2 "$AA_SHADER_SRC" -o "$AA_SPV_OUT" >/dev/null
fi
if [[ ! -f "$RESTIR_GI_SPV_OUT" || "$RESTIR_GI_SHADER_SRC" -nt "$RESTIR_GI_SPV_OUT" ]]; then
  "$GLSLANG" -V --target-env vulkan1.2 "$RESTIR_GI_SHADER_SRC" -o "$RESTIR_GI_SPV_OUT" >/dev/null
fi

need_cpp_build=0
if [[ ! -f "$PLUGIN_SO" \
   || ! -f "$ENGINE_SO" \
   || "$ROOT/plugins/hdRadeonPathTracer/hdRadeonPathTracer.cpp" -nt "$PLUGIN_SO" \
   || "$ROOT/plugins/hdRadeonPathTracer/radeon_pathtracer_capi.h" -nt "$ENGINE_SO" \
   || "$ROOT/plugins/hdRadeonPathTracer/radeon_pathtracer_capi.cpp" -nt "$ENGINE_SO" \
   || "$ROOT/compat/radeon_trace.h" -nt "$PLUGIN_SO" \
   || "$ROOT/compat/radeon_trace.h" -nt "$ENGINE_SO" \
   || "$ROOT/compat/radeon_env.hpp" -nt "$PLUGIN_SO" \
   || "$ROOT/compat/radeon_env.hpp" -nt "$ENGINE_SO" \
   || "$ROOT/plugins/hdRadeonPathTracer/radeon_pathtracer_vk.hpp" -nt "$PLUGIN_SO" \
   || "$ROOT/plugins/hdRadeonPathTracer/radeon_pathtracer_vk.hpp" -nt "$ENGINE_SO" \
   || "$ROOT/plugins/hdRadeonPathTracer/oidn_denoiser.hpp" -nt "$PLUGIN_SO" \
   || "$ROOT/plugins/hdRadeonPathTracer/oidn_denoiser.hpp" -nt "$ENGINE_SO" \
   || "$ROOT/plugins/hdRadeonPathTracer/CMakeLists.txt" -nt "$PLUGIN_SO" ]]; then
  need_cpp_build=1
fi

if (( need_cpp_build == 1 )); then
  if [[ ! -d "$USD_DEV_ROOT/include/pxr" ]]; then
    "$ROOT/scripts/bootstrap-usd-dev.sh" "$ISAAC_ROOT" "$ROOT" "$USD_DEV_ROOT" >/dev/null
    # Keep tracked usd-dev.packman.xml clean if bootstrap regenerated it
    if command -v git >/dev/null 2>&1 && git -C "$ROOT" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
      git -C "$ROOT" checkout -- usd-dev.packman.xml >/dev/null 2>&1 || true
    fi
  fi

  cmake -S "$ROOT/plugins/hdRadeonPathTracer" -B "$BUILD_DIR" \
    -DISAAC_ROOT="$ISAAC_ROOT" \
    -DUSD_DEV_ROOT="$USD_DEV_ROOT" \
    -DRADEON_PT_SPV_PATH="$SPV_OUT" \
    -DRADEON_PT_DENOISE_SPV_PATH="$DENOISE_SPV_OUT" \
    -DRADEON_PT_AA_SPV_PATH="$AA_SPV_OUT" \
    -DRADEON_PT_RESTIR_GI_SPV_PATH="$RESTIR_GI_SPV_OUT" >/dev/null
  cmake --build "$BUILD_DIR" -j"$(nproc)" >/dev/null
fi

# Always sync freshly compiled SPIR-V shaders & plugInfo.json into plugin/ even when C++ sources were unchanged
mkdir -p "$PLUGIN_DIR"
cp -f "$ROOT/plugins/hdRadeonPathTracer/plugInfo.json" "$PLUGIN_DIR/plugInfo.json"
cp -f "$SPV_OUT" "$PLUGIN_DIR/radeon-pathtracer.comp.spv"
cp -f "$DENOISE_SPV_OUT" "$PLUGIN_DIR/radeon-pathtracer-denoise.comp.spv"
cp -f "$AA_SPV_OUT" "$PLUGIN_DIR/radeon-pathtracer-aa.comp.spv"
cp -f "$RESTIR_GI_SPV_OUT" "$PLUGIN_DIR/radeon-pathtracer-restir-gi.comp.spv"

[[ -f "$PLUGIN_SO" && -f "$PLUGIN_DIR/plugInfo.json" && -f "$PLUGIN_DIR/radeon-pathtracer.comp.spv" && -f "$PLUGIN_DIR/radeon-pathtracer-denoise.comp.spv" && -f "$PLUGIN_DIR/radeon-pathtracer-aa.comp.spv" && -f "$PLUGIN_DIR/radeon-pathtracer-restir-gi.comp.spv" ]] || {
  echo "HdRadeonPathTracer build artifacts incomplete under $PLUGIN_DIR" >&2
  exit 4
}

printf '%s\n' "$PLUGIN_DIR"
