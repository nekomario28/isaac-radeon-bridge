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
RESTIR_SPEC_SHADER_SRC="$ROOT/shaders/radeon-pathtracer-restir-spec.comp"
RC_RESOLVE_SHADER_SRC="$ROOT/shaders/radeon-pathtracer-rc-resolve.comp"
POST_SHADER_SRC="$ROOT/shaders/radeon-pathtracer-post.comp"
TAAU_SHADER_SRC="$ROOT/shaders/radeon-pathtracer-taau.comp"
NEURAL_WMMA_SHADER_SRC="$ROOT/shaders/radeon-pathtracer-neural-wmma.comp"
NEURAL_ALU_SHADER_SRC="$ROOT/shaders/radeon-pathtracer-neural-alu.comp"
WF_RAYGEN_SHADER_SRC="$ROOT/shaders/radeon-pathtracer-wf-raygen.comp"
WF_INTERSECT_SHADER_SRC="$ROOT/shaders/radeon-pathtracer-wf-intersect.comp"
WF_SORT_SHADER_SRC="$ROOT/shaders/radeon-pathtracer-wf-sort.comp"
WF_SHADE_SHADER_SRC="$ROOT/shaders/radeon-pathtracer-wf-shade.comp"
WF_SHADOW_SHADER_SRC="$ROOT/shaders/radeon-pathtracer-wf-shadow.comp"
WF_RESOLVE_SHADER_SRC="$ROOT/shaders/radeon-pathtracer-wf-resolve.comp"
SPV_OUT="$BUILD_DIR/radeon-pathtracer.comp.spv"
DENOISE_SPV_OUT="$BUILD_DIR/radeon-pathtracer-denoise.comp.spv"
AA_SPV_OUT="$BUILD_DIR/radeon-pathtracer-aa.comp.spv"
RESTIR_GI_SPV_OUT="$BUILD_DIR/radeon-pathtracer-restir-gi.comp.spv"
RESTIR_SPEC_SPV_OUT="$BUILD_DIR/radeon-pathtracer-restir-spec.comp.spv"
RC_RESOLVE_SPV_OUT="$BUILD_DIR/radeon-pathtracer-rc-resolve.comp.spv"
POST_SPV_OUT="$BUILD_DIR/radeon-pathtracer-post.comp.spv"
TAAU_SPV_OUT="$BUILD_DIR/radeon-pathtracer-taau.comp.spv"
NEURAL_WMMA_SPV_OUT="$BUILD_DIR/radeon-pathtracer-neural-wmma.comp.spv"
NEURAL_ALU_SPV_OUT="$BUILD_DIR/radeon-pathtracer-neural-alu.comp.spv"
WF_RAYGEN_SPV_OUT="$BUILD_DIR/radeon-pathtracer-wf-raygen.comp.spv"
WF_INTERSECT_SPV_OUT="$BUILD_DIR/radeon-pathtracer-wf-intersect.comp.spv"
WF_SORT_SPV_OUT="$BUILD_DIR/radeon-pathtracer-wf-sort.comp.spv"
WF_SHADE_SPV_OUT="$BUILD_DIR/radeon-pathtracer-wf-shade.comp.spv"
WF_SHADOW_SPV_OUT="$BUILD_DIR/radeon-pathtracer-wf-shadow.comp.spv"
WF_RESOLVE_SPV_OUT="$BUILD_DIR/radeon-pathtracer-wf-resolve.comp.spv"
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

mkdir -p "$BUILD_DIR" "$PLUGIN_DIR"

ensure_shader_spv() {
  local src="$1"
  local spv_out="$2"
  local plugin_spv="$PLUGIN_DIR/$(basename "$spv_out")"

  # Fast-path: reuse up-to-date prebuilt SPIR-V already staged under plugin/
  # without requiring glslangValidator on the host.
  if [[ ( ! -f "$spv_out" || "$src" -nt "$spv_out" ) && -f "$plugin_spv" && ! "$src" -nt "$plugin_spv" ]]; then
    cp -p "$plugin_spv" "$spv_out"
    return 0
  fi
  if [[ -f "$spv_out" && ! "$src" -nt "$spv_out" ]]; then
    return 0
  fi

  local glslang="${GLSLANG_VALIDATOR:-}"
  if [[ -z "$glslang" ]]; then
    if command -v glslangValidator >/dev/null 2>&1; then
      glslang="$(command -v glslangValidator)"
    elif [[ -x "$ROOT/build/glslang/StandAlone/glslangValidator" ]]; then
      glslang="$ROOT/build/glslang/StandAlone/glslangValidator"
    else
      echo "glslangValidator is required to compile $src" >&2
      exit 3
    fi
  fi
  "$glslang" -V --target-env vulkan1.2 "$src" -o "$spv_out" >/dev/null
}

ensure_shader_spv "$SHADER_SRC" "$SPV_OUT"
ensure_shader_spv "$DENOISE_SHADER_SRC" "$DENOISE_SPV_OUT"
ensure_shader_spv "$AA_SHADER_SRC" "$AA_SPV_OUT"
ensure_shader_spv "$RESTIR_GI_SHADER_SRC" "$RESTIR_GI_SPV_OUT"
ensure_shader_spv "$RESTIR_SPEC_SHADER_SRC" "$RESTIR_SPEC_SPV_OUT"
ensure_shader_spv "$RC_RESOLVE_SHADER_SRC" "$RC_RESOLVE_SPV_OUT"
ensure_shader_spv "$POST_SHADER_SRC" "$POST_SPV_OUT"
ensure_shader_spv "$TAAU_SHADER_SRC" "$TAAU_SPV_OUT"
ensure_shader_spv "$NEURAL_WMMA_SHADER_SRC" "$NEURAL_WMMA_SPV_OUT"
ensure_shader_spv "$NEURAL_ALU_SHADER_SRC" "$NEURAL_ALU_SPV_OUT"
ensure_shader_spv "$WF_RAYGEN_SHADER_SRC" "$WF_RAYGEN_SPV_OUT"
ensure_shader_spv "$WF_INTERSECT_SHADER_SRC" "$WF_INTERSECT_SPV_OUT"
ensure_shader_spv "$WF_SORT_SHADER_SRC" "$WF_SORT_SPV_OUT"
ensure_shader_spv "$WF_SHADE_SHADER_SRC" "$WF_SHADE_SPV_OUT"
ensure_shader_spv "$WF_SHADOW_SHADER_SRC" "$WF_SHADOW_SPV_OUT"
ensure_shader_spv "$WF_RESOLVE_SHADER_SRC" "$WF_RESOLVE_SPV_OUT"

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
   || "$ROOT/plugins/hdRadeonPathTracer/neural_denoise_weights.hpp" -nt "$PLUGIN_SO" \
   || "$ROOT/plugins/hdRadeonPathTracer/neural_denoise_weights.hpp" -nt "$ENGINE_SO" \
   || "$ROOT/plugins/hdRadeonPathTracer/oidn_denoiser.hpp" -nt "$PLUGIN_SO" \
   || "$ROOT/plugins/hdRadeonPathTracer/oidn_denoiser.hpp" -nt "$ENGINE_SO" \
   || "$ROOT/plugins/hdRadeonPathTracer/CMakeLists.txt" -nt "$PLUGIN_SO" ]]; then
  need_cpp_build=1
fi

if (( need_cpp_build == 1 )); then
  if [[ -z "$ISAAC_ROOT" || ! -d "$ISAAC_ROOT" ]]; then
    echo "usage: $0 /path/to/isaac-sim" >&2
    exit 2
  fi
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
if [[ ! -f "$PLUGIN_DIR/plugInfo.json" || "$ROOT/plugins/hdRadeonPathTracer/plugInfo.json" -nt "$PLUGIN_DIR/plugInfo.json" ]]; then
  cp -f "$ROOT/plugins/hdRadeonPathTracer/plugInfo.json" "$PLUGIN_DIR/plugInfo.json"
fi
for _spv_pair in \
  "$SPV_OUT:$PLUGIN_DIR/radeon-pathtracer.comp.spv" \
  "$DENOISE_SPV_OUT:$PLUGIN_DIR/radeon-pathtracer-denoise.comp.spv" \
  "$AA_SPV_OUT:$PLUGIN_DIR/radeon-pathtracer-aa.comp.spv" \
  "$RESTIR_GI_SPV_OUT:$PLUGIN_DIR/radeon-pathtracer-restir-gi.comp.spv" \
  "$RESTIR_SPEC_SPV_OUT:$PLUGIN_DIR/radeon-pathtracer-restir-spec.comp.spv" \
  "$RC_RESOLVE_SPV_OUT:$PLUGIN_DIR/radeon-pathtracer-rc-resolve.comp.spv" \
  "$POST_SPV_OUT:$PLUGIN_DIR/radeon-pathtracer-post.comp.spv" \
  "$TAAU_SPV_OUT:$PLUGIN_DIR/radeon-pathtracer-taau.comp.spv" \
  "$NEURAL_WMMA_SPV_OUT:$PLUGIN_DIR/radeon-pathtracer-neural-wmma.comp.spv" \
  "$NEURAL_ALU_SPV_OUT:$PLUGIN_DIR/radeon-pathtracer-neural-alu.comp.spv" \
  "$WF_RAYGEN_SPV_OUT:$PLUGIN_DIR/radeon-pathtracer-wf-raygen.comp.spv" \
  "$WF_INTERSECT_SPV_OUT:$PLUGIN_DIR/radeon-pathtracer-wf-intersect.comp.spv" \
  "$WF_SORT_SPV_OUT:$PLUGIN_DIR/radeon-pathtracer-wf-sort.comp.spv" \
  "$WF_SHADE_SPV_OUT:$PLUGIN_DIR/radeon-pathtracer-wf-shade.comp.spv" \
  "$WF_SHADOW_SPV_OUT:$PLUGIN_DIR/radeon-pathtracer-wf-shadow.comp.spv" \
  "$WF_RESOLVE_SPV_OUT:$PLUGIN_DIR/radeon-pathtracer-wf-resolve.comp.spv"; do
  _src_spv="${_spv_pair%%:*}"
  _dst_spv="${_spv_pair#*:}"
  if [[ ! -f "$_dst_spv" || "$_src_spv" -nt "$_dst_spv" ]]; then
    cp -f "$_src_spv" "$_dst_spv"
  fi
done

[[ -f "$PLUGIN_SO" && -f "$PLUGIN_DIR/plugInfo.json" \
  && -f "$PLUGIN_DIR/radeon-pathtracer.comp.spv" \
  && -f "$PLUGIN_DIR/radeon-pathtracer-denoise.comp.spv" \
  && -f "$PLUGIN_DIR/radeon-pathtracer-aa.comp.spv" \
  && -f "$PLUGIN_DIR/radeon-pathtracer-restir-gi.comp.spv" \
  && -f "$PLUGIN_DIR/radeon-pathtracer-restir-spec.comp.spv" \
  && -f "$PLUGIN_DIR/radeon-pathtracer-rc-resolve.comp.spv" \
  && -f "$PLUGIN_DIR/radeon-pathtracer-post.comp.spv" \
  && -f "$PLUGIN_DIR/radeon-pathtracer-taau.comp.spv" \
  && -f "$PLUGIN_DIR/radeon-pathtracer-neural-wmma.comp.spv" \
  && -f "$PLUGIN_DIR/radeon-pathtracer-neural-alu.comp.spv" \
  && -f "$PLUGIN_DIR/radeon-pathtracer-wf-raygen.comp.spv" \
  && -f "$PLUGIN_DIR/radeon-pathtracer-wf-intersect.comp.spv" \
  && -f "$PLUGIN_DIR/radeon-pathtracer-wf-sort.comp.spv" \
  && -f "$PLUGIN_DIR/radeon-pathtracer-wf-shade.comp.spv" \
  && -f "$PLUGIN_DIR/radeon-pathtracer-wf-shadow.comp.spv" \
  && -f "$PLUGIN_DIR/radeon-pathtracer-wf-resolve.comp.spv" ]] || {
  echo "HdRadeonPathTracer build artifacts incomplete under $PLUGIN_DIR" >&2
  exit 4
}

printf '%s\n' "$PLUGIN_DIR"
