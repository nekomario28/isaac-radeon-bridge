#!/usr/bin/env bash
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
# Build the AMD Radeon Vulkan Ray-Query Hardware Path Tracer OpenUSD Hydra
# Render Delegate (`libhdRadeonPathTracer.so` + `libradeon_pathtracer_engine.so`
# + auto-discovered `radeon-pathtracer*.comp.spv` + `plugInfo.json`) linked
# against Isaac Sim's exact OpenUSD runtime ABI.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ISAAC_ROOT="${1:-${ISAAC_ROOT:-}}"
BUILD_DIR="${ISAAC_RADEON_PT_BUILD_DIR:-$ROOT/build/hd-radeon-pathtracer}"
PLUGIN_DIR="$BUILD_DIR/plugin"
PLUGIN_SO="$PLUGIN_DIR/libhdRadeonPathTracer.so"
ENGINE_SO="$PLUGIN_DIR/libradeon_pathtracer_engine.so"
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

shopt -s nullglob
SHADER_SRCS=("$ROOT"/shaders/radeon-pathtracer*.comp)
SHADER_INCS=("$ROOT"/shaders/include/*.glsl)
shopt -u nullglob
(( ${#SHADER_SRCS[@]} > 0 )) || {
  echo "No Path Tracer shaders found under $ROOT/shaders/" >&2
  exit 3
}

shader_needs_compile() {
  local src="$1"
  local spv="$2"
  [[ ! -f "$spv" || "$src" -nt "$spv" ]] && return 0
  local inc
  for inc in "${SHADER_INCS[@]}"; do
    [[ "$inc" -nt "$spv" ]] && return 0
  done
  return 1
}

ensure_shader_spv() {
  local src="$1"
  local base
  base="$(basename "$src")"
  local spv_out="$BUILD_DIR/${base}.spv"
  local plugin_spv="$PLUGIN_DIR/${base}.spv"

  # Fast-path: reuse up-to-date prebuilt SPIR-V already staged under plugin/
  # without requiring glslangValidator on the host.
  if shader_needs_compile "$src" "$spv_out" && ! shader_needs_compile "$src" "$plugin_spv"; then
    cp -p "$plugin_spv" "$spv_out"
    return 0
  fi
  if ! shader_needs_compile "$src" "$spv_out"; then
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
  "$glslang" -V --target-env vulkan1.2 -I"$ROOT/shaders" "$src" -o "$spv_out" >/dev/null
}

for _shader_src in "${SHADER_SRCS[@]}"; do
  ensure_shader_spv "$_shader_src"
done

need_cpp_build=0
if [[ ! -f "$PLUGIN_SO" || ! -f "$ENGINE_SO" ]]; then
  need_cpp_build=1
else
  shopt -s nullglob
  CPP_DEPS=(
    "$ROOT"/plugins/hdRadeonPathTracer/*.cpp
    "$ROOT"/plugins/hdRadeonPathTracer/*.hpp
    "$ROOT"/plugins/hdRadeonPathTracer/*.h
    "$ROOT/plugins/hdRadeonPathTracer/CMakeLists.txt"
    "$ROOT/compat/radeon_trace.h"
    "$ROOT/compat/radeon_env.hpp"
  )
  shopt -u nullglob
  for _dep in "${CPP_DEPS[@]}"; do
    if [[ "$_dep" -nt "$PLUGIN_SO" || "$_dep" -nt "$ENGINE_SO" ]]; then
      need_cpp_build=1
      break
    fi
  done
fi

if (( need_cpp_build == 1 )); then
  if [[ -z "$ISAAC_ROOT" || ! -d "$ISAAC_ROOT" ]]; then
    echo "usage: $0 /path/to/isaac-sim" >&2
    exit 2
  fi
  if [[ ! -d "$USD_DEV_ROOT/include/pxr" ]]; then
    "$ROOT/scripts/bootstrap-usd-dev.sh" "$ISAAC_ROOT" "$ROOT" "$USD_DEV_ROOT" >/dev/null
    if command -v git >/dev/null 2>&1 && git -C "$ROOT" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
      git -C "$ROOT" checkout -- usd-dev.packman.xml >/dev/null 2>&1 || true
    fi
  fi

  cmake_gen_args=()
  if [[ ! -f "$BUILD_DIR/CMakeCache.txt" ]] && command -v ninja >/dev/null 2>&1; then
    cmake_gen_args=(-G Ninja)
  fi
  _build_log="$(mktemp "${TMPDIR:-/tmp}/hd-radeon-pt-build.XXXXXX.log")"
  if ! cmake "${cmake_gen_args[@]}" -S "$ROOT/plugins/hdRadeonPathTracer" -B "$BUILD_DIR" \
    -DISAAC_ROOT="$ISAAC_ROOT" \
    -DUSD_DEV_ROOT="$USD_DEV_ROOT" >"$_build_log" 2>&1 || \
     ! cmake --build "$BUILD_DIR" -j"$(nproc)" >>"$_build_log" 2>&1; then
    cat "$_build_log" >&2
    rm -f "$_build_log"
    exit 1
  fi
  rm -f "$_build_log"
fi

# Always sync freshly compiled SPIR-V shaders & plugInfo.json into plugin/ even when C++ sources were unchanged
mkdir -p "$PLUGIN_DIR"
if [[ ! -f "$PLUGIN_DIR/plugInfo.json" || "$ROOT/plugins/hdRadeonPathTracer/plugInfo.json" -nt "$PLUGIN_DIR/plugInfo.json" ]]; then
  cp -f "$ROOT/plugins/hdRadeonPathTracer/plugInfo.json" "$PLUGIN_DIR/plugInfo.json"
fi
for _shader_src in "${SHADER_SRCS[@]}"; do
  _base="$(basename "$_shader_src")"
  _src_spv="$BUILD_DIR/${_base}.spv"
  _dst_spv="$PLUGIN_DIR/${_base}.spv"
  if [[ ! -f "$_dst_spv" || "$_src_spv" -nt "$_dst_spv" ]]; then
    cp -f "$_src_spv" "$_dst_spv"
  fi
done

[[ -f "$PLUGIN_SO" && -f "$ENGINE_SO" && -f "$PLUGIN_DIR/plugInfo.json" ]] || {
  echo "HdRadeonPathTracer build artifacts incomplete under $PLUGIN_DIR" >&2
  exit 4
}
for _shader_src in "${SHADER_SRCS[@]}"; do
  _base="$(basename "$_shader_src")"
  [[ -f "$PLUGIN_DIR/${_base}.spv" ]] || {
    echo "Missing compiled shader $PLUGIN_DIR/${_base}.spv" >&2
    exit 4
  }
done

printf '%s\n' "$PLUGIN_DIR"
