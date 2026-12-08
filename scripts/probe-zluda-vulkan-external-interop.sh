#!/usr/bin/env bash
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
# Compile and run the live Vulkan <-> ZLUDA zero-copy external memory &
# binary/timeline semaphore interop verification probe.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=radeon-compat-env.sh
source "$ROOT/scripts/radeon-compat-env.sh"
isaac_radeon_configure_runtime_env "$ROOT"

VK_INC=""
for cand in "$ROOT/_deps/Vulkan-Headers/include" /usr/include; do
  if [[ -f "$cand/vulkan/vulkan.h" ]]; then
    VK_INC="$cand"
    break
  fi
done
[[ -n "$VK_INC" ]] || { echo "vulkan/vulkan.h not found" >&2; exit 2; }

BUILD_DIR="$ROOT/build/zluda-vulkan-external-interop-probe"
mkdir -p "$BUILD_DIR"
BIN="$BUILD_DIR/zluda-vulkan-external-interop-probe"

"${CC:-cc}" -O2 -Wall -Wextra \
  "$ROOT/tools/zluda-vulkan-external-interop-probe.c" \
  -I"$VK_INC" -lvulkan -ldl -o "$BIN"

exec "$BIN" "${ISAAC_RADEON_ZLUDA_DIR}/libcuda.so.1"
