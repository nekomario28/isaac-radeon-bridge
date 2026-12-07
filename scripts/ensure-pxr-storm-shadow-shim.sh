#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$ROOT/compat/pxr-storm-shadow-shim.cpp"
OUT_DIR="${ISAAC_RADEON_STORM_SHADOW_SHIM_DIR:-$ROOT/build/pxr-storm-shadow-shim}"
OUT_SO="$OUT_DIR/libisaac-pxr-storm-shadow-shim.so"

mkdir -p "$OUT_DIR"

if [[ ! -f "$OUT_SO" || "$SRC" -nt "$OUT_SO" ]]; then
  g++ -O2 -std=c++17 -Wall -Wextra -shared -fPIC "$SRC" -ldl -o "$OUT_SO"
fi

echo "$OUT_SO"
