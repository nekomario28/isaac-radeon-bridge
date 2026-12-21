#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$ROOT/compat/zluda-radv-uuid-shim.c"
OUT_DIR="${ISAAC_RADEON_ZLUDA_SHIM_BUILD_DIR:-$ROOT/build/zluda-radv-uuid-shim}"
OUT="$OUT_DIR/libisaac-radv-uuid-shim.so"
CC_BIN="${CC:-cc}"

[[ -f "$SRC" ]] || {
  echo "ZLUDA/RADV UUID shim source not found: $SRC" >&2
  exit 2
}

mkdir -p "$OUT_DIR"
if [[ ! -f "$OUT" || "$SRC" -nt "$OUT" || "$ROOT/compat/radeon_trace.h" -nt "$OUT" ]]; then
  command -v "$CC_BIN" >/dev/null 2>&1 || {
    echo "C compiler not found: $CC_BIN" >&2
    exit 2
  }
  "$CC_BIN" -shared -fPIC -O2 -Wall -Wextra -Werror -I"$ROOT/compat" "$SRC" -o "$OUT" -ldl
fi

printf '%s\n' "$OUT"
