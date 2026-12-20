#!/usr/bin/env bash
set -euo pipefail
ISAAC="${1:-}"
[[ -d "$ISAAC" ]] || { echo "usage: $0 /path/to/isaac-sim" >&2; exit 2; }

echo "=== Isaac Python runtime candidates ==="
find "$ISAAC/kit/python/lib" -maxdepth 1 \( -type f -o -type l \) -name 'libpython3.12.so*' -print 2>/dev/null | sort || true

echo "=== ldd on libusd_sdf.so ==="
USD_SDF="$(find "$ISAAC/extscache" -path '*/omni.usd.libs-*/bin/libusd_sdf.so' -print -quit)"
if [[ -z "$USD_SDF" ]]; then
  echo "ERROR: libusd_sdf.so not found under $ISAAC/extscache" >&2
  exit 3
fi
LD_LIBRARY_PATH="$ISAAC/kit/python/lib:${LD_LIBRARY_PATH:-}" ldd "$USD_SDF" 2>&1 \
  | grep -E 'python3\.12|not found|warning|警告' || true
