#!/usr/bin/env bash
set -euo pipefail
ISAAC="${1:-}"
NATIVE_JSON="${2:-}"
[[ -d "$ISAAC" ]] || { echo "usage: $0 /path/to/isaac-sim [native-deps.json]" >&2; exit 2; }
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "=== host libxml2 ==="
ldconfig -p 2>/dev/null | grep -E 'libxml2\.so\.(2|16)' || true

TMP_NATIVE=""
if [[ -n "$NATIVE_JSON" ]]; then
  [[ -f "$NATIVE_JSON" ]] || { echo "native audit JSON not found: $NATIVE_JSON" >&2; exit 3; }
else
  TMP_NATIVE="$(mktemp)"
  trap 'rm -f "$TMP_NATIVE"' EXIT
  python3 "$ROOT/scripts/audit-native-deps.py" "$ISAAC" > "$TMP_NATIVE"
  NATIVE_JSON="$TMP_NATIVE"
fi

echo "=== native ABI summary ==="
python3 - "$NATIVE_JSON" <<'PY'
import json, sys
from pathlib import Path
d=json.loads(Path(sys.argv[1]).read_text())
print("libxml2.so.2 hard-links:", d["summary"].get("libxml2.so.2", 0))
print("strong unresolved SONAMEs:")
for name in d.get("strong_unresolved_sonames", []):
    print(" -", name)
PY

echo "=== package hint (Arch/CachyOS) ==="
if command -v pacman >/dev/null 2>&1; then
  pacman -Si libxml2-legacy 2>/dev/null | grep -E '^(Name|Version|Repository|Description)' || true
fi
