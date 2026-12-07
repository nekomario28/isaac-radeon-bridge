#!/usr/bin/env bash
set -euo pipefail
ISAAC="${1:-}"
OUT="${2:-isaac-install-probe.txt}"
[[ -d "$ISAAC" ]] || { echo "usage: $0 /path/to/isaac-sim [output]" >&2; exit 2; }
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

{
  echo "=== root ==="
  realpath "$ISAAC"

  echo "=== VERSION ==="
  [[ -f "$ISAAC/VERSION" ]] && cat "$ISAAC/VERSION" || echo "MISSING VERSION"

  echo "=== usd-release manifest ==="
  M="$ISAAC/kit/dev/all-deps.packman.xml"
  if [[ -f "$M" ]]; then
    python3 - "$M" <<'PYS'
import sys, xml.etree.ElementTree as ET
root=ET.parse(sys.argv[1]).getroot()
found=False
for dep in root.iter("dependency"):
    if dep.get("name")=="usd-release":
        found=True
        print("dependency:", dep.attrib)
        for pkg in dep.iter("package"):
            print("package:", pkg.attrib)
if not found:
    print("MISSING usd-release dependency")
PYS
  else
    echo "MISSING $M"
  fi

  echo "=== USD core/Storm/Vulkan runtime ==="
  python3 "$ROOT/scripts/audit-usd-runtime.py" "$ISAAC"

  echo "=== target extensions: dirs ==="
  for base in "$ISAAC/exts" "$ISAAC/extscache" "$ISAAC/kit/exts" "$ISAAC/kit/extscore"; do
    [[ -d "$base" ]] || continue
    find "$base" -maxdepth 2 -type d \( \
      -name 'omni.hydra.pxr*' -o \
      -name 'omni.hydra.pxr.settings*' -o \
      -name 'omni.kit.viewport.pxr*' -o \
      -name 'omni.kit.compatibility_mode*' \
    \) -print 2>/dev/null
  done | sort -u

  echo "=== target extensions: extension.toml matches ==="
  find "$ISAAC" -type f -name extension.toml -print0 2>/dev/null \
    | xargs -0 -r grep -IlE \
      'omni\.hydra\.pxr|omni\.kit\.viewport\.pxr|omni\.kit\.compatibility_mode' \
      2>/dev/null | sort -u || true

  echo "=== Kit binary ==="
  [[ -x "$ISAAC/kit/kit" ]] && echo "$ISAAC/kit/kit" || echo "MISSING kit/kit"

  echo "=== apps ==="
  find "$ISAAC/apps" -maxdepth 1 -type f -name '*.kit' -printf '%f\n' 2>/dev/null | sort
} | tee "$OUT"
