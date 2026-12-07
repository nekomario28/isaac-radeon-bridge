#!/usr/bin/env bash
set -euo pipefail

ISAAC="${1:-}"
ROOT="${2:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
DEST="${3:-$ROOT/_deps/usd-release}"

[[ -d "$ISAAC" ]] || {
  echo "usage: $0 /path/to/isaac-sim [repo-root] [dest]" >&2
  exit 2
}

if [[ -d "$DEST/include/pxr" ]]; then
  echo "USD_DEV_BOOTSTRAP=ALREADY_PRESENT"
  echo "USD_DEV_ROOT=$DEST"
  exit 0
fi

MANIFEST="$ISAAC/kit/dev/all-deps.packman.xml"
PACKMAN="$ISAAC/kit/dev/tools/packman/packman"
GENERATOR="$ROOT/scripts/make-usd-packman-project.py"
PROJECT="$ROOT/usd-dev.packman.xml"

[[ -f "$MANIFEST" ]] || {
  echo "missing Isaac Packman manifest: $MANIFEST" >&2
  exit 3
}
[[ -x "$PACKMAN" ]] || {
  echo "missing Packman executable: $PACKMAN" >&2
  exit 4
}
[[ -f "$GENERATOR" ]] || {
  echo "missing generator: $GENERATOR" >&2
  exit 5
}

mkdir -p "$ROOT/_deps"

python3 "$GENERATOR" "$MANIFEST" "$PROJECT"

(
  cd "$ROOT"
  "$PACKMAN" pull "$PROJECT" --platform linux-x86_64
)

[[ -d "$DEST/include/pxr" ]] || {
  echo "Packman completed but USD headers were not created at: $DEST" >&2
  exit 6
}

echo "USD_DEV_BOOTSTRAP=PASS"
echo "USD_DEV_ROOT=$DEST"
