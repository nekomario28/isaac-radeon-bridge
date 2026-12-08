#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="v7-preview.3"
ARCHIVE="zluda-linux-af8a3b18.tar.gz"
SHA256="6b514b716e418106ba17449a4d122db5b8284b329a74692f46aa3a783e817e44"
URL="https://github.com/vosen/ZLUDA/releases/download/${VERSION}/${ARCHIVE}"
DEST="${ISAAC_RADEON_ZLUDA_PREFIX:-$ROOT/_deps/zluda-${VERSION}}"
ZLUDA_DIR="$DEST/zluda"

ensure_physx_sm_selection() {
  "$ROOT/scripts/ensure-zluda-physx-sm-selection.sh" "$ZLUDA_DIR" >/dev/null
}

if [[ -f "$ZLUDA_DIR/libcuda.so.1" ]]; then
  ensure_physx_sm_selection
  printf '%s\n' "$ZLUDA_DIR"
  exit 0
fi

# Fast-path: try downloading a verified prebuilt release bundle matching this host's ABI (~5 s).
if [[ "${ISAAC_RADEON_NO_PREBUILT:-0}" != "1" && -x "$ROOT/scripts/install-prebuilt-bundle.sh" ]]; then
  if "$ROOT/scripts/install-prebuilt-bundle.sh" >/dev/null 2>&1 && [[ -f "$ZLUDA_DIR/libcuda.so.1" ]]; then
    ensure_physx_sm_selection
    printf '%s\n' "$ZLUDA_DIR"
    exit 0
  fi
fi

command -v curl >/dev/null 2>&1 || {
  echo "curl is required to bootstrap ZLUDA" >&2
  exit 2
}
command -v sha256sum >/dev/null 2>&1 || {
  echo "sha256sum is required to verify ZLUDA" >&2
  exit 2
}
command -v tar >/dev/null 2>&1 || {
  echo "tar is required to unpack ZLUDA" >&2
  exit 2
}

mkdir -p "$DEST"
TMP="$(mktemp "$DEST/.${ARCHIVE}.XXXXXX")"
trap 'rm -f "$TMP"' EXIT

curl -fL "$URL" -o "$TMP"
printf '%s  %s\n' "$SHA256" "$TMP" | sha256sum -c - >/dev/null
tar -xzf "$TMP" -C "$DEST"

[[ -f "$ZLUDA_DIR/libcuda.so.1" ]] || {
  echo "Bootstrapped ZLUDA is missing libcuda.so.1: $ZLUDA_DIR" >&2
  exit 3
}

ensure_physx_sm_selection
printf '%s\n' "$ZLUDA_DIR"
