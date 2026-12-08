#!/usr/bin/env bash
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
# Package locally built & verified Radeon compatibility binaries (patched ZLUDA,
# RADV UUID shim, Hydra Storm shadow shim, and P17 Vulkan Ray-Query backend) into
# a versioned release tarball + SHA-256 checksum for 10-second first-time installs.
#
# Usage:
#   ./scripts/package-prebuilt-bundle.sh --profile arch-rocm7 --out-dir dist/
#   ./scripts/package-prebuilt-bundle.sh --profile ubuntu24.04-rocm6.4 --from-docker isaac-radeon-overlay:latest --out-dir dist/

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VER="$(tr -d '[:space:]' < "$ROOT/VERSION")"
PROFILE=""
OUT_DIR="$ROOT/dist"
FROM_DOCKER=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile)
      shift
      PROFILE="${1:?--profile requires a name}"
      ;;
    --out-dir)
      shift
      OUT_DIR="${1:?--out-dir requires a directory}"
      ;;
    --from-docker)
      shift
      FROM_DOCKER="${1:?--from-docker requires an image tag}"
      ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
  shift
done

[[ -n "$PROFILE" ]] || {
  echo "--profile is required (e.g. ubuntu24.04-rocm6.4 or arch-rocm7)" >&2
  exit 2
}

mkdir -p "$OUT_DIR"
ARCHIVE_NAME="isaac-radeon-prebuilt-v${VER}-${PROFILE}-x86_64.tar.gz"
ARCHIVE_PATH="$(cd "$OUT_DIR" && pwd)/${ARCHIVE_NAME}"
STAGE="$(mktemp -d "${TMPDIR:-/tmp}/isaac-radeon-pkg.XXXXXX")"
trap 'rm -rf "$STAGE"' EXIT

mkdir -p \
  "$STAGE/_deps/zluda-v7-preview.3/zluda" \
  "$STAGE/build/zluda-radv-uuid-shim" \
  "$STAGE/build/pxr-storm-shadow-shim" \
  "$STAGE/build/p17/shaders"

if [[ -n "$FROM_DOCKER" ]]; then
  cid="$(docker create "$FROM_DOCKER")"
  trap 'docker rm -f "$cid" >/dev/null 2>&1 || true; rm -rf "$STAGE"' EXIT
  docker cp "$cid:/opt/isaac-radeon-bridge/_deps/zluda-v7-preview.3/zluda/." "$STAGE/_deps/zluda-v7-preview.3/zluda/"
  docker cp "$cid:/opt/isaac-radeon-bridge/build/zluda-radv-uuid-shim/libisaac-radv-uuid-shim.so" "$STAGE/build/zluda-radv-uuid-shim/"
  docker cp "$cid:/opt/isaac-radeon-bridge/build/pxr-storm-shadow-shim/libisaac-pxr-storm-shadow-shim.so" "$STAGE/build/pxr-storm-shadow-shim/"
  docker cp "$cid:/opt/isaac-radeon-bridge/build/p17/libisaac_radeon_vulkan_ray.so" "$STAGE/build/p17/"
  docker cp "$cid:/opt/isaac-radeon-bridge/build/p17/shaders/ray-query.comp.spv" "$STAGE/build/p17/shaders/"
else
  cp -a "$ROOT/_deps/zluda-v7-preview.3/zluda/." "$STAGE/_deps/zluda-v7-preview.3/zluda/"
  cp -a "$ROOT/build/zluda-radv-uuid-shim/libisaac-radv-uuid-shim.so" "$STAGE/build/zluda-radv-uuid-shim/"
  cp -a "$ROOT/build/pxr-storm-shadow-shim/libisaac-pxr-storm-shadow-shim.so" "$STAGE/build/pxr-storm-shadow-shim/"
  cp -a "$ROOT/build/p17/libisaac_radeon_vulkan_ray.so" "$STAGE/build/p17/"
  cp -a "$ROOT/build/p17/shaders/ray-query.comp.spv" "$STAGE/build/p17/shaders/"
fi

cat > "$STAGE/PREBUILT_MANIFEST.txt" <<EOF
version=${VER}
profile=${PROFILE}
arch=x86_64
zluda_patch_sha256=$(sha256sum "$ROOT/compat/zluda-v7-preview.3-physx-sm-selection.patch" | awk '{print $1}')
EOF

tar -czf "$ARCHIVE_PATH" -C "$STAGE" _deps build PREBUILT_MANIFEST.txt
(cd "$(dirname "$ARCHIVE_PATH")" && sha256sum "$(basename "$ARCHIVE_PATH")" > "${ARCHIVE_NAME}.sha256")
echo "PACKAGED=$ARCHIVE_PATH"
echo "SHA256=$(awk '{print $1}' "${ARCHIVE_PATH}.sha256")"
