#!/usr/bin/env bash
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
# Package locally built & verified Radeon compatibility binaries (patched ZLUDA,
# RADV UUID shim, Hydra Storm shadow shim, P17 Vulkan Ray-Query backend, and
# HdRadeonPathTracer plugin + SPIR-V shaders when built) into a versioned
# release tarball + SHA-256 checksum for 10-second first-time installs.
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
PT_PLUGIN_DIR=""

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
    --pathtracer-plugin-dir)
      shift
      PT_PLUGIN_DIR="${1:?--pathtracer-plugin-dir requires a directory}"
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

PT_STATUS="not-included"
if [[ -n "$FROM_DOCKER" ]]; then
  cid="$(docker create "$FROM_DOCKER")"
  trap 'docker rm -f "$cid" >/dev/null 2>&1 || true; rm -rf "$STAGE"' EXIT
  docker cp "$cid:/opt/isaac-radeon-bridge/_deps/zluda-v7-preview.3/zluda/." "$STAGE/_deps/zluda-v7-preview.3/zluda/"
  docker cp "$cid:/opt/isaac-radeon-bridge/build/zluda-radv-uuid-shim/libisaac-radv-uuid-shim.so" "$STAGE/build/zluda-radv-uuid-shim/"
  docker cp "$cid:/opt/isaac-radeon-bridge/build/pxr-storm-shadow-shim/libisaac-pxr-storm-shadow-shim.so" "$STAGE/build/pxr-storm-shadow-shim/"
  docker cp "$cid:/opt/isaac-radeon-bridge/build/p17/libisaac_radeon_vulkan_ray.so" "$STAGE/build/p17/"
  docker cp "$cid:/opt/isaac-radeon-bridge/build/p17/shaders/ray-query.comp.spv" "$STAGE/build/p17/shaders/"
  mkdir -p "$STAGE/build/hd-radeon-pathtracer"
  if [[ -n "$PT_PLUGIN_DIR" \
     && -f "$PT_PLUGIN_DIR/libhdRadeonPathTracer.so" \
     && -f "$PT_PLUGIN_DIR/plugInfo.json" \
     && -f "$PT_PLUGIN_DIR/radeon-pathtracer.comp.spv" \
     && -f "$PT_PLUGIN_DIR/radeon-pathtracer-denoise.comp.spv" ]]; then
    mkdir -p "$STAGE/build/hd-radeon-pathtracer/plugin"
    cp -a "$PT_PLUGIN_DIR/libhdRadeonPathTracer.so" \
          "$PT_PLUGIN_DIR/plugInfo.json" \
          "$PT_PLUGIN_DIR/radeon-pathtracer.comp.spv" \
          "$PT_PLUGIN_DIR/radeon-pathtracer-denoise.comp.spv" \
          "$STAGE/build/hd-radeon-pathtracer/plugin/"
    if [[ -f "$PT_PLUGIN_DIR/radeon-pathtracer-aa.comp.spv" ]]; then
      cp -a "$PT_PLUGIN_DIR/radeon-pathtracer-aa.comp.spv" "$STAGE/build/hd-radeon-pathtracer/plugin/"
    fi
    if [[ -f "$PT_PLUGIN_DIR/radeon-pathtracer-restir-gi.comp.spv" ]]; then
      cp -a "$PT_PLUGIN_DIR/radeon-pathtracer-restir-gi.comp.spv" "$STAGE/build/hd-radeon-pathtracer/plugin/"
    fi
    if [[ -f "$PT_PLUGIN_DIR/libradeon_pathtracer_engine.so" ]]; then
      cp -a "$PT_PLUGIN_DIR/libradeon_pathtracer_engine.so" "$STAGE/build/hd-radeon-pathtracer/plugin/"
    fi
    PT_STATUS="plugin"
  elif docker cp "$cid:/opt/isaac-radeon-bridge/build/hd-radeon-pathtracer/plugin" "$STAGE/build/hd-radeon-pathtracer/plugin" >/dev/null 2>&1; then
    PT_STATUS="plugin"
  elif docker cp "$cid:/opt/isaac-radeon-bridge/build/hd-radeon-pathtracer/radeon-pathtracer.comp.spv" "$STAGE/build/hd-radeon-pathtracer/" >/dev/null 2>&1; then
    docker cp "$cid:/opt/isaac-radeon-bridge/build/hd-radeon-pathtracer/radeon-pathtracer-denoise.comp.spv" "$STAGE/build/hd-radeon-pathtracer/" >/dev/null 2>&1 || true
    PT_STATUS="spirv-only"
  else
    rmdir "$STAGE/build/hd-radeon-pathtracer" 2>/dev/null || true
  fi
else
  cp -a "$ROOT/_deps/zluda-v7-preview.3/zluda/." "$STAGE/_deps/zluda-v7-preview.3/zluda/"
  cp -a "$ROOT/build/zluda-radv-uuid-shim/libisaac-radv-uuid-shim.so" "$STAGE/build/zluda-radv-uuid-shim/"
  cp -a "$ROOT/build/pxr-storm-shadow-shim/libisaac-pxr-storm-shadow-shim.so" "$STAGE/build/pxr-storm-shadow-shim/"
  cp -a "$ROOT/build/p17/libisaac_radeon_vulkan_ray.so" "$STAGE/build/p17/"
  cp -a "$ROOT/build/p17/shaders/ray-query.comp.spv" "$STAGE/build/p17/shaders/"
  if [[ -f "$ROOT/build/hd-radeon-pathtracer/plugin/libhdRadeonPathTracer.so" \
     && -f "$ROOT/build/hd-radeon-pathtracer/plugin/plugInfo.json" \
     && -f "$ROOT/build/hd-radeon-pathtracer/plugin/radeon-pathtracer.comp.spv" \
     && -f "$ROOT/build/hd-radeon-pathtracer/plugin/radeon-pathtracer-denoise.comp.spv" ]]; then
    mkdir -p "$STAGE/build/hd-radeon-pathtracer/plugin"
    cp -a "$ROOT/build/hd-radeon-pathtracer/plugin/libhdRadeonPathTracer.so" \
          "$ROOT/build/hd-radeon-pathtracer/plugin/plugInfo.json" \
          "$ROOT/build/hd-radeon-pathtracer/plugin/radeon-pathtracer.comp.spv" \
          "$ROOT/build/hd-radeon-pathtracer/plugin/radeon-pathtracer-denoise.comp.spv" \
          "$STAGE/build/hd-radeon-pathtracer/plugin/"
    if [[ -f "$ROOT/build/hd-radeon-pathtracer/plugin/radeon-pathtracer-aa.comp.spv" ]]; then
      cp -a "$ROOT/build/hd-radeon-pathtracer/plugin/radeon-pathtracer-aa.comp.spv" "$STAGE/build/hd-radeon-pathtracer/plugin/"
    fi
    if [[ -f "$ROOT/build/hd-radeon-pathtracer/plugin/radeon-pathtracer-restir-gi.comp.spv" ]]; then
      cp -a "$ROOT/build/hd-radeon-pathtracer/plugin/radeon-pathtracer-restir-gi.comp.spv" "$STAGE/build/hd-radeon-pathtracer/plugin/"
    fi
    if [[ -f "$ROOT/build/hd-radeon-pathtracer/plugin/libradeon_pathtracer_engine.so" ]]; then
      cp -a "$ROOT/build/hd-radeon-pathtracer/plugin/libradeon_pathtracer_engine.so" "$STAGE/build/hd-radeon-pathtracer/plugin/"
    fi
    PT_STATUS="plugin"
  fi
fi

GIT_SHA="$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
# Strip any host-specific RPATH/RUNPATH from staged libhdRadeonPathTracer.so so
# prebuilt tarballs remain portable across arbitrary ISAAC_ROOT paths.
if [[ -f "$STAGE/build/hd-radeon-pathtracer/plugin/libhdRadeonPathTracer.so" ]] && command -v patchelf >/dev/null 2>&1; then
  patchelf --remove-rpath "$STAGE/build/hd-radeon-pathtracer/plugin/libhdRadeonPathTracer.so" 2>/dev/null || true
fi
MIN_GLIBC="unknown"
if command -v readelf >/dev/null 2>&1; then
  MIN_GLIBC="$(
    {
      for _so in \
        "$STAGE/_deps/zluda-v7-preview.3/zluda/libnvcuda.so" \
        "$STAGE/build/pxr-storm-shadow-shim/libisaac-pxr-storm-shadow-shim.so" \
        "$STAGE/build/zluda-radv-uuid-shim/libisaac-radv-uuid-shim.so" \
        "$STAGE/build/p17/libisaac_radeon_vulkan_ray.so" \
        "$STAGE/build/hd-radeon-pathtracer/plugin/libradeon_pathtracer_engine.so" \
        "$STAGE/build/hd-radeon-pathtracer/plugin/libhdRadeonPathTracer.so"; do
        [[ -f "$_so" ]] && readelf -sW "$_so" 2>/dev/null | grep -oE 'GLIBC_[0-9]+\.[0-9]+' || true
      done
    } | sed 's/^GLIBC_//' | sort -Vu | tail -n 1 || true
  )"
  [[ -n "$MIN_GLIBC" ]] || MIN_GLIBC="unknown"
fi
KITLESS_ENGINE="absent"
if [[ -f "$STAGE/build/hd-radeon-pathtracer/plugin/libradeon_pathtracer_engine.so" ]]; then
  KITLESS_ENGINE="present"
fi
SPV_COUNT=0
if [[ -d "$STAGE/build/hd-radeon-pathtracer/plugin" ]]; then
  SPV_COUNT="$(find "$STAGE/build/hd-radeon-pathtracer/plugin" -maxdepth 1 -name '*.spv' | wc -l | tr -d '[:space:]')"
fi

cat > "$STAGE/PREBUILT_MANIFEST.txt" <<EOF
version=${VER}
git_sha=${GIT_SHA}
profile=${PROFILE}
arch=x86_64
min_glibc=${MIN_GLIBC}
hd_radeon_pathtracer=${PT_STATUS}
kitless_pathtracer_engine=${KITLESS_ENGINE}
pathtracer_spirv_count=${SPV_COUNT}
zluda_patch_sha256=$(sha256sum "$ROOT/compat/zluda-v7-preview.3-physx-sm-selection.patch" | awk '{print $1}')
EOF

tar -czf "$ARCHIVE_PATH" -C "$STAGE" _deps build PREBUILT_MANIFEST.txt
(cd "$(dirname "$ARCHIVE_PATH")" && sha256sum "$(basename "$ARCHIVE_PATH")" > "${ARCHIVE_NAME}.sha256")
echo "PACKAGED=$ARCHIVE_PATH"
echo "SHA256=$(awk '{print $1}' "${ARCHIVE_PATH}.sha256")"
